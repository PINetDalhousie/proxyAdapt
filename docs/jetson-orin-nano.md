# Jetson Orin Nano setup

How the Jetson Orin Nano Super Developer Kit (8 GB, part 945-13766-0000-000) is
set up for the llama.cpp measurements, from a blank microSD card to a measured
run. The first boot needs a monitor and keyboard; after that the board is used
over SSH with nothing else attached.

|         |                                                         |
| ------- | ------------------------------------------------------- |
| Board   | Jetson Orin Nano Super Developer Kit, 8 GB              |
| OS      | JetPack 6.2.1 (Jetson Linux 36.4.4, Ubuntu 22.04)       |
| Serving | llama.cpp `v0.6.0`, built on the board with CUDA        |
| Models  | Qwen2.5 0.5B / 1.5B / 3B, Llama 3.2 1B, all GGUF Q4_K_M |
| Power   | on-board INA3221, read from sysfs                       |

## What you need

- The board and the 19 V power supply from the box
- A microSD card, 64 GB or larger (we use a 128 GB card)
- For the first boot only: a monitor with a DisplayPort cable and a USB keyboard
- WiFi or an Ethernet cable

The board has DisplayPort, not HDMI. It is powered from the barrel jack; the
USB-C port carries data only.

## 1. Flash the SD card

Download the JetPack 6.2.1 SD card image from NVIDIA (11.7 GB):

https://developer.download.nvidia.com/embedded/L4T/r36_Release_v4.4/jetson-orin-nano-devkit-super-SD-image_JP6.2.1.zip

On macOS, insert the card and find its disk number:

```bash
diskutil list external physical
```

Then write the image. Replace `N` with the card's number and check it twice,
`dd` overwrites whatever disk it is given.

```bash
diskutil unmountDisk /dev/diskN
unzip -p jetson-orin-nano-devkit-super-SD-image_JP6.2.1.zip | sudo dd of=/dev/rdiskN bs=4m
diskutil eject /dev/diskN
```

This took 7.5 minutes at 54 MB/s. The image inside the zip is 24,086,839,296
bytes with SHA-256
`f9a4a32021cee3b45af5fc2015d044eb99dc2adbc0640bb46202dc8865e67894`; reading the
same number of bytes back from the card gave the same hash. macOS says the card
is "not readable" because it cannot read Linux filesystems. Choose Ignore.

balenaEtcher does the same thing with a GUI on any OS.

JetPack 7.2 dropped SD card images and installs from a USB stick instead. We stay
on 6.2.1 because the Jetson papers we compare against use JetPack 5 or 6.

## 2. First boot

1. Push the card into the slot under the module until it clicks.
2. Connect the monitor and the keyboard.
3. Plug in the power supply. The green LED next to the USB-C port turns on.

The setup wizard appears after about a minute. Accept the licence, pick the
language and time zone, join the WiFi network, and create the user. Choose
"Require my password to log in" and leave the partition size at the maximum.

The monitor has to be connected before power-on. If the board boots without
one, the wizard runs on the USB-C serial port instead and the screen only shows
a line saying a start job is running for end-user configuration. NVIDIA
documents that serial route for headless setup; it did not work for us with the
cables we had, so we used the monitor.

When the desktop appears, open a terminal and note the address:

```bash
hostname -I
```

## 3. SSH

From the laptop:

```bash
ssh-copy-id <user>@<address>
ssh <user>@<address>
```

The setup script needs `sudo` without a password prompt:

```bash
echo "$USER ALL=(ALL) NOPASSWD:ALL" | sudo tee /etc/sudoers.d/90-$USER
```

Stop the board from suspending when nobody is logged in, otherwise it drops off
the network after about 20 minutes at the login screen:

```bash
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
```

The monitor and keyboard can be unplugged now. Everything after this is over SSH.

### Reaching the board from anywhere with Tailscale

The board's address on the local network changes. Tailscale gives it a fixed one that works from any
network, which is how we run it from home or the lab.

1. Install Tailscale on your laptop and sign in.
2. On the board: `curl -fsSL https://tailscale.com/install.sh | sh`, then `sudo tailscale up`. Open the link it
   prints and sign in to the same account.
3. `tailscale status` on the laptop now lists the board with an address starting with 100.
4. Add it to `~/.ssh/config` on the laptop:

   ```
   Host orin
       HostName <the 100.x address>
       User <your user>
   ```

5. `ssh-copy-id orin`, then check with `ssh orin uptime`.

The Dal VPN needed for gpu4 switches Tailscale off on the laptop while it is on. A run that is already
going on the board keeps going without a connection, you just cannot look at it until you switch back.

## 4. Build llama.cpp and download the models

```bash
git clone https://github.com/PINetDalhousie/proxyAdapt
cd proxyAdapt
sudo nvpmodel -m 2
JOBS=6 ./runners/jetson_setup.sh
sudo nvpmodel -m 1
```

The script installs the build tools and `uv`, builds llama.cpp at the pinned tag
with `-DGGML_CUDA=ON`, downloads the four models into `~/models` and checks each
one against its SHA-256. It can be run again at any time; it skips what is
already there.

CUDA 12.6 comes with the JetPack image, so nothing has to be installed for it.
The build is slow because llama.cpp has 189 CUDA source files and some take
three to four minutes each. Plan for about an hour and a half. `nvpmodel -m 2`
puts the board in `MAXN_SUPER` for the build, which raises the CPU clocks from
1344 to 1728 MHz, and `-m 1` puts it back to the default `25W`.

During configuration cmake prints "UI: download ... failed". That is the
optional web page for llama-server and does not matter; the harness only uses
the HTTP API.

## 5. Check the power sensors

`nvidia-smi` exists on JetPack 6 but reports `N/A` for power, memory and
utilisation on this board. Power comes from the INA3221 monitor on the carrier
board, which the kernel exposes as one voltage (mV) and one current (mA) file
per rail:

```bash
cd /sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon1
grep . in[123]_label in[123]_input curr[123]_input
```

| Rail             | What it is                                                              |
| ---------------- | ----------------------------------------------------------------------- |
| `VDD_IN`         | total input power of the module (the carrier board is not included). This is the one the harness reads |
| `VDD_CPU_GPU_CV` | CPU, GPU and the vision accelerators together                           |
| `VDD_SOC`        | the rest of the chip                                                    |

At idle `VDD_IN` reads about 3.3 W. `tegrastats` prints the same three rails.

The power mode caps the clocks, so it is recorded at the top of every log:

```bash
sudo nvpmodel -q
```

This board has four modes: `7W`, `15W`, `25W` (the default) and `MAXN_SUPER`.
The GPU clock has eight steps from 306 to 1020 MHz, listed in
`/sys/class/devfreq/17000000.gpu/available_frequencies`.

## 6. Toy run

Stop the login screen first so the desktop is not using memory and power in the
background. It comes back on the next boot.

```bash
sudo systemctl stop gdm
```

Then ask the harness what it can see on this board:

```bash
./harness.sh check
```

It prints the power mode and GPU clock, the energy source and how many watts the
board is drawing, the llama.cpp version, and the models it found.

One model, one prompt at a time:

```bash
./harness.sh run --model ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --workload single
```

Every model and workload, with logs written under
`data/orin-nano/llamacpp_<workload>/`:

```bash
N_TRIALS=10 ./runners/sweep.sh orin-nano
```

The workloads are `single` (one prompt), `seq8` (eight prompts one after the
other), `batch8` (the same eight in parallel), and `ifeval100` / `ifeval`: the
first 100 or all 541 IFEval prompts, one at a time in the model's chat format,
each measured on its own.

The first time each model runs, its first request takes up to a minute. cmake
3.22 on this board cannot detect the GPU, so llama.cpp is built for a fixed list
of architectures that does not include the Orin's (`87`), and the driver
compiles the GPU code on first use. It caches the result in `~/.nv/ComputeCache`,
so later runs start in about a second. The warm-up trial at the start of every
run is discarded, so this never reaches the numbers.

## How the energy is measured

1. Before the model is loaded, the idle power is measured over five 1 s windows.
2. During each trial a thread reads `VDD_IN` voltage and current every 50 ms.
   Power is their product and the energy of the trial is the integral of power
   over its duration.
3. Net energy is the raw energy minus idle power times the duration. Both are
   printed so the size of the correction is visible.
4. Token counts come from llama-server. Time to first token and total time are
   measured by the client, so they mean the same thing on every machine.

## The same harness on the other machines

`harness/` does not know which machine it is on. Each machine supplies how it
reads energy and how it reports its state, and the rest is shared. `./harness.sh`
works out which machine it is running on.

| Machine     | Energy source                            | What it covers   |
| ----------- | ---------------------------------------- | ---------------- |
| `orin-nano` | INA3221 `VDD_IN`                         | whole module     |
| `nano-2gb`  | none, the 2GB board has no power monitor | speed only       |
| `apple-m4`  | Apple energy counters through Zeus       | CPU + GPU + DRAM |
| `rtx8000`   | NVML power reading, sampled every 20 ms  | GPU only         |

A machine that cannot measure energy still runs. Its log says
`energy: not measurable` with the reason, and reports speed.

The energy numbers cover different things on different machines, so compare
joules across machines with that in mind.

On macOS 27 the Apple CPU and DRAM counters only refresh while a root sampler is
running, so on the Mac the harness keeps `sudo powermetrics` going in the
background for the length of the run and stops it afterwards.

## Known problems

- After about seven hours one write to the SD card failed its checksum
  (`mmc0: error -84` in `dmesg`) and the root filesystem went read-only. A full
  `e2fsck` afterwards found nothing to repair. Logs written after that point
  were lost, so check `dmesg | grep mmc0` before a long sweep. Running the system
  from an NVMe SSD avoids the SD card altogether.
- The board has no clock battery. Wait until `timedatectl` says the clock is
  synchronized before measuring, or a clock jump can land inside a trial.
