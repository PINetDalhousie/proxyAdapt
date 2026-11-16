# Setup from scratch

This takes you from a blank machine to the results tables. There are three machines. The energy
script and the sweep are the same on all of them, only the setup differs.

```mermaid
flowchart TB
    laptop["Mac M4 laptop: runs the Apple tests and drives the others"]
    orin["Jetson Orin Nano Super: 8 GB, INA3221 power sensor"]
    gpu4["gpu4 server: Xeon CPU and Quadro RTX 8000, shared with other students"]
    laptop -->|"ssh over Tailscale"| orin
    laptop -->|"ssh over the Dal VPN"| gpu4
```

| Machine | Id in the harness | Energy source | What the joules cover |
| --- | --- | --- | --- |
| Jetson Orin Nano Super | `orin-nano` | INA3221 `VDD_IN` | whole module |
| Apple M4 laptop | `apple-m4` | Apple counters through Zeus | CPU + GPU + DRAM |
| gpu4, Quadro RTX 8000 | `rtx8000` | NVML power, plus RAPL with `RAPL=1` | GPU only, or CPU + GPU + DRAM with `RAPL=1` |

The harness works out the machine itself (an arm64 Mac, the Jetson's device tree, or `nvidia-smi` for gpu4). Pass
`--machine <id>` to override it.

## 1. Every machine

You need git, Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/PINetDalhousie/proxyAdapt
cd proxyAdapt
```

llama.cpp is pinned at tag `v0.6.0` (commit `d812350`) on all three machines, and the four models
(Qwen2.5 0.5B, 1.5B and 3B, Llama 3.2 1B, all Q4_K_M) are the same files everywhere. The tag, the
model URLs and their SHA-256 are in `runners/jetson_setup.sh`. Build llama.cpp with the two cmake
lines in that script: `-DGGML_CUDA=ON` for the Orin and gpu4, nothing extra for the Mac (it uses Metal).
You only need the `llama-server` binary.

Check that the machine can measure what it should:

```bash
./harness.sh check
```

It lists the machine, the energy source, llama.cpp and the models. Nothing is run yet.

## 2. The Orin

Follow `docs/jetson-orin-nano.md` from flashing the SD card to the first toy run. It also covers
reaching the board from your laptop with Tailscale. Two settings matter for long runs:

- Memory: the board has 8 GB shared with the GPU. llama-server keeps a copy of every finished
  request in RAM, up to 8 GB by default, so a long run fills the board and it freezes after about
  50 minutes. `runners/sweep.sh` sets `LLAMA_ARG_CACHE_RAM=2048` for the Orin. If you call
  `harness.sh run` yourself, set it first: `export LLAMA_ARG_CACHE_RAM=2048`.
- Power mode: `sudo nvpmodel -q` shows it. We use 25W (`-m 1`) as the baseline, 15W is `-m 0` and
  MAXN_SUPER is `-m 2`. Do not change it while a run is going. The 7W mode needs a reboot to enter
  and to leave.

## 3. The Mac

Build llama.cpp (Metal) and put the models in a folder. The Apple energy counters only update while
`sudo powermetrics` is running, and the harness starts it for you. For that it needs your login
password from a file, so make one outside the repo and point `MAC_CRED` at it:

```bash
chmod 600 ~/mac-password.txt
MAC_CRED=~/mac-password.txt MODEL_DIR=~/models LLAMA_SERVER=~/llama.cpp/build/bin/llama-server \
    ./harness.sh check
```

The numbers depend on what else the Mac is doing, so for a real run:

- plug it in, close everything else, wait until `sysctl -n vm.loadavg` stays under 3,
- keep it in High Power mode: `pmset -g | grep powermode` should say 2 (0 is Automatic, 1 is Low Power,
  change it with `sudo pmset -a powermode 2`),
- do not close the lid, and run the sweep under `caffeinate -dimsu`.

Spotlight and Siri index for a while after a restart and the load stays high, so wait.

## 4. gpu4

gpu4 is shared with other students. It is only reachable through the Dal VPN (Cisco Secure Client), and
turning the VPN on switches Tailscale off on the laptop, so you reach the Orin or gpu4, not both. gpu4's
ssh resets the connection if you open many new ones in a row, so reuse one with this in `~/.ssh/config`:

```
Host gpu4
    HostName qiang-gpu4.research.cs.dal.ca
    User <your user>
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h-%p
    ControlPersist 10m
```

Check the testbed channel first so nobody else is on the GPU, then run everything through `gpu4mutex`
so two jobs never share it:

```bash
gpu4mutex submit --name my-sweep --dir ~/proxyAdapt --on-collision yield -- \
    env COOLDOWN=90 KNOB=clk-default bash runners/sweep.sh rtx8000 ifeval
gpu4mutex queue          # what is running
gpu4mutex logs <id> -f   # follow it
```

To pin the GPU clock use `experiments/clock/set_clock.sh <mhz>` and put
`--cleanup experiments/clock/reset_clock.sh` on the submit line so the clock is always released. The
scripts read the sudo password from `~/.gpu4_clk.bin` (or the file in `GPU4_CRED`).

To count CPU and memory energy next to the GPU, set `RAPL=1`. The RAPL counters are root only, so the
harness reads them through the same sudo password file. The log header then says
`energy: gpu + cpu package + dram (rapl)`. If the counters cannot be read the energy shows as not
measurable. The server is shared, so the header also prints the machine load: a run with a high load is
not a clean one.

## 5. Run the energy script

A first check with one short prompt:

```bash
./harness.sh run --model ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --workload single
```

On the Orin at 25W this gives about 80 tokens a second and about 0.12 J per token with the idle power
subtracted. The log shows an idle baseline, one line per trial and a summary. The energy is measured
inside the script: the meter reads the power sensor (or the counters) while the request runs, adds it up
over the time of the trial, and subtracts the idle power times the same time to get the net joules.

The real workload is IFEval, all 541 prompts, one at a time, up to 500 tokens:

```bash
KNOB=pm-25w ./runners/sweep.sh orin-nano ifeval
```

This runs the four models one after the other and writes a log for each into
`data/<machine>/llamacpp_ifeval/<model>__<knob>__n541.log`. `KNOB` is only the label in the file name,
you set the real power mode or clock yourself before starting. A model that already has a log with that
label is skipped, so a repeat needs a new label (`pm-25w-r2`) and logs are never overwritten.

| Workload | What it sends |
| --- | --- |
| `single`, `seq8`, `batch8` | the short toy prompts from the vLLM sweeps |
| `ifeval100`, `ifeval` | 100 or all 541 IFEval prompts, one at a time, each its own trial |
| `ifeval-c2`, `ifeval-c4`, `ifeval-c8` | all 541 prompts with 2, 4 or 8 clients at once, the whole pass is one trial |
| `ifeval16-c4` | 16 prompts with 4 clients, for testing |

The Llama 3.2 chat template writes today's date into the prompt, which changes its answers from day to
day. The harness fixes the date, so a rerun on another day gives the same tokens.

## 6. Settings we vary

| Setting | Orin | RTX 8000 | Mac |
| --- | --- | --- | --- |
| Power mode or GPU frequency | `sudo nvpmodel -m 0\|1\|2` (15W, 25W, MAXN_SUPER); exact clock with `echo <hz> \| sudo tee /sys/class/devfreq/17000000.gpu/{min,max}_freq` (306 to 1020 MHz) | `sudo nvidia-smi -lgc <mhz>,<mhz>` (300 to 2100), reset with `-rgc` | `sudo pmset -a powermode 0\|1\|2` (the Mac has no clock control) |
| Concurrency | `ifeval-c2`, `-c4`, `-c8` | same | same |

## 7. Passes and reading the results

We run each configuration five times (labels `-r2` to `-r5`, or `-soc1` to `-soc5` for the
cpu+gpu+dram runs on gpu4). The scripts in `analysis/` read the logs:

```bash
python3 analysis/pass_variance.py orin-nano                    # tokens, J/token, speed and idle per pass
python3 analysis/knob_table.py orin-nano pm-25w pm-15w         # one column per setting
python3 analysis/clock_sweep.py rtx8000 gpu                    # energy against clock, gpu-only logs
python3 analysis/clock_sweep.py rtx8000 soc                    # the same with cpu and memory counted
```

For the Orin at 25W the full run should come out around 0.124, 0.270, 0.331 and 0.642 net J/token for
Qwen 0.5B, Llama 1B, Qwen 1.5B and Qwen 3B (speeds 78, 47, 33 and 20 tokens a second), and
repeats should agree to within a percent. Why each setting is what it is: `docs/design-choices.md`.

## 8. Things that go wrong

- The Orin freezes after about 50 minutes and ssh hangs: the request cache filled the memory, see
  section 2.
- The Mac log says "apple counters did not update" for most trials: it has happened from the second
  model of a pass on, for a reason we have not found. The log says which counter read zero. The speed
  is still valid, move the log out and rerun that model.
- Results differ a lot between passes on the Mac: another process was using it. Look at the idle
  baseline in the log header.
- gpu4 refuses to connect with "Connection reset": either the VPN is off, or you opened too many
  connections, wait ten minutes and use one shared connection.
- Tailscale or the VPN stops working when the other is on, see section 4.
