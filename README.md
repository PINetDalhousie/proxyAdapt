# proxyAdapt

Energy cost of LLM inference on edge and server hardware. Honours thesis (Fall 2026) at Dalhousie
under Dr Israat Haque; it builds on a directed study from Summer 2026.

This repository holds the measurement harness, the raw logs from every run, and
the code that turns those logs into tables and figures. The current work runs the same llama.cpp
workload on a Jetson Orin Nano Super, an Apple M4 laptop and a Quadro RTX 8000 server.

To set a machine up and reproduce the results start with
[docs/setup-from-scratch.md](docs/setup-from-scratch.md).

## Directed study (vLLM): what was measured

Energy per generated token (J/tok) for LLM inference, and the latency it buys,
under three runtime knobs:

| Knob           | Layer it acts on | How it is set                                           |
| -------------- | ---------------- | ------------------------------------------------------- |
| Batching       | serving system   | vLLM `max_num_seqs`                                     |
| Prefix caching | model / KV cache | vLLM `enable_prefix_caching`                            |
| GPU frequency  | hardware         | `nvidia-smi -lgc` (NVIDIA), `pmset` power modes (Apple) |

The same harness runs on both a unified-memory Apple Silicon machine and a
discrete NVIDIA server GPU, so results across the two are directly comparable.

## Layout

```
shared/            energy backend selection and idle-baseline calibration
  energy.py          picks NVML or Apple IOReport at import; nothing else is platform-aware
  zeus_wrapper.py    IdleBaseline: calibrate(), then measure() as a context manager
  prompts.py         fixed Alpaca prompt pool for the batch-size sweep

experiments/       code only, no data
  gpu_sweep/         main sweep: 4 workload configs x 3 models
  gpu_ttft_tpot/     same sweep instrumented for TTFT and per-token latency
  batch_size/        batch-size sweep, 1 to 128, at a fixed clock (NVIDIA)
  idle_baseline/     standalone idle-power characterisation
  mhz_probe/         reads the actual steady-state clock under load
  clock/             NVIDIA clock lock / reset / sweep helpers
  plot_results/      per-experiment diagnostic figures -> figures/<experiment>/
  report_figures/    parse_logs.py + build_charts.py -> figures/report/, every figure in the report

harness/           llama.cpp harness: same command on every machine (see below)
  core.py            trial loop, idle subtraction, log format; knows nothing about hardware
  meters.py          where the joules come from: INA3221 (Jetson), Apple counters, NVML, or none
  machines.py        one class per board: which meter it has and what state it is in
  engines.py         starts llama-server and times requests from the client side
  workloads.py       prompt sets: single, seq8, batch8 (the vLLM shapes) and ifeval100 / ifeval
harness.sh         runs the harness on whatever machine this is

runners/           top-level drivers
  apple.sh           Apple sweeps; optionally switches power mode (needs sudo)
  nvidia.sh          NVIDIA sweep at the currently locked clock
  sweep.sh           llama.cpp harness: every model through every workload on one machine
  jetson_setup.sh    one-time setup on a Jetson Orin Nano: build llama.cpp, fetch models
  askpass.sh         lets sudo read a password file (Mac powermetrics)

docs/
  jetson-orin-nano.md   setting up the Orin Nano, from a blank SD card to a measured run
  jetson-nano-2gb.md    the Nano 2GB: cross-compiled build, what fits, speed check
  design-choices.md     why llama.cpp, the models, the workload and the energy sources

data/              every measurement; the source of truth
  apple/<experiment>/     <model>__pm-<mode>__n<N>.log
  nvidia/<experiment>/    <model>__clk-<mhz>__n<N>.log
  nvidia/batch_size/      <model>__batchsweep__n<N>.log
  orin-nano/llamacpp_<workload>/   <model>__pm-<mode>__n<N>.log, from the harness
  rtx8000/llamacpp_<workload>/     <model>__clk-default__n<N>.log, from the harness
  nano-2gb/llamacpp_bench/         llama-bench speed logs, GPU and CPU
  probes/{mhz,idle}/      hardware captures, not measured runs
  probes/nvidia/          supported-clock dump for the RTX 8000 (121 steps, 300-2100 MHz)
  eval_accuracy/          lm-eval-harness output, per model

figures/           generated from data/; safe to delete and regenerate
```

The filename carries three fields, `<model>__<knob>__n<trials>`, separated by a
double underscore because model names already contain hyphens and dots. Platform
lives in the path, so an Apple and an NVIDIA run of the same model cannot collide.
Putting the trial count in the name means coverage is auditable with `ls`, and a
re-run at a different n sits alongside the old one instead of silently replacing it.

Raw logs are kept rather than summaries, so every number in the report traces back
to the trials it came from, and changing how a metric is derived does not require
re-measuring.

## The llama.cpp harness

The vLLM experiments above produced the report. Edge boards run llama.cpp
instead, so `harness/` measures llama.cpp the same way on every machine. Each
board only supplies how it reads energy and what state it is in; a board that
cannot measure energy (the Jetson Nano 2GB) still runs and reports speed, with
the log saying why there is no energy number.

```bash
./harness.sh check                     # what this machine can measure
./harness.sh run --model <file.gguf> --workload single
./runners/sweep.sh orin-nano           # every model and workload, logs under data/
```

`ifeval100` and `ifeval` are the edge workload: the first 100 (or all 541)
prompts from Google's IFEval set, sent one at a time in the model's chat format,
up to 500 tokens out, 1024 context. Each prompt is its own measured trial, so
the log has one line per prompt and a total at the end. The prompts are
downloaded once and checked against their SHA-256. The other three are the
shapes from the vLLM sweeps, kept so old and new runs can be compared. `ifeval-c2`, `ifeval-c4` and
`ifeval-c8` send all 541 prompts with that many clients at once and measure the whole pass as one window.

| Machine     | Energy source               | What it covers                  |
| ----------- | --------------------------- | ------------------------------- |
| `orin-nano` | INA3221 `VDD_IN`            | whole board                     |
| `nano-2gb`  | none                        | speed only                      |
| `apple-m4`  | Apple counters through Zeus | CPU + GPU + DRAM                |
| `rtx8000`   | NVML power, sampled         | GPU only, or CPU + GPU + DRAM with `RAPL=1` |

Set `RAPL=1` on gpu4 to add the CPU and memory, so the RTX covers the same as the Mac. Without it the
joules cover different parts of each machine, so compare across machines with that in mind. Python 3.12 or newer; `uv run` handles it.

### Reproducing the results

1. Set up the board with `docs/jetson-orin-nano.md` (Orin) or
   `docs/jetson-nano-2gb.md` (Nano 2GB). It ends with `./harness.sh check`,
   which tells you whether the setup is right: it should find the board, the
   power sensor, llama.cpp and the four models.
2. Run every model through every workload:

   ```bash
   KNOB=pm-25w ./runners/sweep.sh orin-nano ifeval
   ```

3. Compare the logs in `data/<machine>/llamacpp_<workload>/` with ours. `python3 analysis/pass_variance.py orin-nano`
   prints the tokens, J/token and speed of every pass.

Why each setting (llama.cpp, the models, the 500-token cap, the energy sources)
is what it is: `docs/design-choices.md`.

## Setup

Python 3.12 and a virtual environment. vLLM differs by platform, so there is one
requirements file each:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-apple.txt     # or requirements-nvidia.txt
```

- **Apple Silicon**: `vllm` plus the `vllm-metal` backend, and
  `zeus-apple-silicon` for the energy counters. Weights run as `bfloat16`.
- **NVIDIA**: the CUDA `vllm` build and `zeus` (NVML backend). Weights run as
  `float16`.

`shared/energy.py` chooses the backend at import time, so no experiment script
contains a platform conditional.

One platform constraint is hard-coded because it is a property of the hardware,
not a preference:

- The RTX 8000 is Turing and has no `bfloat16`, so NVIDIA runs force `float16`.

## Running an experiment

Each runner prompts for a model, so pipe the choice in:

```bash
echo 1 | .venv/bin/python experiments/gpu_sweep/run.py
```

Choices are `1` Qwen2.5-0.5B-Instruct, `2` Qwen2.5-1.5B-Instruct,
`3` Llama-3.2-1B-Instruct.

Full sweeps:

```bash
./runners/apple.sh                     # both experiments, current power mode
./runners/apple.sh gpu_sweep           # one experiment, current power mode
./runners/apple.sh all low high auto   # every mode; needs sudo for pmset
./runners/nvidia.sh                    # NVIDIA at the currently locked clock
CLOCKS="300 450 600 750 900 1050 1200 1350 1500 1800 2100" \
    bash experiments/clock/sweep_clocks.sh   # lock each clock in turn, run nvidia.sh, reset
CLK=900 bash experiments/batch_size/rerun_batch.sh   # batch-size sweep, all three models
```

`sweep_clocks.sh` reads the clock back before measuring and resets it at the end
even if a point fails. On gpu4 it is submitted through the GPU queue with the
reset script as the cleanup hook, so the card is never left locked.

Both skip any configuration already recorded at the requested trial count, so a
re-run only fills gaps. Each writes through a temp file and replaces the target
log only on success, so a failed run cannot destroy good data.

Then regenerate figures without re-measuring:

```bash
.venv/bin/python experiments/report_figures/parse_logs.py    # logs -> figures/report/data.json
.venv/bin/python experiments/report_figures/build_charts.py  # data.json -> figures/report/*.png
.venv/bin/python experiments/plot_results/run.py             # per-experiment diagnostics
```

## Measurement protocol

Every configuration is measured the same way:

1. **Idle calibration** - five one-second windows with no work running, giving
   mean idle power and its standard deviation. Recalibrated per experiment,
   because idle power depends on the power mode and the locked clock.
2. **Warm-up** - one full run, discarded, to absorb model loading and kernel
   compilation.
3. **Ten measured trials** - controlled by `N_TRIALS` (default 10).
4. **Idle subtraction** - per trial, `J_net = J_raw - P_idle * t_wall`. Both raw
   and net are recorded so the size of the correction is always visible.
5. **Aggregation** - mean over the measured trials; error bars in the figures are
   95% confidence intervals, `t(0.975, 9) = 2.262` times the standard error.

TTFT is the one exception to the ten-trial rule. It needs a request that stops
after its first token, so each configuration probes it separately: five
single-token calls, the first two discarded, median of the rest. It is reported
without an interval. TPOT is then derived per trial as
`(wall - TTFT) / tokens after the first`.

```bash
N_TRIALS=10 ./runners/apple.sh          # default is already 10
```

A cool-down is inserted between experiments. Without it an idle calibration
taken straight after a heavy run measures a machine that has not settled, which
inflates `P_idle` and over-subtracts from everything that follows.

## Workload configurations

| Config           | Prompts | `max_num_seqs` | Prefix cache | What it isolates                                  |
| ---------------- | ------- | -------------- | ------------ | ------------------------------------------------- |
| `single`         | 1       | 4              | on           | One request alone; no batching opportunity exists |
| `seqs1`          | 8       | 1              | on           | Eight requests the engine may not batch           |
| `batch_no_cache` | 8       | 8              | off          | Batched, prefix reuse disabled                    |
| `batch_cache`    | 8       | 8              | on           | Batched, prefix reuse enabled                     |

`seqs1` vs `batch_cache` is the controlled comparison for batching: same prompts,
same token budget, same cache setting, only `max_num_seqs` differs. `single` is a
different question - the cost of one request when there is nothing to batch it
with.

The batch-size sweep (`experiments/batch_size/`) is a separate experiment with
its own prompt pool (`shared/prompts.py`): instruction-only Alpaca entries of 3
to 40 words, sampled once with a fixed seed and served under a shared system
prompt, so a batch of 128 is 128 distinct requests and every run sees the same
ones. It runs
batch sizes 1, 2, 4, 8, 16, 24, 32, 48, 64, 96 and 128 with `max_num_seqs=128`,
128 output tokens per request, prefix cache on, at a locked 900 MHz.

## Metrics

| Metric           | Definition                                                                                                               |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------ |
| J/tok (net)      | `(J_raw - P_idle * t_wall) / tokens_generated`. Primary efficiency metric, lower is better                               |
| J/tok (raw)      | Uncorrected, recorded alongside so the idle correction is visible                                                        |
| TTFT             | Time from request submission to first generated token (ms)                                                               |
| TPOT             | Mean interval between successive output tokens once generating (ms), per trial: `(wall - TTFT) / tokens after the first` |
| Wall time        | End-to-end run duration (s); also the multiplier in the idle subtraction                                                 |
| Throughput       | Tokens generated per second                                                                                              |
| Idle power       | Calibrated idle draw (W) with standard deviation                                                                         |
| Steady-state MHz | Measured clock under sustained load, via `powermetrics` or the locked NVIDIA clock                                       |

## Log format

Runners write plain text to `data/<platform>/<experiment>/<model>__<knob>__n<N>.log`.
Each log opens with the idle calibration block, then one block per workload
configuration with a line per trial and a summary.

`experiments/plot_results/run.py` parses these. It determines the platform from
the `backend:` line **inside** each file rather than from the name: vLLM prints
`CUDAGraphMode` and `cudagraph_metrics` on Apple as well, so any check for "CUDA"
in the text matches every Apple log and would mislabel the lot. Where more than
one trial count exists for a configuration, the highest n is used.

One thing in the data to know about:

- Seven NVIDIA trials out of 3,210 have a negative `J_net`: the raw counter read
  below the idle floor over a 0.2 s window. They are kept, not filtered; dropping
  them would bias the means upward.

Superseded runs are not kept in the tree. Git history holds every earlier version,
for example:

```bash
git show f40ea9a:experiments/gpu_sweep/logs/qwen-0.5b_pm-auto.log
```
