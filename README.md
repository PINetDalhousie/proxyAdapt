# proxyAdapt

Directed study (Summer 2026): characterising the energy cost of LLM inference
across edge and server hardware.
Supervisor: Dr Israat Haque, Dalhousie University.

This repository holds the measurement harness, the raw logs from every run, and
the plotting code that turns those logs into the figures used in the report.

## What this measures

Energy per generated token (J/tok) for LLM inference, and the latency it buys,
under three runtime knobs:

| Knob | Layer it acts on | How it is set |
|---|---|---|
| Batching | serving system | vLLM `max_num_seqs` |
| Prefix caching | model / KV cache | vLLM `enable_prefix_caching` |
| GPU frequency | hardware | `nvidia-smi -lgc` (NVIDIA), `pmset` power modes (Apple) |

The same harness runs on both a unified-memory Apple Silicon machine and a
discrete NVIDIA server GPU, so results across the two are directly comparable.

## Layout

```
shared/            energy backend selection and idle-baseline calibration
  energy.py          picks NVML or Apple IOReport at import; nothing else is platform-aware
  zeus_wrapper.py    IdleBaseline: calibrate(), then measure() as a context manager

experiments/
  gpu_sweep/         main sweep: 4 workload configs x 3 models, per power mode
  gpu_ttft_tpot/     same sweep instrumented for time-to-first-token and per-token latency
  cpu_sweep/         CPU baseline via transformers, for the GPU-vs-CPU contrast
  idle_baseline/     standalone idle-power characterisation
  mhz_probe/         reads the actual steady-state clock under load
  clock/             NVIDIA clock lock / reset / sweep helpers
  plot_results/      parses logs from the above and renders figures

eval_results/      lm-eval-harness accuracy output, per model
rerun_all.sh       full sweep across all three macOS power modes (needs sudo for pmset)
rerun_nvidia.sh    NVIDIA equivalent
run_n10_apple.sh   Apple sweep at n=10 in the current power mode (no sudo)
```

Each experiment directory owns its `logs/` (raw run output, committed) and
`figs/` (generated, regenerable). Logs are kept rather than only summaries so
every number in the report can be traced to the trials it came from, and so a
change in how a metric is derived does not require re-running anything.

## Setup

Python 3.11+ and a virtual environment. vLLM differs by platform:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # see platform note below
```

- **Apple Silicon**: `vllm` plus the `vllm-metal` backend, and
  `zeus-apple-silicon` for the energy counters.
- **NVIDIA**: the standard CUDA `vllm` build and `zeus` (NVML backend).

`shared/energy.py` chooses the backend at import time, so no experiment script
contains a platform conditional.

Two platform constraints are hard-coded because they are properties of the
hardware, not preferences:

- The RTX 8000 is Turing and has no `bfloat16`, so NVIDIA runs force `float16`.
- The NVIDIA card is shared, so the harness caps its allocation at 30% of device
  memory (`GPU_MEM_FRAC`). This bounds the KV cache and therefore the largest
  batch that will fit.

## Running an experiment

Each runner prompts for a model, so pipe the choice in:

```bash
echo 1 | .venv/bin/python experiments/gpu_sweep/run.py
```

Choices are `1` Qwen2.5-0.5B-Instruct, `2` Qwen2.5-1.5B-Instruct,
`3` Llama-3.2-1B-Instruct.

Full sweeps:

```bash
./rerun_all.sh        # all three macOS power modes; needs sudo for pmset
./run_n10_apple.sh    # current power mode only, n=10, no sudo
./rerun_nvidia.sh     # NVIDIA
```

Then regenerate figures without re-measuring:

```bash
.venv/bin/python experiments/plot_results/run.py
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
   95% confidence intervals.

```bash
N_TRIALS=10 ./run_n10_apple.sh     # default is already 10
```

A cool-down is inserted between experiments. Without it an idle calibration
taken straight after a heavy run measures a machine that has not settled, which
inflates `P_idle` and over-subtracts from everything that follows.

## Workload configurations

| Config | Prompts | `max_num_seqs` | Prefix cache | What it isolates |
|---|---|---|---|---|
| `single` | 1 | 4 | on | One request alone; no batching opportunity exists |
| `seqs1` | 8 | 1 | on | Eight requests the engine may not batch |
| `batch_no_cache` | 8 | 8 | off | Batched, prefix reuse disabled |
| `batch_cache` | 8 | 8 | on | Batched, prefix reuse enabled |

`seqs1` vs `batch_cache` is the controlled comparison for batching: same prompts,
same token budget, same cache setting, only `max_num_seqs` differs. `single` is a
different question - the cost of one request when there is nothing to batch it
with.

## Metrics

| Metric | Definition |
|---|---|
| J/tok (net) | `(J_raw - P_idle * t_wall) / tokens_generated`. Primary efficiency metric, lower is better |
| J/tok (raw) | Uncorrected, recorded alongside so the idle correction is visible |
| TTFT | Time from request submission to first generated token (ms) |
| TPOT | Mean interval between successive output tokens once generating (ms) |
| Wall time | End-to-end run duration (s); also the multiplier in the idle subtraction |
| Throughput | Tokens generated per second |
| Idle power | Calibrated idle draw (W) with standard deviation |
| Steady-state MHz | Measured clock under sustained load, via `powermetrics` or the locked NVIDIA clock |

## Log format

Runners write plain text to `experiments/<name>/logs/<model>_pm-<mode>.log`. Each
log contains the idle calibration block, then one block per workload
configuration with a line per trial and a summary. `experiments/plot_results/`
parses these; the parser keys on the source directory as well as the filename,
because the same model and mode names appear under more than one experiment.

Logs from the earlier five-trial protocol are preserved under
`logs/n5-archive/` rather than overwritten.
