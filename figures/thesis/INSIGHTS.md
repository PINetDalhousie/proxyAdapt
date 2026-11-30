# Thesis figures: what they show and why

Every number here is in `numbers.txt` or the CSV next to the figure. Rebuild everything with
`uv run --with matplotlib python analysis/thesis_figures.py`. Means are over 5 passes of the 541 IFEval prompts;
error bars are 95% confidence intervals across passes (t distribution). Four RTX passes are dropped by one rule
(idle baseline over 1.25 times the other passes while raw energy matches them), listed in `analysis/common.py`.
`passes.csv` lists the passes behind every configuration (211 configurations, 1051 passes; four have n = 4, all
Llama 3.2 1B on the RTX: 1050 MHz and 2, 16 and 64 users).

Two speeds are used. "Speed per request" in the knob figures is a request's tokens over its whole time, first
token included, averaged over requests. "Decode speed" in `decode.csv` and `bandwidth.png` leaves out the first
token: (tokens - 1) / (wall - TTFT). Throughput with several users, and the speed in `power_speed.png`, is all
tokens over all request time, so net J/token is exactly net power divided by it.

## bandwidth.png: what limits one request

Decode reads every weight once per token, so traffic = decode speed x bytes per token (from the GGUF tensor
table, `model_bytes.csv`; the KV cache adds 0.5 to 1.5%). Against the vendor peaks (102, 273, 672 GB/s) no machine
gets close with one user: the Orin reaches 32 to 41%, the Mac 40 to 71%, the RTX 21 to 48%.

Each machine stops short for a different reason:

- Orin: the GPU is the limit, not memory. Speed follows the GPU clock limit of the power mode (15 W has 60% of the
  MAXN SUPER clock limit and 63 to 65% of its decode speed; 25 W has 90% and 93%), and tegrastats on 18 Nov showed
  the GPU 93% busy with the memory controller 39% busy, which matches our 38% estimate for the same model.
- RTX: speed grows with the core clock until about 1350 to 1500 MHz and then stops (panel b), at 42 to 48% of peak
  for the 3B models. A fit of time per token against bytes gives about 1.7 ms of fixed cost per token at the default
  clock. Adding a cost per layer fits much better (about 75 us per layer), so a likely cause is per-layer overhead
  (kernel launches); only five models, so this is a hypothesis.
- Mac: closest to the roof. The same fit gives 1.5 ms fixed plus bytes at 216 GB/s (79% of peak).

The fixed cost per token is why the small models are furthest from the peak on the Mac and RTX, and why speed
ratios between machines are not the bandwidth ratios: the Mac is 3.4 to 4.7 times the Orin's decode speed with 2.7
times its bandwidth, the RTX only 1.3 to 1.7 times the Mac with 2.5 times its bandwidth.

## knob_orin.png, knob_mac.png, knob_rtx_cap.png and power_speed.png: the power knob

Energy per token is average power divided by speed. `power_speed.png` draws exactly that: net power against speed,
so energy per token is the slope of the line from the origin, and the cheapest setting is the point on the
flattest line.

On the Orin the lowest mode is the cheapest per token for every model. 15 W uses 26.6 to 27.9% less net energy per
token than MAXN SUPER and is 34.8 to 37.1% slower per request. The reason: net power falls 53% while speed falls
35 to 37%, about as much as the GPU clock limit (40%). Lower clocks usually run at lower voltage, which would explain it, but
the rail voltage was not logged. The idle floor (3.5 W) is 34 to 40% of the raw energy per token at 15 W against
19 to 24% at MAXN SUPER. We did not test the 7 W mode, which another llama.cpp study on the original Orin Nano found
worse than 15 W on both speed and energy, so "lowest is cheapest" only holds over the three modes we ran.

On the Mac, Low Power holds the chip near 8 W (7.8 to 8.5 W for every model) and cuts energy per token by 58.0 to
67.1% against High Power, at 53.4 to 63.5% lower speed: net power falls 82 to 89%, speed 55 to 65%. Automatic keeps
96 to 100% of High Power's speed and uses 10.3 to 44.6% less energy per token. The saving is not there from the
start: for about the first minute of load Automatic draws as much as High Power, then macOS turns it down (Llama 3.2
1B: 56 W in the first minute, 25 W less after five minutes, at 4% lower speed). The GPU drew at most 20.6 W while
decoding (powermetrics probe), so at least 4 to 9 W of that drop has to come from outside the GPU; which part
falls was not measured. In the first minute the CPU draws 34 to 36 W and the GPU 19 to 21 W even though the GPU does
the decoding. A busy-waiting CPU thread pool in llama.cpp (polling is on by default) is a possible reason; not tested.

The Mac's passes spread more than the other machines' (median CI 4.0% of the mean, against 0.2% on the Orin and
1.2% on the RTX). Most of it is whole passes that run 6 to 24% slower from start to end; those passes also read a
higher idle baseline (median 1.5 W against 0.6 W), which points to other work on the shared Mac at the time
(`research/analysis/mac_pass_groups.py`, cause not proven).

On the RTX the limit matters only where it bites. 200 W changes little (1.1 to 2.5% less energy per token, 0.3 to 0.9% lower speed): at 260 W the GPU, CPU and DRAM
together average 204 to 223 W, so a 200 W GPU limit rarely binds. 150 W uses 11.9 to 16.7% less net energy per token
than the 260 W default at 2.3 to 17.5% lower speed, and lands at the speed and power of the 1050 to 1200 MHz pins.
100 W is a trap: for every model except Qwen2.5 0.5B the card sits at its 300 MHz floor (speed and power match the
300 MHz pinned runs), speed falls 78 to 80% while net power only halves, so energy per token rises 2.4 to 2.7 times.
Even at 300 MHz the larger models draw 122 to 128 W in total, and that floor rises with the memory traffic (0.56 W
per GB/s across the five models). Qwen2.5 0.5B moves the fewest bytes, draws 111 W at 300 MHz, and so has room under
100 W to run at about the 750 MHz speed.

Guideline: on the Orin and the Mac, the lowest setting we tested is the most energy-efficient if the latency
allows it; on the Mac, Automatic is the better default than High Power. On the RTX, a 150 W limit is the cheap
setting; a limit low enough to force the floor clock costs far more energy than it saves in power.

## rtx_clock_sweep.png: pinning the RTX clock

Net energy per token is U-shaped in the pinned clock. The minimum is at 1050 MHz for four models and 1200 MHz for
Qwen2.5 0.5B, 2.5 to 20.7% under 2100 MHz, at 13 to 18% lower speed. The left arm is the strong one: 300 MHz costs
3.0 to 3.1 times the minimum because the card still draws 75 to 91 W above idle while it makes 27 to 72 tokens per
second instead of 123 to 291 at the best clock.
If that floor does not depend on the clock, it alone is 66 to 77% of the net energy per token at the best clock.

The right arm is weak and partly comes from the idle subtraction. From 1500 to 2100 MHz speed changes by under
0.5% and loaded power by 2 to 7 W (Qwen2.5 0.5B: +4.5% and +37 W), but the idle baseline measured at the pin rises
by 9 to 13 W, so net energy per token falls a little at 2100 MHz while raw energy per token rises 1 to 3%. Report
raw next to net for this sweep. Why loaded power stops rising is open (the loaded clock was not logged).

Time to first token changes little above 900 MHz (Qwen2.5 3B: 58 ms at 900, 45 ms at 2100) and climbs below 600
MHz (172 ms at 300): prefill is compute work and follows the clock.

## normalised.png: the three knobs on one scale

Each machine is divided by its own top setting (MAXN SUPER, High Power, 260 W), using measured average power, so a
15 W Orin and a 260 W server can be read on one axis (Monzurul, 20 Nov). Mean over the five models:

| Setting | Power | Energy per token | Speed |
|---|---|---|---|
| Orin 15 W | 57% | 73% | 64% |
| Orin 25 W | 90% | 95% | 93% |
| Mac Low Power | 17% | 39% | 42% |
| Mac Automatic | 76% | 76% | 98% |
| RTX 150 W | 80% | 86% | 89% |
| RTX 100 W | 58% | 219% | 29% |

The Orin and Mac lines fall towards the origin: less power, less energy per token. The RTX line turns back up below
150 W. Mac Automatic is the only setting that saves energy at almost no speed cost.

## concurrency.png, concurrency_latency.png: more users

More concurrent users make tokens cheaper on every machine, because one decode step reads the weights once for
every sequence in the batch. From 1 to 8 users net energy per token falls 2.4 to 2.6 times on the RTX, 4.4 to 6.5
times on the Mac and 4.3 to 7.2 times on the Orin. Throughput rises 2.6 to 2.7 times, 3.9 to 4.8 times and 6.1 to
6.7 times (3.2 for Qwen2.5 0.5B on the Orin). Throughput at 1 user is now tokens over total request time, the same
definition as for the pools.

The size of the gain is set by how much each user slows down. At 8 users each user keeps 76 to 83% of its 1-user
speed on the Orin, about half on the Mac and a third on the RTX. On the Orin one sequence already keeps the GPU busy
but leaves the memory bus mostly idle, so extra sequences ride along (and llama.cpp's single-sequence kernel on this
board is slow, so 2 users are more than twice 1). On the RTX the single main thread of llama-server is already near
a full core at 8 users with the GPU under half busy (finding `rtx-knee-16-users`), so each step gets longer with
every user. On the Mac power also falls with users (Llama 3.2 1B: 61 W at 1 user, 39 W at 8), which is why its
energy gain is bigger than its throughput gain.

The cost is latency, and it is smallest where the gain is largest: median request latency rises only 1.14 to 1.29
times on the Orin (2.63 for Qwen2.5 0.5B, where the Orin's CPU becomes the limit and power drops), 1.7 to 2.0 times
on the Mac and 2.8 to 3.1 times on the RTX. On the RTX throughput peaks at 32 users and energy per token bottoms out
at 64 (32 for Qwen2.5 0.5B) because power keeps falling as the GPU waits on the main thread, then both get worse at
128. The Mac and Orin are still improving at the highest level tested (8 and 16 users), so their best point is not
known.

## open_loop.png: how many requests per second each machine sustains

With Poisson arrivals and p90 time to first token of 2 s as the limit, the highest rate held in all 5 passes is:

| Model | Orin | Mac | RTX |
|---|---|---|---|
| Llama 3.2 1B | 0.476 | 1.449 | 2.866 |
| Qwen2.5 3B | 0.141 (0.281 passes 3 of 5) | 0.738 | 2.200 |

That is 25 to 50% of the closed-loop rate on the Orin and Mac and 75% on the RTX. The next rate tested (50 to 90%)
fails in every pass, except Qwen2.5 3B on the Orin at 50%, which passes 3 of 5. The rates were tested in steps, so the real limit is somewhere between. The reason it is so far
below capacity is queueing: at the first failing rate the number of requests in flight (achieved rate x median
latency) is about the number of slots (7.9 of 8 on the Orin, 8 to 10 on the Mac, 25 to 32 of 32 on the RTX), so random
bursts fill every slot and new requests wait seconds for one. The most each machine served (ceiling) is 86 to 98% of
the closed-loop rate; the rest is the drain at the end of the run and the gaps between Poisson arrivals. At its
sustained rate the Mac has the lowest net energy per token of the three (0.075 and 0.146 J/token), but the three
points are at different offered rates, so this is not a like-for-like energy comparison.

## model_size.png: model size and family

Energy per token rises with the model on every machine. On the Orin it is proportional to the bytes read per token
(log-log slope 1.02), because time per token is too and power hardly changes. On the Mac and RTX it grows slower
(slope 0.61) because of the fixed cost per token above. Family matters little at equal size: Llama 3.2 3B against
Qwen2.5 3B is 0.99 (RTX), 1.03 (Mac) and 1.03 (Orin) in net energy per token and 1.08, 1.03 and 1.00 in speed per
request. Llama 3.2 3B reads 4.6% more bytes but has 28 layers to Qwen's 36, which fits the per-layer cost on the
RTX. Adding a second family therefore does not change any conclusion drawn from the Qwen models.

## Comparing the machines (numbers.txt, cross machine and machines blocks)

At each machine's default setting and one user, the RTX uses 1.86 to 3.87 times the Orin's net energy per token and
the Mac 0.66 to 1.24 times (less than the Orin for both 3B models), while being 4.3 to 7.5 and 3.3 to 4.6 times
faster. Per GB of weights read, the Orin spends about 0.33 J for every model, the Mac 0.22 to 0.39 J and the RTX 0.61
to 1.23 J: the RTX burns 166 to 186 W above idle to move far less than its peak. With 8 users the RTX gap widens to
4.76 to 6.85 times because its batching gain is the smallest; the Mac stays at 0.96 to 1.20 times. The default
matters: the Mac in Automatic beats the Orin at 25 W for every model but Qwen2.5 0.5B, and the Mac in Low Power beats
the Orin at 15 W for every model. The meters cover different scopes (whole module, CPU + GPU + DRAM, GPU + CPU package
+ DRAM), so these are ratios between measurements, not between machines in a lab.
