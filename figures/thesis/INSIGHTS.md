# Thesis figures: what they show

Every number here is in `numbers.txt` or the CSV next to the figure. Rebuild everything with
`uv run --with matplotlib python analysis/thesis_figures.py`. Means are over 5 passes of the 541 IFEval prompts;
error bars are 95% confidence intervals across passes (t distribution). Four RTX passes are dropped by one rule
(idle baseline over 1.25 times the other passes while raw energy matches them), listed in `analysis/common.py`.

## knob_orin.png, knob_mac.png, knob_rtx_cap.png: the power knob on each machine

The power knob does something different on each machine.

On the Orin the lowest mode is the cheapest per token for every model. 15 W uses 26.6 to 27.9% less net energy per
token than MAXN SUPER and is 34.8 to 37.1% slower; 25 W sits close to MAXN SUPER (4.1 to 5.0% less energy, 6.6 to
7.5% slower). The module draws 8.8 to 10.5 W in 15 W and 14.8 to 18.6 W in MAXN SUPER, against an idle floor of
about 3.5 W. The passes agree to within 0.19% (median CI), so every difference here is real.

On the Mac, Low Power holds the whole chip near 8 W (7.8 to 8.5 W for every model) and cuts energy per token by 58.0
to 67.1% against High Power, at 53.4 to 63.5% lower speed. The surprise is Automatic: it keeps 96 to 100% of High
Power's speed and uses 10.3 to 44.6% less energy per token. High Power draws up to 27 W more (Llama 3.2 1B: 60.9 W
against 33.7 W) and buys almost nothing for it. The saving in Automatic is not there from the start: for about the first minute
of load Automatic draws as much as High Power, then macOS turns it down (Llama 3.2 1B: 56 W in the first minute,
27 to 32 W after 2.5 minutes, at 2 to 4% lower speed). A short burst of requests in Automatic therefore costs what
High Power costs; the bars are averages over whole passes of 7 to 27 minutes. In the first minute the CPU draws
34 to 36 W and the GPU 19 to 21 W, so most of the power goes to the CPU while the GPU does the decoding. The Mac's passes spread more than the other machines' (median CI 4.0% of the mean).

On the RTX the limit matters only where it bites. 200 W changes nothing measurable: at 260 W the GPU, CPU and DRAM together
average 204 to 223 W, so a 200 W GPU limit rarely binds. 150 W uses 11.9 to 16.7% less net energy per token than the 260 W default at 2.3 to 17.5% lower
speed. 100 W is a trap: for every model except Qwen2.5 0.5B the card drops to its 300 MHz floor (speed and raw energy
match the 300 MHz pinned runs within a few percent), speed falls 78 to 80% and energy
per token rises 2.4 to 2.7 times.

Guideline: on the Orin and the Mac, the lowest setting is the most energy-efficient one if the latency allows it;
on the Mac, Automatic is the better default than High Power. On the RTX, a 150 W limit is the cheap setting; a
limit low enough to force the floor clock costs far more energy than it saves in power.

## rtx_clock_sweep.png: pinning the RTX clock

Net energy per token is U-shaped in the pinned clock, as in the August report, but now on the full IFEval workload.
The minimum is at 1050 MHz for four models and 1200 MHz for Qwen2.5 0.5B, 2.5 to 20.7% under 2100 MHz, at 13 to 18%
lower speed. Neighbouring clocks are within a few percent of each other, so the minimum is a band (about 900 to
1200 MHz), not a point. The bottom of the range is the expensive end: 300 MHz costs 3.0 to 3.1 times the minimum.
Time to first token changes little above 900 MHz (Qwen2.5 3B: 58 ms at 900, 45 ms at 2100) and climbs below 600 MHz
(172 ms at 300).

The 150 W limit lands in the same place without pinning anything: its speed matches the 1050 to 1200 MHz pins for
four models (Qwen2.5 0.5B runs at its 2100 MHz speed). A power limit and a pinned clock are two ways to reach the
same operating point.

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

More concurrent users make tokens cheaper on every machine. From 1 to 8 users net energy per token falls 2.4 to 2.6
times on the RTX, 4.4 to 6.5 times on the Mac and 4.3 to 7.2 times on the Orin. The cost is latency, and it is
smallest where the gain is largest: median request latency rises only 1.14 to 1.29 times on the Orin (2.63 for
Qwen2.5 0.5B), 1.7 to 2.0 times on the Mac and 2.8 to 3.1 times on the RTX. On the RTX throughput peaks at 32 users and
energy per token bottoms out at 64 (32 for Qwen2.5 0.5B), then rises again at 128. The Mac and Orin are
still improving at the highest level tested (8 and 16 users), so their best point is not known.

## open_loop.png: how many requests per second each machine sustains

With Poisson arrivals and p90 time to first token of 2 s as the limit, the highest rate held in all 5 passes is:

| Model | Orin | Mac | RTX |
|---|---|---|---|
| Llama 3.2 1B | 0.476 | 1.449 | 2.866 |
| Qwen2.5 3B | 0.141 (0.281 passes 3 of 5) | 0.738 | 2.200 |

The most each machine served (ceiling) is 0.928, 2.504 and 3.449 req/s for Llama 3.2 1B and 0.552, 1.295 and 2.735
for Qwen2.5 3B, below the closed-loop rate the offered rates were scaled from (8 users on the Orin and Mac, 32 on the
RTX) on every machine. At its sustained rate the Mac has the lowest net
energy per token of the three (0.075 and 0.146 J/token), but the three points are at different offered rates, so
this is not a like-for-like energy comparison.

## model_size.png: model size and family

Energy per token rises with the model file size on every machine, and the family matters little at equal size:
Llama 3.2 3B against Qwen2.5 3B is 0.99 (RTX), 1.03 (Mac) and 1.03 (Orin) in net energy per token and 1.08, 1.03 and
1.00 in speed. Llama 3.2 1B (0.81 GB) sits between Qwen2.5 0.5B and 1.5B, as its size predicts. Adding a second
family therefore does not change any conclusion drawn from the Qwen models.

## Comparing the machines (numbers.txt, cross machine block)

At each machine's default setting and one user, the RTX uses 1.86 to 3.87 times the Orin's net energy per token and
the Mac 0.66 to 1.24 times (less than the Orin for both 3B models), while being 4.1 to 7.3 and 3.3 to 4.4 times
faster. With 8 users the RTX gap widens to 4.76 to 6.85 times; the Mac stays at 0.96 to 1.20 times. The meters cover
different scopes (whole module, CPU + GPU + DRAM, GPU + CPU package + DRAM), so these are ratios between measurements,
not between machines in a lab.
