# Thesis figures: what they show

All numbers are copied from the CSVs next to the figures, which `analysis/thesis_figures.py` writes. Means are over 5 passes unless stated.

## orin_power_modes.png (orin_power_modes.csv)

Raising the power mode makes the Orin Nano faster but costs more energy per token. For Qwen2.5 3B, 25 W gives 20.0 tok/s at 0.641 J/token, against 13.6 tok/s at 0.494 J/token in 15 W. MAXN SUPER adds only a little over 25 W (21.6 tok/s at 0.672 J/token). The same ordering holds for all four models.

Guideline: if energy per token is what matters, run 15 W. It saves about 23% against 25 W on the 3B model (0.494 against 0.641) and 25% on the 0.5B model (0.0933 against 0.1242), at the price of about 30% lower speed.

## rtx_clock_sweep.png (rtx_clock_sweep.csv)

Net energy per token on the RTX 8000 is not lowest at the top clock. It is lowest around 1050 to 1200 MHz for all four models, for example 0.338 J/token at 1200 MHz for Qwen2.5 0.5B against 0.426 at 2100 MHz.

Guideline: pinning the GPU near 1050 to 1200 MHz cuts net energy by about 2% (Qwen2.5 3B, 1.083 against 1.111) to 21% (Qwen2.5 0.5B) compared with 2100 MHz, but speed drops by 14% to 18% at the same time (Qwen2.5 3B 115.6 against 134.5 tok/s at 1050 MHz). The 3B gain is small enough that I would not call it worth the speed loss.

## rtx_concurrency.png (rtx_concurrency.csv)

Sending more requests at once lowers energy per token on the RTX 8000 and raises throughput. For Qwen2.5 3B, 8 clients give 394 tok/s at 0.479 J/token, against 135 tok/s at 1.237 J/token for one client at a time. This is the older two-panel version; concurrency.png contains the same numbers and adds latency.

## concurrency.png (concurrency.csv)

On both machines more clients means cheaper tokens, but each request waits longer. On the RTX 8000, Qwen2.5 3B at 8 clients costs 0.479 J/token (1.237 at 1 client) and median per-request latency goes from 1.34 s to 4.11 s, with p90 going from 3.44 s to 10.2 s. On the Orin (25 W) the same model drops from 0.641 to 0.0894 J/token, throughput goes from 20.0 to 136.8 tok/s, and median latency goes from 10.2 s to 11.7 s.

Mean time to first token also grows with load: 154 ms to 341 ms on the Orin for Qwen2.5 3B, and 45.8 ms to 83.6 ms on the RTX 8000. TTFT is a mean over requests here, because the harness reports a mean for the pool runs; the one-client point is also a mean so the two are comparable.

Guideline: on the Orin, batching requests costs little latency for Llama 3.2 1B, Qwen2.5 1.5B and Qwen2.5 3B (median 1.14 to 1.29 times the one-user value at 8 users), but not for Qwen2.5 0.5B (3.97 s to 10.45 s, 2.63 times). Llama 3.2 1B goes from 46.7 to 287 tok/s and from 0.270 to 0.0397 J/token while its median latency moves from 6.60 s to 8.49 s (about 1.3 times). If the application can queue requests, run 8 clients rather than 1.

## latency.png (latency.csv)

Latency follows the power mode and the clock in the opposite direction to energy. On the Orin, Qwen2.5 3B has a median per-request latency of 15.0 s in 15 W, 10.2 s in 25 W and 9.43 s in MAXN SUPER, and median TTFT of 211 ms, 150 ms and 139 ms. The p90 is much further out than the median (35.6 s against 15.0 s in 15 W), so a slow request takes more than twice the typical time.

On the RTX 8000 latency levels off at about 1350 MHz (Qwen2.5 3B: 1.78 s at 900 MHz against 1.34 s at 2100 MHz) and rises sharply at the bottom of the range. Qwen2.5 3B has a median latency of 7.06 s at 300 MHz, 2.33 s at 600 MHz, 1.43 s at 1200 MHz and 1.34 s at 2100 MHz; TTFT goes 172, 70, 49.8 and 45.2 ms.

Guideline: 1200 MHz costs only about 7% more median latency than 2100 MHz for Qwen2.5 3B (1.43 s against 1.34 s) and gives lower energy per token for the smaller models, so it is a reasonable default. Below 600 MHz the latency penalty is large (over 5 times at 300 MHz) and not worth it. On the Orin, MAXN SUPER improves median latency by only 8% over 25 W for the 3B model (9.43 s against 10.2 s), so 25 W is the sensible speed setting.
