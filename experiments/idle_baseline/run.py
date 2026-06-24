"""Idle baseline: measure SoC energy with no workload, N windows of 1s each."""

from __future__ import annotations

import statistics
import time

from zeus_apple_silicon import AppleEnergyMonitor


def main():
    m = AppleEnergyMonitor()
    print("Idle baseline: 5 windows of 1s each, no workload")
    totals, cpus, drams, gpus = [], [], [], []
    for i in range(5):
        m.begin_window(f"idle_{i}")
        time.sleep(1.0)
        r = m.end_window(f"idle_{i}")
        cpu = r.cpu_total_mj or 0
        dram = r.dram_mj or 0
        gpu = r.gpu_mj or 0
        total = cpu + dram + gpu
        totals.append(total)
        cpus.append(cpu)
        drams.append(dram)
        gpus.append(gpu)
        print(f"  win {i + 1}: cpu={cpu} dram={dram} gpu={gpu} total={total} mJ")
    print()
    mt = statistics.mean(totals)
    mc = statistics.mean(cpus)
    md = statistics.mean(drams)
    mg = statistics.mean(gpus)
    sd = statistics.stdev(totals)
    print(f"mean total: {mt:.0f} mJ/s  =  {mt / 1000:.3f} W")
    print(f"  cpu     : {mc:.0f} mJ/s ({100 * mc / mt:.0f}%)")
    print(f"  dram    : {md:.0f} mJ/s ({100 * md / mt:.0f}%)")
    print(f"  gpu     : {mg:.0f} mJ/s ({100 * mg / mt:.0f}%)")
    print(f"stddev   : {sd:.0f} mJ ({100 * sd / mt:.1f}% rel)")


if __name__ == "__main__":
    main()
