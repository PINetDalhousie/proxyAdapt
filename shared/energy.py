"""Shared energy helpers - cross-backend monitor, total joules, pretty breakdown."""

from __future__ import annotations

try:
    from zeus.monitor import ZeusMonitor as Monitor
    BACKEND = "nvml"
except ImportError:
    from zeus_apple_silicon import AppleEnergyMonitor as Monitor
    BACKEND = "apple_iorep"


def total_joules(m) -> float:
    """Total energy in J across whatever channels this backend reports."""
    if BACKEND == "nvml":
        return float(m.total_energy)
    cpu_mj = m.cpu_total_mj or 0
    dram_mj = m.dram_mj or 0
    gpu_mj = m.gpu_mj or 0
    return (cpu_mj + dram_mj + gpu_mj) / 1000.0


def format_apple_breakdown(m) -> str:
    """Per-channel mJ readout for AppleEnergyMonitor, aligned columns."""
    e_cluster = m.efficiency_cluster_mj or []
    e_cores = m.efficiency_cores_mj or []
    p_cluster = m.performance_cluster_mj or []
    p_cores = m.performance_cores_mj or []

    out = []
    out.append("+-- energy breakdown (mJ) ----------------------------------")
    out.append(f"| DRAM                  {(m.dram_mj or 0):>8}")
    out.append(f"| GPU                   {(m.gpu_mj or 0):>8}")
    out.append(f"| GPU SRAM              {(m.gpu_sram_mj or 0):>8}")
    out.append(f"| ANE                   {(m.ane_mj or 0):>8}")
    out.append(f"| CPU total             {(m.cpu_total_mj or 0):>8}")
    out.append(f"|   E-cluster           {' '.join(f'{v:>6}' for v in e_cluster)}")
    out.append(f"|   E-cores             {' '.join(f'{v:>6}' for v in e_cores)}")
    out.append(f"|   E-core manager      {(m.efficiency_core_manager_mj or 0):>6}")
    out.append(f"|   P-cluster           {' '.join(f'{v:>6}' for v in p_cluster)}")
    for i in range(0, len(p_cores), 6):
        chunk = p_cores[i:i + 6]
        label = f"P-cores [{i:>2}-{i + len(chunk) - 1:>2}]"
        out.append(f"|   {label:<19}{' '.join(f'{v:>6}' for v in chunk)}")
    out.append(f"|   P-core manager      {(m.performance_core_manager_mj or 0):>6}")
    total = sum(
        (getattr(m, k) or 0)
        for k in ("dram_mj", "gpu_mj", "gpu_sram_mj", "ane_mj", "cpu_total_mj")
    )
    out.append("+-----------------------------------------------------------")
    out.append(f"| TOTAL                 {total:>8} mJ   =  {total / 1000:.3f} J")
    out.append("+-----------------------------------------------------------")
    return "\n".join(out)
