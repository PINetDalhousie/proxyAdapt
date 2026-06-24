"""Probe live CPU/GPU clock state on Apple Silicon.

Tries several non-sudo sources, prints whatever it can find. macOS does not
expose live MHz the way Linux does - we extract what we can from sysctl,
mx.device_info (MLX), and the powermode setting.
"""

from __future__ import annotations

import subprocess


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except subprocess.CalledProcessError as e:
        return f"<err: {e.output.strip()}>"


def main():
    print("=== power mode ===")
    print(sh("pmset -g | grep powermode"))
    print()

    print("=== sysctl CPU frequency entries (mostly static specs) ===")
    print(sh("sysctl -a | grep -iE 'cpufreq|hw.cpu|hw.perflevel|machdep.cpu.brand_string' | head -20"))
    print()

    print("=== MLX device info (GPU) ===")
    try:
        import mlx.core as mx
        info = mx.device_info()
        for k, v in sorted(info.items()):
            print(f"  {k}: {v}")
    except Exception as e:
        print(f"  mlx unavailable: {e}")
    print()

    print("=== thermal state ===")
    print(sh("pmset -g therm"))


if __name__ == "__main__":
    main()
