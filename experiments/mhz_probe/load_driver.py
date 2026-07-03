"""Drive a steady GPU + CPU load for N seconds so powermetrics has something to sample."""
import sys, time, torch

duration = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
device = "mps" if torch.backends.mps.is_available() else "cpu"

a = torch.randn(2048, 2048, device=device)
b = torch.randn(2048, 2048, device=device)

end = time.time() + duration
n = 0
while time.time() < end:
    c = a @ b
    if device == "mps":
        torch.mps.synchronize()
    n += 1

print(f"matmuls={n} device={device}")
