"""Dauerlast (Matmul) auf cuda:0; meldet alle 10 s die erreichten TFLOPS.
Aufruf: zl python dauerlast.py <sekunden> [fp32|fp16]"""
import sys
import time

import torch

dev = torch.device("cuda:0")
typ = torch.float16 if len(sys.argv) > 2 and sys.argv[2] == "fp16" else torch.float32
print("Datentyp:", typ, flush=True)
a = torch.randn(8192, 8192, device=dev, dtype=typ)
b = torch.randn(8192, 8192, device=dev, dtype=typ)
ende = time.time() + float(sys.argv[1])
while time.time() < ende:
    torch.cuda.synchronize(dev)
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < 10:
        a @ b
        n += 1
        if n % 4 == 0:
            torch.cuda.synchronize(dev)
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    print(time.strftime("%H:%M:%S"), f"{2 * 8192**3 * n / dt / 1e12:.2f} TFLOPS", flush=True)
