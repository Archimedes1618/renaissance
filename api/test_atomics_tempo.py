r"""Kostet rocblas atomics_mode "not_allowed" Tempo? (01.12.2026)
DiT-Linear-Formen (fp16, M = 4608/8704) und Shift-Faltung (fp16/fp32, 1024 px) je mit Atomics erlaubt / verboten.
Start: scripts\profil_schritt.ps1 -Karte 1 -Skript ..\api\test_atomics_tempo.py"""
import ctypes
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import vae_schnell  # noqa: E402

dev = torch.device("cuda:0")
roc = ctypes.CDLL(os.path.join(os.environ["HIP_PATH"], "bin", "rocblas.dll"))
h = ctypes.c_void_p(torch.cuda.current_blas_handle())


def zeit(fn, n=10):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


faelle = []
for m in (4608, 8704):
    for k, n in ((3072, 9216), (3072, 18432), (9216, 3072), (3072, 27648), (12288, 3072)):
        x = torch.randn(m, k, device=dev, dtype=torch.float16)
        w = torch.randn(n, k, device=dev, dtype=torch.float16) * 0.02
        faelle.append((f"linear M{m} {k}->{n}", lambda x=x, w=w: F.linear(x, w)))
for dtype in (torch.float16, torch.float32):
    for c in (128, 256):
        x = torch.randn(1, c, 1024, 1024, device=dev, dtype=dtype)
        w = torch.randn(128, c, 3, 3, device=dev, dtype=dtype) * 0.02
        b = torch.zeros(128, device=dev, dtype=dtype)
        faelle.append((f"shift {str(dtype)[6:]} {c}->128 @1024", lambda x=x, w=w, b=b: vae_schnell.conv_shift(x, w, b)))

ergebnis = {}
for modus in (1, 0):
    roc.rocblas_set_atomics_mode(h, ctypes.c_int(modus))
    for name, fn in faelle:
        ergebnis.setdefault(name, []).append(zeit(fn))
print(f"{'Fall':<32} {'erlaubt':>9} {'verboten':>9}")
for name, (a, v) in ergebnis.items():
    print(f"{name:<32} {a:8.2f}ms {v:8.2f}ms  {v / a:5.2f}x", flush=True)
print("fertig")
