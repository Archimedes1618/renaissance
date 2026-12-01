r"""Sind die GPU-Rechnungen des DiT bitweise reproduzierbar? (01.12.2026)
Anlass: Aktions-Sheet mit Referenzbild (Sequenz 8704) zweimal auf derselben Karte -> ~40 dB Unterschied, Lauf-Sheet
ohne Referenz (Sequenz 4608) reproduzierbar. Verdacht: rocBLAS waehlt je nach Matrixgroesse GEMM-Kernel mit atomarer
Teilsummen-Addition (split-K, rocblas atomics_mode "allowed" ist Standard).
Prueft fp16-GEMMs mit den Linear-Formen von FLUX.2-klein-4B und den Flash-Kernel, je WDH Wiederholungen.
Start: scripts\profil_schritt.ps1 -Karte 1 -Skript ..\api\test_determinismus.py"""
import os
import sys

os.environ.setdefault("FT_FLASH_AVANTI128", "v6")
sys.path.insert(0, r"C:\flux-train\scripts")
import torch  # noqa: E402

WDH = 6
dev = torch.device("cuda:0")
g = torch.Generator(device="cpu").manual_seed(0)
FORMEN = {  # (K, N): Eingang -> Ausgang der Linear-Schichten
    "qkv 3072->9216": (3072, 9216), "proj 3072->3072": (3072, 3072), "mlp_in 3072->18432": (3072, 18432),
    "mlp_out 9216->3072": (9216, 3072), "single_lin1 3072->27648": (3072, 27648),
    "single_lin2 12288->3072": (12288, 3072),
}


def pruefe(fn):
    ref = fn()
    abw = 0
    for _ in range(WDH - 1):
        if not torch.equal(fn(), ref):
            abw += 1
    return abw


print(f"{'Form':<26}" + "".join(f"{m:>8}" for m in (512, 4096, 4608, 8192, 8704)) + "   (abweichende Wiederholungen)")
for name, (k, n) in FORMEN.items():
    w = (torch.randn(n, k, generator=g) * 0.02).half().to(dev)
    zeile = f"{name:<26}"
    for m in (512, 4096, 4608, 8192, 8704):
        x = torch.randn(m, k, generator=g).half().to(dev)
        zeile += f"{pruefe(lambda: torch.nn.functional.linear(x, w)):>8}"
    print(zeile, flush=True)

import flash_gfx906  # noqa: E402

zeile = f"{'flash v6 (24 Koepfe x128)':<26}"
for s in (512, 4096, 4608, 8192, 8704):
    q, k, v = (torch.randn(1, 24, s, 128, generator=g).half().to(dev) for _ in range(3))
    zeile += f"{pruefe(lambda: flash_gfx906.sdpa_fa(q, k, v)):>8}"
print(zeile, flush=True)
print("fertig")
