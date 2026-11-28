"""Phase A: Flash-Attention (La Ruota) unter ZLUDA pruefen: Geraetezuordnung, Korrektheit, Tempo bei FLUX-Groesse."""
import time

import torch
import torch.nn.functional as F

from flash_gfx906 import pruefe_geraet, sdpa_fa

dev = torch.device("cuda:0")
print("Bus (HIP = torch):", pruefe_geraet(dev))
torch.manual_seed(0)


def daten(B, H, S, D, grad=False):
    t = [torch.randn(B, H, S, D, device=dev) for _ in range(3)]
    t[0] = t[0] * 2.0  # etwas groessere Logits
    return [x.requires_grad_(grad) for x in t]


def fehler(a, b):
    return (a.double() - b.double()).abs().max().item()


print("\n== Korrektheit vorwaerts (Referenz: math fp32)")
for S in (77, 512, 1000, 4608):
    q, k, v = daten(1, 24, S, 128)
    ref = F.scaled_dot_product_attention(q, k, v)
    m16 = F.scaled_dot_product_attention(q.half(), k.half(), v.half()).float()
    fa = sdpa_fa(q, k, v)
    print(f"  S={S:5d}: max|fa-ref| {fehler(fa, ref):.2e} | max|math16-ref| {fehler(m16, ref):.2e} | endlich {torch.isfinite(fa).all().item()}")

print("\n== Korrektheit rueckwaerts (Referenz: fp32-Autograd)")
for S in (256, 1024):
    q, k, v = daten(1, 8, S, 128, grad=True)
    go = torch.randn(1, 8, S, 128, device=dev)
    F.scaled_dot_product_attention(q, k, v).backward(go)
    ref = [x.grad.clone() for x in (q, k, v)]
    for x in (q, k, v):
        x.grad = None
    sdpa_fa(q, k, v).backward(go)
    fa = [x.grad for x in (q, k, v)]
    groesse = max(r.abs().max().item() for r in ref)
    print(f"  S={S:5d}: max Fehler dq/dk/dv " + " / ".join(f"{fehler(a, b):.1e}" for a, b in zip(fa, ref)) + f" (Gradienten bis {groesse:.1f})")


def zeit(fn, n=5):
    fn()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(dev)
    return (time.perf_counter() - t0) / n * 1000


print("\n== Tempo bei FLUX-Groesse [1, 24, 4608, 128] (ms pro Aufruf)")
q, k, v = daten(1, 24, 4608, 128)
print(f"  vorwaerts  math fp32: {zeit(lambda: F.scaled_dot_product_attention(q, k, v)):7.1f}")
qh, kh, vh = q.half(), k.half(), v.half()
print(f"  vorwaerts  math fp16: {zeit(lambda: F.scaled_dot_product_attention(qh, kh, vh)):7.1f}")
print(f"  vorwaerts  FA (fp32 rein/raus, inkl. Umwandlung): {zeit(lambda: sdpa_fa(q, k, v)):7.1f}")

qg, kg, vg = daten(1, 24, 4608, 128, grad=True)
go = torch.randn_like(qg)


def vr_math():
    F.scaled_dot_product_attention(qg, kg, vg).backward(go)


def vr_fa():
    sdpa_fa(qg, kg, vg).backward(go)


print(f"  vor+rueck  math fp32: {zeit(vr_math, 3):7.1f}")
print(f"  vor+rueck  FA:        {zeit(vr_fa, 3):7.1f}")
torch.cuda.reset_peak_memory_stats(dev)
vr_math()
torch.cuda.synchronize(dev)
m1 = torch.cuda.max_memory_allocated(dev) / 2**20
torch.cuda.reset_peak_memory_stats(dev)
vr_fa()
torch.cuda.synchronize(dev)
m2 = torch.cuda.max_memory_allocated(dev) / 2**20
print(f"  Spitzenspeicher vor+rueck: math {m1:.0f} MB | FA {m2:.0f} MB")
