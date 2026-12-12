"""Grundoperationen hinter torch.unique(return_inverse) unter ZLUDA gegen die CPU (12.12.2026):
cumsum (bool/int32/int64/float), Verteilen per Index (index_put, scatter_, index_copy_), Sortier-Permutation.
Start: $env:FT_GROG_SKRIPT="scan_probe.py"; scripts\\grog3d_zluda\\lauf.ps1 -Karte N"""
import sys

import torch

torch.cuda.set_per_process_memory_fraction(0.5, 0)
torch.manual_seed(0)


def pruef(name, gpu, cpu):
    g = gpu.cpu()
    if g.shape != cpu.shape:
        return f"{name}: Form {tuple(g.shape)} statt {tuple(cpu.shape)}"
    if torch.equal(g, cpu):
        return f"{name}: ok"
    falsch = g != cpu
    i = int(torch.nonzero(falsch.reshape(-1))[0])
    return f"{name}: {int(falsch.sum())} falsch, erst bei {i}: {g.reshape(-1)[i].item()} statt {cpu.reshape(-1)[i].item()}"


for n in (1_000, 2_000, 5_000, 10_000, 100_000, 1_869_543):
    zeilen = []
    for dt in (torch.bool, torch.int32, torch.int64, torch.float32):
        x = (torch.rand(n) < 0.6).to(dt)
        soll = torch.cumsum(x, 0)
        zeilen.append(pruef(f"cumsum {str(dt)[6:]}", torch.cumsum(x.cuda(), 0), soll))
    perm = torch.randperm(n)
    werte = torch.arange(n, dtype=torch.long) * 3 + 1
    soll = torch.empty(n, dtype=torch.long)
    soll[perm] = werte
    pg, wg = perm.cuda(), werte.cuda()
    a = torch.empty(n, dtype=torch.long, device="cuda")
    a[pg] = wg
    zeilen.append(pruef("index_put", a, soll))
    b = torch.empty(n, dtype=torch.long, device="cuda").scatter_(0, pg, wg)
    zeilen.append(pruef("scatter_", b, soll))
    c = torch.empty(n, dtype=torch.long, device="cuda").index_copy_(0, pg, wg)
    zeilen.append(pruef("index_copy_", c, soll))
    zeilen.append(pruef("gather wg[pg]", wg[pg], werte[perm]))
    xs = torch.randint(0, n, (n,), dtype=torch.int32)
    s, o = torch.sort(xs.cuda())
    zeilen.append(pruef("sort Werte", s, torch.sort(xs).values))
    zeilen.append(pruef("sort Permutation passt", xs.cuda()[o], torch.sort(xs).values))
    print(f"n={n:>9}  " + " | ".join(zeilen), flush=True)
sys.exit(0)
