"""torch.unique(return_inverse/return_counts) unter ZLUDA gegen CPU und gegen shim\\einzig.unique_sortiert
(12.12.2026). Klein anfangen; Abbruch, sobald ein Aufruf 0,5 s braucht (Windows-TDR bei 2 s).
Start: $env:FT_GROG_SKRIPT="unique_zeit.py"; scripts\\grog3d_zluda\\lauf.ps1 -Karte N"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shim"))
import einzig  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.5, 0)
torch.manual_seed(0)


def zeit(fn):
    torch.cuda.synchronize()
    t = time.time()
    r = fn()
    r = tuple(x.cpu() for x in r)
    return time.time() - t, r


def vergleich(name, a, b):
    teile = []
    for k, (x, y) in enumerate(zip(a, b)):
        if x.shape != y.shape:
            teile.append(f"{k}: Form {tuple(x.shape)}/{tuple(y.shape)}")
        elif not torch.equal(x, y):
            i = int(torch.nonzero(x != y)[0, 0])
            teile.append(f"{k}: {int((x != y).sum())} falsch, erst bei {i}: {x[i].item()} statt {y[i].item()} "
                         f"({x.dtype}/{y.dtype})")
    return f"{name} {'gleich CPU' if not teile else 'ANDERS: ' + '; '.join(teile)}"


for art in ("zufaellig", "achtfach sortiert"):
    for n in (1_000, 10_000, 100_000, 1_000_000, 1_869_543):
        if art == "zufaellig":
            x = torch.randint(0, 256 ** 3, (n,), dtype=torch.int32)
        else:   # wie SparseSpatial2Channel: je Elternvoxel bis 8 Kinder, Koordinaten sortiert
            x = torch.sort(torch.randint(0, max(1, n // 4), (n,), dtype=torch.int32)).values * 37
        cpu = torch.unique(x, return_inverse=True, return_counts=True)
        xg = x.cuda()
        t1, g1 = zeit(lambda: torch.unique(xg, return_inverse=True, return_counts=True))
        t2, g2 = zeit(lambda: einzig.unique_sortiert(xg, True, True))
        print(f"{art:<18} n={n:>9}  torch.unique {t1 * 1000:7.1f} ms {vergleich('', g1, cpu)} | "
              f"Ersatz {t2 * 1000:7.1f} ms {vergleich('', g2, cpu)}", flush=True)
        if max(t1, t2) > 0.5:
            print("ueber 0,5 s, Abbruch", flush=True)
            sys.exit(0)
