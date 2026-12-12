"""torch.sort/argsort/unique/topk unter ZLUDA gegen die CPU, ohne und mit shim\\einzig (12.12.2026).
Befund ohne Reparatur: sort-Indizes ab ~4100 Elementen fuer alle Schluessel <= 32 Bit falsch, int64/float64 ok.
Start: $env:FT_GROG_SKRIPT="sort_probe.py"; scripts\\grog3d_zluda\\lauf.ps1 -Karte N"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shim"))
import einzig  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.5, 0)


def daten(dt, n):
    if dt.is_floating_point:
        return torch.rand(n).to(dt)
    if dt == torch.bool:
        return torch.rand(n) < 0.5
    hoch = {torch.uint8: 255, torch.int16: 30000}.get(dt, n)
    return torch.randint(0, hoch, (n,)).to(dt)


def pruefen(titel):
    torch.manual_seed(0)
    print(titel, flush=True)
    for dt in (torch.int32, torch.int64, torch.int16, torch.uint8, torch.bool, torch.float32, torch.float16,
               torch.float64):
        fehler = set()
        for n in (4_000, 5_000, 100_000, 1_869_543):
            x = daten(dt, n)
            xg = x.cuda()
            for name, fn in (("sort", lambda t: torch.sort(t)[1]),
                             ("Tensor.sort stabil", lambda t: t.sort(stable=True).indices),
                             ("sort absteigend", lambda t: torch.sort(t, descending=True)[1]),
                             ("argsort", lambda t: torch.argsort(t)),
                             ("Tensor.argsort", lambda t: t.argsort())):
                o = fn(xg)
                soll = torch.sort(x.cpu(), stable=True, descending=(name == "sort absteigend")).values
                if not torch.equal(xg[o].cpu(), soll):
                    fehler.add(name)
            if torch.sort(xg).values.cpu().tolist() != torch.sort(x).values.tolist():
                fehler.add("sort Werte")
            if dt != torch.bool:
                u, inv, c = torch.unique(xg, return_inverse=True, return_counts=True)
                uc, invc, cc = torch.unique(x, return_inverse=True, return_counts=True)
                if not (torch.equal(u.cpu(), uc) and torch.equal(inv.cpu(), invc) and torch.equal(c.cpu(), cc)):
                    fehler.add("unique")
                k = min(1000, n)
                tv, ti = torch.topk(xg, k)
                if not torch.equal(xg[ti].cpu(), tv.cpu()) or not torch.equal(tv.cpu(), torch.topk(x, k).values):
                    fehler.add("topk")
        # zeilenweise (dim=0) und 2D entlang der letzten Achse
        z = torch.randint(0, 50, (200_000, 3), dtype=torch.int32) if not dt.is_floating_point else None
        if z is not None and dt == torch.int32:
            ug, ig = torch.unique(z.cuda(), dim=0, return_inverse=True)
            uc, ic = torch.unique(z, dim=0, return_inverse=True)
            if not (torch.equal(ug.cpu(), uc) and torch.equal(ig.cpu(), ic)):
                fehler.add("unique dim=0")
            m = torch.rand(64, 8192)
            if not torch.equal(m.cuda().gather(1, torch.sort(m.cuda(), dim=1)[1]).cpu(), torch.sort(m, dim=1).values):
                fehler.add("sort 2D float32 dim=1")
        print(f"  {str(dt):<14} {'ok' if not fehler else 'FALSCH: ' + ', '.join(sorted(fehler))}", flush=True)


pruefen("ohne Reparatur:")
einzig.einbauen()
pruefen("mit shim\\einzig:")
