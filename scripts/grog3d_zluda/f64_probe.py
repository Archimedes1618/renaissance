"""Prueft unter ZLUDA die Rechnung von grog3d.utils.points.voxel_ids (float64 -> floor -> long) gegen die CPU.
Anlass (12.12.2026): im Textur-Pfad kamen Voxel-Ids von +-9,2e18 an, in drei Laeufen auf beiden Karten gleich.
Start: $env:FT_GROG_SKRIPT="f64_probe.py"; scripts\\grog3d_zluda\\lauf.ps1 -Karte N
"""
import torch

torch.cuda.set_per_process_memory_fraction(0.5, 0)
torch.manual_seed(0)
R = 64
for dtype in (torch.float64, torch.float32):
    p = (torch.rand(554_536, 3, dtype=torch.float64) * 2.4 - 1.2).to(dtype)
    lo = torch.tensor([-1.0, -1.0, -1.0], dtype=dtype)
    side = torch.tensor(2.0, dtype=dtype)
    ergebnisse = {}
    for geraet in ("cpu", "cuda"):
        q, l, s = p.to(geraet), lo.to(geraet), side.to(geraet)
        unit = (q - l) / s
        f = torch.floor(unit * R)
        cell = f.long()
        ids = (cell[:, 0] * R + cell[:, 1]) * R + cell[:, 2]
        ergebnisse[geraet] = (unit.cpu(), f.cpu(), cell.cpu(), ids.cpu())
    for i, name in enumerate(("unit", "floor", "long", "ids")):
        a, b = ergebnisse["cpu"][i], ergebnisse["cuda"][i]
        falsch = int((a != b).sum())
        beispiel = ""
        if falsch:
            k = torch.nonzero(a != b)[0].tolist()
            beispiel = f", z.B. bei {k}: CPU {a[tuple(k)].item()} GPU {b[tuple(k)].item()}"
        print(f"{str(dtype):<14} {name:<6} abweichend {falsch}{beispiel}", flush=True)
    # einzelne Umwandlungen
    for werte in ([0.0, 1.0, 63.0, -1.0, 12.5], [2.0 ** 31, 2.0 ** 33]):
        t = torch.tensor(werte, dtype=dtype)
        print(f"{str(dtype):<14} long({werte}) CPU {t.long().tolist()} GPU {t.cuda().long().cpu().tolist()}", flush=True)
