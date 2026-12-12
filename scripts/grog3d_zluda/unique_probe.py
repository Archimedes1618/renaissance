"""Prueft torch.unique_consecutive / unique / bincount / argsort unter ZLUDA gegen die CPU (12.12.2026).
Anlass: Im Textur-Pfad lieferte unique_consecutive(return_counts=True) auf 554 536 Elementen 424 687 Laeufe mit
max. Laenge 424 687 – unmoeglich. Start: $env:FT_GROG_SKRIPT="unique_probe.py"; scripts\\grog3d_zluda\\lauf.ps1 -Karte N
"""
import torch

torch.manual_seed(0)
for n, zellen in ((10_000, 4096), (100_000, 32768), (554_536, 32768), (554_536, 512), (2_000_000, 32768)):
    v = torch.randint(0, zellen, (n,), dtype=torch.int64)
    vs = torch.sort(v).values
    for name, fn in (("unique_consecutive", lambda x: torch.unique_consecutive(x, return_counts=True)),
                     ("unique", lambda x: torch.unique(x, return_counts=True)),
                     ("bincount", lambda x: (torch.bincount(x, minlength=zellen),)),
                     ("argsort stabil", lambda x: (torch.argsort(x, stable=True),))):
        eingabe = vs if name == "unique_consecutive" else v
        cpu = fn(eingabe)
        gpu = fn(eingabe.cuda())
        gleich = all(torch.equal(a, b.cpu()) for a, b in zip(cpu, gpu))
        extra = ""
        if name.startswith("unique"):
            extra = f" | Laeufe CPU {cpu[0].numel()} GPU {gpu[0].numel()}, max CPU {int(cpu[1].max())} GPU {int(gpu[1].max())}"
        print(f"n={n:>9} zellen={zellen:>6} {name:<20} gleich={gleich}{extra}", flush=True)
