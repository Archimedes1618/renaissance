# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Gegenprobe (01.12.2026): flash_gfx906.waehle mehrfach v6 <-> v7 (fp16- und Turbo-Kernel). Prueft Fehler gegen
fp32, dass v6 nach dem Hin und Her bitgleich bleibt, und dass nach dem ersten Mal nicht neu kompiliert wird."""
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch  # noqa: E402

import flash_gfx906  # noqa: E402
import flash_turbo  # noqa: E402

torch.cuda.set_device(0)
flash_gfx906.pruefe_geraet(torch.device("cuda:0"))
g = torch.Generator(device="cpu").manual_seed(5)
q, k, v = (torch.randn(1, 24, 1537, 128, generator=g).cuda().half() for _ in range(3))
ref = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * 128 ** -0.5, dim=-1) @ v.float()
erste = {}
for runde, var in enumerate(("v6", "v7", "v6", "v7", "v6", "v7")):
    t0 = time.perf_counter()
    flash_gfx906.waehle(var)
    o16 = flash_gfx906.sdpa_fa(q, k, v)
    o8 = flash_turbo.turbo(q, k, v)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    bauart = "v7" if flash_turbo.QUELLE is flash_turbo.QUELLE_V7 else "v6"
    gleich = ""
    if var in erste:
        gleich = f", bitgleich zum ersten {var}-Lauf: {torch.equal(o16, erste[var][0]) and torch.equal(o8, erste[var][1])}"
    else:
        erste[var] = (o16.clone(), o8.clone())
    print(f"Runde {runde}: {var} (Turbo-Bauart {bauart}) {dt * 1000:7.1f} ms inkl. Umschalten, "
          f"fp16 Fehler {(o16.float() - ref).abs().max().item():.2e}, Turbo {(o8.float() - ref).abs().max().item():.2e}{gleich}",
          flush=True)
print("fertig")
