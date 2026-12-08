# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Pruefung und Feinabstimmung des neuen Kernels (01.12.2026; S64 aus flash_slotmajor_sweep.py = BC 64, slot-major,
V-Pipeline, ohne Dropout-Zweig, ohne K-Prefetch).
1) Genauigkeit gegen fp32 bei krummen Sequenzlaengen (Randbehandlung, k < Sk / r < Sq), Vergleich mit v6.
2) Abroll-Varianten der Q*K- und P*V-Schleifen.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_v7_pruefung.py    Ergebnis: output\\flash_v7_pruefung.txt"""
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_bc64 as b
import flash_prefetch as fp
import flash_slotmajor as sm
import flash_varianten as fv
from flash_bc64 import ersetze
from flash_gfx906 import _fa, pruefe_geraet

S64 = sm.bauen_ohne(b.V6_64, False, True)
QK_UNROLL = "        #pragma unroll 2\n        for (int c = 0; c < D2; c += 4) {"
PV_UNROLL = "        #pragma unroll 2\n        for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {"


def abrollen(src, qk, pv):
    src = ersetze(src, QK_UNROLL, QK_UNROLL.replace("unroll 2", f"unroll {qk}"))
    return ersetze(src, PV_UNROLL, PV_UNROLL.replace("unroll 2", f"unroll {pv}"))


def setze(src):
    _fa.KERNEL["fa_avanti"] = (src, 512, 128)
    _fa._funzioni.pop(("fa_avanti", 128), None)


def main():
    torch.cuda.set_device(0)
    pruefe_geraet(torch.device("cuda:0"))
    zeilen = [f"v7-Pruefung, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}"]

    def aus(s):
        print(s, flush=True)
        zeilen.append(s)

    aus(zeilen[0])
    g = torch.Generator(device="cpu").manual_seed(3)
    aus("1) Fehler gegen fp32 (max |d|), krumme Laengen; v6 | S64")
    for n in (1, 7, 64, 65, 127, 513, 1000, 1537, 2100, 4100):
        q, k, v = (torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3))
        ref = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * 128 ** -0.5, dim=-1) @ v.float()
        f = []
        for src in (fp.V6, S64):
            setze(src)
            o = _fa.avanti(q, k, v)[0]
            f.append((o.float() - ref).abs().max().item() if torch.isfinite(o).all() else float("nan"))
        aus(f"  S={n:5d}: v6 {f[0]:.2e} | S64 {f[1]:.2e}{'   <-- PRUEFEN' if not f[1] <= max(2 * f[0], 2e-4) else ''}")
    # Sq != Sk (Referenzbild-Faelle nutzen gleiche Laenge, trotzdem pruefen)
    q = torch.randn(1, 24, 700, 128, generator=g).cuda().half()
    k, v = (torch.randn(1, 24, 1300, 128, generator=g).cuda().half() for _ in range(2))
    ref = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * 128 ** -0.5, dim=-1) @ v.float()
    for name, src in (("v6", fp.V6), ("S64", S64)):
        setze(src)
        aus(f"  Sq=700, Sk=1300 {name}: {(_fa.avanti(q, k, v)[0].float() - ref).abs().max().item():.2e}")

    aus("2) Abroll-Varianten (Zeit S=4608 / 8704 / 16896)")
    daten = {n: tuple(torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3)) for n, _ in fp.FORMEN}
    basis = None
    for qk, pv in ((2, 2), (1, 2), (4, 2), (2, 1), (2, 4), (1, 1)):
        name = f"S64 QK{qk} PV{pv}"
        try:
            setze(abrollen(S64, qk, pv))
            z = {n: fv.zeit(*daten[n], wdh=9) for n, _ in fp.FORMEN}
        except Exception as e:  # noqa: BLE001
            aus(f"  {name}: FEHLER {type(e).__name__}: {str(e)[:300]}")
            continue
        at = fv.attribute(name)
        basis = basis or z
        aus(f"  {name:<14} VGPR {at.get('VGPR')} Scratch {at.get('Scratch')} | "
            + " | ".join(f"{z[n] * 1000:6.1f} ms {basis[n] / z[n]:4.2f}x" for n, _ in fp.FORMEN))
    with open(r"C:\flux-train\output\flash_v7_pruefung.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
