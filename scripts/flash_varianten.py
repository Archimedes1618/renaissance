# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Vergleicht Varianten des gfx906-Flash-Vorwaertskernels bei head_dim 128 (FLUX.2 klein: 24 Koepfe x 128).

  V0  bisher: SORGENTE_AVANTI, 256 Threads, 64 Query x 64 Keys je Block (eine Wavefront je SIMD)
  V1  SORGENTE_AVANTI_256 (fuer D=256 geschrieben, allgemein in NT/HEAD_DIM), 512 Threads, 64 x 32
  V2  wie V1 mit 256 Threads

Prueft je Variante: Register/Scratch (hipFuncGetAttribute), Fehler gegen fp32-Referenz, Abweichung zu V0, Zeit.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_varianten.py   (eine freie Karte)
"""
import ctypes
import statistics
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_gfx906  # noqa: F401  (hipRTC 5.7 + exp2-Ersatz)
from flash_gfx906 import _fa, pruefe_geraet

ZEILEN = []


def aus(s=""):
    print(s, flush=True)
    ZEILEN.append(s)


def k256(nt, br, bc):
    """SORGENTE_AVANTI_256 mit nt Threads, br Queries und bc Keys je Block (Name, Quelle, Threads, Zeilen)."""
    src = _fa.SORGENTE_AVANTI_256.replace("#define BR 64", f"#define BR {br}").replace("#define BC 32", f"#define BC {bc}")
    return (f"#define NT {nt}\n" + src, nt, br)


VARIANTEN = {
    "V0 bisher (256 Thr, 64x64)": (_fa.SORGENTE_AVANTI, 256, 64),
    "V1 K256-Aufbau 512 Thr, 64x32": k256(512, 64, 32),
    "V2 K256-Aufbau 256 Thr, 64x32": k256(256, 64, 32),
    "V5 K256-Aufbau 512 Thr, 128x32": k256(512, 128, 32),
    "V8 K256-Aufbau 512 Thr, 128x16": k256(512, 128, 16),
    "V9 K256-Aufbau 512 Thr, 128x64": k256(512, 128, 64),
}
# Erste Runde (29.11.2026, S=4608/8704): V3 256 Thr 64x64 0,97x (188 VGPR), V4 256 Thr 64x16 1,14x,
# V6 128 Thr 32x32 0,66x (185 VGPR), V7 256 Thr 128x32 1,00x (230 VGPR) - alle ueber 128 VGPR langsam.


def setze(name):
    _fa.KERNEL["fa_avanti"] = VARIANTEN[name]
    _fa._funzioni.pop(("fa_avanti", 128), None)


def attribute(name):
    f = _fa._funzione("fa_avanti", 128)
    hip = _fa._hip
    hip.hipFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    werte = {}
    for attr, nr in (("VGPR", 4), ("Scratch", 3), ("LDS", 1)):
        v = ctypes.c_int(-1)
        try:
            rc = hip.hipFuncGetAttribute(ctypes.byref(v), nr, f)
            werte[attr] = v.value if rc == 0 else f"rc={rc}"
        except Exception as e:  # noqa: BLE001
            werte[attr] = f"{type(e).__name__}: {e}"[:80]
    return werte


def zeit(q, k, v, wdh=15):
    _fa.avanti(q, k, v)
    torch.cuda.synchronize()
    t = []
    for _ in range(wdh):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _fa.avanti(q, k, v)
        torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return statistics.median(t)


def main():
    torch.cuda.set_device(0)
    pruefe_geraet(torch.device("cuda:0"))
    aus(f"Flash-Varianten D=128, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}")
    g = torch.Generator(device="cpu").manual_seed(1)
    # Genauigkeit: S=2048 (Referenz in fp32 passt in den Speicher), Werte wie nach QK-Norm (~N(0,1))
    qs, ks, vs = (torch.randn(1, 24, 2048, 128, generator=g).cuda().half() for _ in range(3))
    ref = torch.softmax((qs.float() @ ks.float().transpose(-1, -2)) * 128 ** -0.5, dim=-1) @ vs.float()
    formen = [(4608, "Lauf 1024 px"), (8704, "Aktion mit Referenz")]
    gross = {n: tuple(torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3)) for n, _ in formen}
    basis = {}
    for name in VARIANTEN:
        setze(name)
        try:
            o = _fa.avanti(qs, ks, vs)[0]
        except Exception as e:  # noqa: BLE001
            aus(f"\n{name}: FEHLER {type(e).__name__}: {str(e)[:300]}")
            continue
        fehler = (o.float() - ref).abs().max().item()
        if name.startswith("V0"):
            basis["o"] = o
        diff = (o.float() - basis["o"].float()).abs().max().item() if "o" in basis else float("nan")
        aus(f"\n{name}: {attribute(name)}")
        aus(f"  Fehler gegen fp32 max {fehler:.2e}, Abweichung zu V0 max {diff:.2e}")
        for n, titel in formen:
            dt = zeit(*gross[n])
            tf = 4 * n * n * 128 * 24 / dt / 1e12
            if name.startswith("V0"):
                basis[n] = dt
            faktor = basis[n] / dt if n in basis else float("nan")
            aus(f"  {titel:20s} S={n}: {dt * 1000:7.1f} ms  {tf:5.1f} TFLOPS  ({faktor:.2f}x gegen V0)")
    with open(r"C:\flux-train\output\flash_varianten.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(ZEILEN) + "\n")


if __name__ == "__main__":
    main()
