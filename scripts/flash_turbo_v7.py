# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Turbo-Kernel ("voll": int8-Q*K^T) mit der v7-Technik (01.12.2026). Q/K liegen als int8 in der LDS (halber Platz),
daher passt BC=64 mit Padding (53,7 KB); Q*K^T mit sdot4 ist doppelt so schnell wie dot2 und noch staerker
LDS-gebunden. Varianten:
  T6      bisher (BC 32, wie v6)
  T32P3   BC 32 + V-Pipeline in P*V (muss bitgleich zu T6 sein)
  T64     BC 64
  T64P3   BC 64 + V-Pipeline
Prueft: VGPR/Scratch/LDS, Fehler gegen fp32 und Kosinus (wie flash_turbo._selbsttest), Zeit inkl. Vorlauf.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_turbo_v7.py    Ergebnis: output\\flash_turbo_v7.txt"""
import ctypes
import statistics
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_gfx906
import flash_prefetch as fp
import flash_turbo as ft

T6 = ft.QUELLE


def ersetze(src, alt, neu):
    assert src.count(alt) == 1, f"{src.count(alt)}x: {alt[:80]}"
    return src.replace(alt, neu)


def bc64(src):
    return ersetze(src, "#define BC 32\n", "#define BC 64\n")


def p3(src):
    return ersetze(src, fp.PV_V6, fp.PV_PIPE)


VARIANTEN = {"T6": T6, "T32P3": p3(T6), "T64": bc64(T6), "T64P3": p3(bc64(T6))}


def setze(src):
    ft.QUELLE = src
    ft._mod.clear()


def attribute():
    f = ft._funzione("fa_turbo")
    hip = ft._hip
    hip.hipFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    w = {}
    for a, nr in (("VGPR", 4), ("Scratch", 3), ("LDS", 1)):
        v = ctypes.c_int(-1)
        w[a] = v.value if hip.hipFuncGetAttribute(ctypes.byref(v), nr, f) == 0 else "?"
    return w


def zeit(fn, wdh=9):
    fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(wdh):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return statistics.median(t)


def main():
    torch.cuda.set_device(0)
    flash_gfx906.pruefe_geraet(torch.device("cuda:0"))
    zeilen = [f"Turbo-Kernel mit v7-Technik, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}"]
    print(zeilen[0], flush=True)
    g = torch.Generator(device="cpu").manual_seed(3)
    q, k, v = (torch.randn(1, 24, 2048, 128, generator=g).cuda().half() for _ in range(3))
    ref = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * 128 ** -0.5, dim=-1) @ v.float()
    daten = {n: tuple(torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3)) for n, _ in fp.FORMEN}
    basis, aus_t6 = {}, {}
    for name, src in VARIANTEN.items():
        setze(src)
        try:
            o = ft.turbo(q, k, v).float()
            ausg = {n: ft.turbo(*daten[n]).clone() for n, _ in fp.FORMEN}
            zeiten = {n: zeit(lambda n=n: ft.turbo(*daten[n])) for n, _ in fp.FORMEN}
        except Exception as e:  # noqa: BLE001
            z = f"{name:<6} FEHLER {type(e).__name__}: {str(e)[:500]}"
            zeilen.append(z)
            print(z, flush=True)
            continue
        at = attribute()
        if name == "T6":
            basis, aus_t6 = zeiten, ausg
        gleich = all(torch.equal(ausg[n], aus_t6[n]) for n, _ in fp.FORMEN)
        cos = torch.nn.functional.cosine_similarity(o.flatten(1), ref.flatten(1)).min().item()
        z = (f"{name:<6} VGPR {at['VGPR']} Scratch {at['Scratch']} LDS {at['LDS']} Fehler fp32 "
             f"{(o - ref).abs().max().item():.2e} Kosinus {cos:.6f} bitgleich T6 {gleich}")
        for n, t in fp.FORMEN:
            z += f" | {t} {zeiten[n] * 1000:6.1f} ms {basis[n] / zeiten[n]:4.2f}x"
        zeilen.append(z)
        print(z, flush=True)
    with open(r"C:\flux-train\output\flash_turbo_v7.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()


def abrollen(src, qk, pv):
    """Abrollfaktoren der Q*K- (DQ) und P*V-Schleife."""
    src = ersetze(src, "        #pragma unroll 2\n        for (int c = 0; c < DQ; c += 4) {",
                  f"        #pragma unroll {qk}\n        for (int c = 0; c < DQ; c += 4) {{")
    return ersetze(src, "        #pragma unroll 2\n        for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {",
                   f"        #pragma unroll {pv}\n        for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {{")
