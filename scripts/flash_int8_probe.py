# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Obergrenzen-Test (29.11.2026): Wie schnell waere der Flash-Kernel v5, wenn Q·K^T in int8 mit v_dot4_i32_i8 liefe
(wie SageAttention: Q und K vorab blockweise in int8, Skalen in die Softmax-Skala gefaltet)?
Variante "v5-int8QK" liest dieselben fp16-Kacheln, rechnet Q·K^T aber mit sdot4 ueber die halbe Breite (so viele
dword wie int8-Daten haetten) und mit int32-Akkumulatoren. DIE ERGEBNISSE SIND UNSINN - es geht nur um die Zeit.
Ebenso "v5-ohneQK": Q·K^T ganz weggelassen (Untergrenze der restlichen Arbeit).
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_int8_probe.py"""
import sys

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_varianten as fv
from flash_gfx906 import _fa, pruefe_geraet

ALT_INIT = """        #pragma unroll
        for (int i = 0; i < RI; ++i)
            #pragma unroll
            for (int j = 0; j < NJ; ++j) s[i][j] = 0.0f;
        #pragma unroll 2
        for (int c = 0; c < D2; c += 4) {"""
ALT_DOT = "s[i][j] = DOT2(come_h2(el(qa[i], e)), come_h2(el(kb[j], e)), s[i][j]);"
ALT_NACH = "        f16* Ph = (f16*)Ps;"


def int8_variante(ohne_qk=False):
    name, src, nt, br = None, *fv.k256(512, 128, 32)
    assert src.count(ALT_INIT) == 1 and src.count(ALT_DOT) == 1 and src.count(ALT_NACH) == 1
    neu_init = """        int si[RI][NJ];
        #pragma unroll
        for (int i = 0; i < RI; ++i)
            #pragma unroll
            for (int j = 0; j < NJ; ++j) si[i][j] = 0;
        #pragma unroll 2
        for (int c = 0; c < %s; c += 4) {""" % ("0" if ohne_qk else "D2 / 2")
    neu_dot = "si[i][j] = __builtin_amdgcn_sdot4((int)el(qa[i], e), (int)el(kb[j], e), si[i][j], false);"
    neu_nach = """        #pragma unroll
        for (int i = 0; i < RI; ++i)
            #pragma unroll
            for (int j = 0; j < NJ; ++j) s[i][j] = (float)si[i][j] * 1.0e-4f;
        f16* Ph = (f16*)Ps;"""
    src = src.replace(ALT_INIT, neu_init).replace(ALT_DOT, neu_dot).replace(ALT_NACH, neu_nach)
    return (src, nt, br)


from flash_gfx906 import _v6

fv.VARIANTEN = {
    "V0 bisher": (_fa.SORGENTE_AVANTI, 256, 64),
    "V5 (fp16)": fv.k256(512, 128, 32),
    "V5-int8QK (nur Zeit!)": int8_variante(),
    "V5-ohneQK (nur Zeit!)": int8_variante(ohne_qk=True),
    "V6 (fp16, Server ab 29.11.)": (_v6(fv.k256(512, 128, 32)[0]), 512, 128),
    "V6-int8QK (nur Zeit!)": (_v6(int8_variante()[0]), 512, 128),
}


def main():
    torch.cuda.set_device(0)
    pruefe_geraet(torch.device("cuda:0"))
    g = torch.Generator(device="cpu").manual_seed(1)
    basis = {}
    for name in fv.VARIANTEN:
        fv.setze(name)
        fv.aus(f"\n{name}: {fv.attribute(name)}")
        for n in (4608, 8704):
            q, k, v = (torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3))
            dt = fv.zeit(q, k, v)
            basis.setdefault(n, dt)
            fv.aus(f"  S={n}: {dt * 1000:7.1f} ms  ({basis[n] / dt:.2f}x gegen V0, "
                   f"{4 * n * n * 128 * 24 / dt / 1e12:.1f} 'TFLOPS' bei voller Rechnung)")
    with open(r"C:\flux-train\output\flash_int8_probe.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(fv.ZEILEN) + "\n")


if __name__ == "__main__":
    main()
