# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""P·V-Teil des Flash-Kernels v5 (29.11.2026). Im Original liest jeder Thread V^T aus der LDS mit 32 ds_read_b32 je
Schleifendurchlauf (Spalten d = tc + 16u liegen 16 dword auseinander). Variante "b128": jeder Thread haelt die Spalten
d = 4*tc + 64*w + z (z < 4), liest also je w ein zusammenhaengendes u4 (ds_read_b128): 8 statt 32 LDS-Lesebefehle.
Gleiche Rechnung (gleiche Summationsreihenfolge je Ausgabeelement), nur andere Spaltenzuordnung der Threads.
"ohnePV" (nur Zeit, Ergebnis Unsinn): P·V weggelassen.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_pv_probe.py"""
import sys

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_varianten as fv
from flash_gfx906 import _fa, _v6

PV_ALT = """                for (int u = 0; u < DU; ++u) {
                    const h2 vv = come_h2(KV[(kp4 + e) * VSTR + tc + 16 * u]);
                    #pragma unroll
                    for (int i = 0; i < RI; ++i) o[i][u] = DOT2(come_h2(el(pa[i], e)), vv, o[i][u]);
                }"""
PV_NEU = """                for (int w = 0; w < DU / 4; ++w) {
                    const u4 v4 = *(const u4*)(KV + (kp4 + e) * VSTR + 4 * tc + 64 * w);
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const h2 vv = come_h2(el(v4, z));
                        #pragma unroll
                        for (int i = 0; i < RI; ++i) o[i][4 * w + z] = DOT2(come_h2(el(pa[i], e)), vv, o[i][4 * w + z]);
                    }
                }"""
AUS_ALT = "for (int u = 0; u < DU; ++u) riga[tc + 16 * u] = (f16)(o[i][u] * inv);"
AUS_NEU = "for (int u = 0; u < DU; ++u) riga[4 * tc + 64 * (u / 4) + (u % 4)] = (f16)(o[i][u] * inv);"
PV_SCHLEIFE = "for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {"


def b128(nt, br, bc):
    src, nt, br = fv.k256(nt, br, bc)
    assert src.count(PV_ALT) == 1 and src.count(AUS_ALT) == 1
    return (src.replace(PV_ALT, PV_NEU).replace(AUS_ALT, AUS_NEU), nt, br)


DPP_MAKRO = ("#define ROR16(x, n) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, (x)), "
             "0x120 + (n), 0xF, 0xF, false))\n")


def dpp(quelle):
    """Zeilenreduktionen (16 Lanes gleicher Zeile) per DPP row_ror statt __shfl_xor (ds_bpermute ueber die LDS).
    Max ist exakt gleich; die Summe kann je Lane in anderer Reihenfolge entstehen (Abweichung ~1 ulp)."""
    src, nt, br = quelle
    for var, op in (("mx", "fmaxf(mx, {})"), ("somma", "somma + {}")):
        for n_alt, n_neu in ((1, 8), (2, 4), (4, 2), (8, 1)):
            alt = f"{var} = fmaxf({var}, __shfl_xor({var}, {n_alt}, 16));" if var == "mx" else \
                f"{var} += __shfl_xor({var}, {n_alt}, 16);"
            assert src.count(alt) == 1, alt
            src = src.replace(alt, f"{var} = " + op.format(f"ROR16({var}, {n_neu})") + ";")
    return (DPP_MAKRO + src, nt, br)


def ohne_pv(nt, br, bc):
    src, nt, br = fv.k256(nt, br, bc)
    assert src.count(PV_SCHLEIFE) == 1
    return (src.replace(PV_SCHLEIFE, "for (int kp4 = 0; kp4 < 0; kp4 += 4) {"), nt, br)


fv.VARIANTEN = {
    "V0 bisher (256 Thr, 64x64)": (_fa.SORGENTE_AVANTI, 256, 64),
    "V5 (im Server, 512 Thr, 128x32)": fv.k256(512, 128, 32),
    "V5-b128 (512 Thr, 128x32)": b128(512, 128, 32),
    "V5-b128-dpp (512 Thr, 128x32)": dpp(b128(512, 128, 32)),
    "v6 aus flash_gfx906 (= V5-b128-dpp)": (_v6(fv.k256(512, 128, 32)[0]), 512, 128),
}
# Runde 29.11.2026 01:06 (S=8704): V5-b128 89,8 ms (1,46x, 113 VGPR, kein Scratch), V2-b128 93,2 ms,
# b128 256 Thr 64x64 131,2 ms (195 VGPR), b128 512 Thr 128x64 passt nicht in die LDS (70,6 KB), V5-ohnePV 59,4 ms.

if __name__ == "__main__":
    fv.main()
