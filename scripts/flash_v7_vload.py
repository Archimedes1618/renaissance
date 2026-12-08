# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""v7 mit breiteren V-Loads (01.12.2026). Zeitanteile v7 (flash_zeitanteile_v7.py): globale K/V-Loads ~15 %.
Bisher holt jeder Thread V als NV*2 = 8 einzelne Dwords (je eigene 64-Bit-Adresse). Hier: Thread t nimmt das
Schluesselpaar p = t / 16 und die Dword-Spalten 4g..4g+3 (g = t % 16), laedt je Schluessel ein u4 (2 globale Loads)
und schreibt die 8 Dwords der V^T-Zeile p (Positionen 8g..8g+7) als 2 u4 in die LDS. Gleiche Daten -> bitgleich.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_v7_vload.py    Ergebnis: output\\flash_v7_vload.txt"""
import sys

sys.path.insert(0, r"C:\flux-train\scripts")
import flash_bc64 as b  # noqa: E402
import flash_prefetch as fp  # noqa: E402
from flash_bc64 import ersetze  # noqa: E402
from flash_gfx906 import _fa, _v7  # noqa: E402

V7 = "#define NT 512\n" + _v7(_fa.SORGENTE_AVANTI_256.replace("#define BR 64", "#define BR 128")
                              .replace("#define BC 32", "#define BC 64"))

LADEN_ALT = """        unsigned int va[NV], vz[NV];
        #pragma unroll
        for (int n = 0; n < NV; ++n) {
            const int k = c0 + 2 * (vk + n * (NT / D2));
            va[n] = (k < Sk) ? *(const unsigned int*)(Vp + (i64)k * vs_ + 2 * vc) : 0u;
            vz[n] = (k + 1 < Sk) ? *(const unsigned int*)(Vp + (i64)(k + 1) * vs_ + 2 * vc) : 0u;
        }
"""
LADEN_NEU = """        /* V: Schluesselpaar vp_ = t / 16, Dword-Spalten 4 vg_ .. 4 vg_ + 3, je Schluessel ein u4 */
        static_assert((BC / 2) * (D2 / 4) == NT, "V-Load: ein Paar x 4 Spalten je Thread");
        const int vp_ = t >> 4, vg_ = t & 15, vk0 = c0 + 2 * vp_;
        u4 vA = {0u, 0u, 0u, 0u}, vB = {0u, 0u, 0u, 0u};
        if (vk0 < Sk) vA = *(const u4*)(Vp + (i64)vk0 * vs_ + 8 * vg_);
        if (vk0 + 1 < Sk) vB = *(const u4*)(Vp + (i64)(vk0 + 1) * vs_ + 8 * vg_);
"""
SCHREIBEN_ALT = """        #pragma unroll
        for (int n = 0; n < NV; ++n) {
            const h2 ha = come_h2(va[n]), hz = come_h2(vz[n]);
            const h2 lo = {ha.x, hz.x}, hi = {ha.y, hz.y};
            u2 x = {come_u(lo), come_u(hi)};
            *(u2*)(KV + (vk + n * (NT / D2)) * VSTR + 2 * vc) = x;
        }
"""
SCHREIBEN_NEU = """        {
            unsigned int w[8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const h2 ha = come_h2(el(vA, e)), hz = come_h2(el(vB, e));
                const h2 lo = {ha.x, hz.x}, hi = {ha.y, hz.y};
                w[2 * e] = come_u(lo);
                w[2 * e + 1] = come_u(hi);
            }
            u4 w0 = {w[0], w[1], w[2], w[3]}, w1 = {w[4], w[5], w[6], w[7]};
            *(u4*)(KV + vp_ * VSTR + 8 * vg_) = w0;
            *(u4*)(KV + vp_ * VSTR + 8 * vg_ + 4) = w1;
        }
"""


def vload(src):
    return ersetze(ersetze(src, LADEN_ALT, LADEN_NEU), SCHREIBEN_ALT, SCHREIBEN_NEU)


b.VARIANTEN.clear()
b.VARIANTEN.update({"v6": fp.V6, "v7": V7, "v7-vload": vload(V7)})

if __name__ == "__main__":
    b.main()
