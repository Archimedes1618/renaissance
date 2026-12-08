# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Wo verliert Flash v7 die Zeit? (01.12.2026) Wie flash_zeitanteile.py, aber am v7-Kernel (flash_gfx906._v7).
Ergebnis: C:\\flux-train\\output\\flash_zeitanteile_v7.txt
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_zeitanteile_v7.py"""
import sys

sys.path.insert(0, r"C:\flux-train\scripts")
import flash_varianten as fv  # noqa: E402
import flash_zeitanteile as za  # noqa: E402
from flash_gfx906 import _fa, _v7  # noqa: E402

V7 = "#define NT 512\n" + _v7(_fa.SORGENTE_AVANTI_256.replace("#define BR 64", "#define BR 128")
                              .replace("#define BC 32", "#define BC 64"))
ers = za.ersetze
QK = "for (int c = 0; c < D2; c += 4) {"
PV = "for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {"
za.VARIANTEN = {
    "v7": V7,
    "ohne QK": ers(V7, (QK, "for (int c = 0; c < 0; c += 4) {")),
    "ohne PV": ers(V7, (PV, "for (int kp4 = 0; kp4 < 0; kp4 += 4) {")),
    "ohne QK+PV": ers(V7, (QK, "for (int c = 0; c < 0; c += 4) {"), (PV, "for (int kp4 = 0; kp4 < 0; kp4 += 4) {")),
    "ohne exp": ers(V7, ("__builtin_amdgcn_exp2f(s[i][j] - mn)", "(s[i][j] - mn)"),
                    ("__builtin_amdgcn_exp2f(m[i] - mn)", "(m[i] - mn)")),
    "QK ohne K-LDS": ers(V7, ("KV + (c >> 2) * (BC * 4) + (tc + 16 * j) * 4)", "KV + (tc + 16 * j) * 4)")),
    "QK ohne Q-LDS": ers(V7, ("Qs + (c >> 2) * (BR * 4) + (tr + RS * i) * 4)", "Qs + (tr + RS * i) * 4)")),
    "PV ohne V-LDS": ers(V7, ("(KV + (kp4 + e + 1) * VSTR + 4 * tc + 64 * w)", "(KV + 4 * tc + 64 * w)"),
                         ("(KV + kp4 * VSTR + 4 * tc + 64 * w)", "(KV + 4 * tc + 64 * w)")),
    "ohne globale Loads": ers(V7, ("carica(KV, Kp, ks_, c0, BC, Sk, t, NT);", ""),
                              ("va[n] = (k < Sk) ? *(const unsigned int*)(Vp + (i64)k * vs_ + 2 * vc) : 0u;", "va[n] = k;"),
                              ("vz[n] = (k + 1 < Sk) ? *(const unsigned int*)(Vp + (i64)(k + 1) * vs_ + 2 * vc) : 0u;",
                               "vz[n] = k + 1;")),
}
_alt_open = open


def _open(pfad, *a, **k):  # Ergebnisdatei nicht ueberschreiben
    return _alt_open(pfad.replace("flash_zeitanteile.txt", "flash_zeitanteile_v7.txt"), *a, **k)


za.open = _open
del fv

if __name__ == "__main__":
    za.main()
