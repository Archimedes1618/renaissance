# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Flash mit spaltenblockweisem LDS-Layout (01.12.2026). Gegenprobe flash_bc64_gegenprobe.py: ohne Padding kosten
Bank-Konflikte 45 % (16 Lanes lesen 16 K-Zeilen am selben u4-Spaltenblock -> gleiche Banks). Statt Padding liegen
Q, K und P "slot-major" in der LDS: Adresse = Spaltenblock * (Zeilen * 4) + Zeile * 4 (+ Rest). 16 verschiedene
Zeilen am selben Block liegen damit hintereinander (verschiedene Banks), und die Adresse bleibt Basis + Konstante
(kein Zusatzbefehl). Ohne Padding passen Q (32 KB) + K bzw. V^T (16 KB) + P (16 KB) bei BC=64 genau in 64 KB.

  P1P3-nodrop   bisher beste Variante (BC=32, Padding), 1,07-1,08x gegen v6, bitgleich
  S32           BC=32 slot-major (muss bitgleich zu v6 sein)
  S64           BC=64 slot-major (4x4-Registerkachel, 8 dot2 je K/Q-Lesebefehl)
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_slotmajor.py    Ergebnis: output\\flash_slotmajor.txt"""
import sys

sys.path.insert(0, r"C:\flux-train\scripts")
import flash_bc64 as b  # noqa: E402
import flash_prefetch as fp  # noqa: E402
from flash_bc64 import ersetze  # noqa: E402


def slotmajor(src):
    src = b.ohne_padding(src)
    src = ersetze(src, "        *(u4*)(dst + riga * QSTR + col) = x;",
                  "        *(u4*)(dst + (col >> 2) * (righe * 4) + riga * 4) = x;")
    src = ersetze(src, "qa[i] = *(const u4*)(Qs + (tr + RS * i) * QSTR + c);",
                  "qa[i] = *(const u4*)(Qs + (c >> 2) * (BR * 4) + (tr + RS * i) * 4);")
    src = ersetze(src, "kb[j] = *(const u4*)(KV + (tc + 16 * j) * QSTR + c);",
                  "kb[j] = *(const u4*)(KV + (c >> 2) * (BC * 4) + (tc + 16 * j) * 4);")
    src = ersetze(src, "*(u4*)(KV + rr * QSTR + cc) = kn[q];", "*(u4*)(KV + (cc >> 2) * (BC * 4) + rr * 4) = kn[q];")
    src = ersetze(src, "Ph[(tr + RS * i) * (2 * PSTR) + tc + 16 * j] = (f16)s[i][j];",
                  "Ph[2 * (((tc + 16 * j) >> 3) * (BR * 4) + (tr + RS * i) * 4 + (((tc + 16 * j) >> 1) & 3))"
                  " + ((tc + 16 * j) & 1)] = (f16)s[i][j];")
    return ersetze(src, "pa[i] = *(const u4*)(Ps + (tr + RS * i) * PSTR + kp4);",
                   "pa[i] = *(const u4*)(Ps + (kp4 >> 2) * (BR * 4) + (tr + RS * i) * 4);")


def bauen(v6_text):
    return slotmajor(b.p1_allg(fp.p3(b.nodrop(v6_text))))


b.VARIANTEN.clear()
b.VARIANTEN.update({
    "v6": fp.V6,
    "P1P3-nodrop": b.nodrop(fp.p3(fp.p1(fp.V6))),
    "S32": bauen(fp.V6),
    "S64": bauen(b.V6_64),
})


def bauen_ohne(v6_text, p1=True, p3=True):
    """wie bauen(), K-Prefetch (P1) und V-Pipeline (P3) einzeln abschaltbar; ohne P1 laedt carica K slot-major."""
    src = b.nodrop(v6_text)
    if p3:
        src = fp.p3(src)
    if p1:
        return slotmajor(b.p1_allg(src))
    return slotmajor_ohne_p1(src)


def slotmajor_ohne_p1(src):
    """slotmajor ohne den K-Prefetch-Store (K kommt ueber carica, dessen Store schon umgestellt wird)."""
    src = b.ohne_padding(src)
    src = ersetze(src, "        *(u4*)(dst + riga * QSTR + col) = x;",
                  "        *(u4*)(dst + (col >> 2) * (righe * 4) + riga * 4) = x;")
    src = ersetze(src, "qa[i] = *(const u4*)(Qs + (tr + RS * i) * QSTR + c);",
                  "qa[i] = *(const u4*)(Qs + (c >> 2) * (BR * 4) + (tr + RS * i) * 4);")
    src = ersetze(src, "kb[j] = *(const u4*)(KV + (tc + 16 * j) * QSTR + c);",
                  "kb[j] = *(const u4*)(KV + (c >> 2) * (BC * 4) + (tc + 16 * j) * 4);")
    src = ersetze(src, "Ph[(tr + RS * i) * (2 * PSTR) + tc + 16 * j] = (f16)s[i][j];",
                  "Ph[2 * (((tc + 16 * j) >> 3) * (BR * 4) + (tr + RS * i) * 4 + (((tc + 16 * j) >> 1) & 3))"
                  " + ((tc + 16 * j) & 1)] = (f16)s[i][j];")
    return ersetze(src, "pa[i] = *(const u4*)(Ps + (tr + RS * i) * PSTR + kp4);",
                   "pa[i] = *(const u4*)(Ps + (kp4 >> 2) * (BR * 4) + (tr + RS * i) * 4);")


if __name__ == "__main__":
    b.main()
