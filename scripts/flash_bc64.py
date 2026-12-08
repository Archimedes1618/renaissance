# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Flash: 64 statt 32 Keys je Block (01.12.2026). Q*K^T liest bei 4x2-Registerkachel ~5,3 dot2 je ds_read_b128
(LDS-gebunden); mit BC=64 (4x4) waeren es 8. Mit Padding braucht das 70,6 KB LDS (gfx906: 64 KB), ohne Padding
genau 64 KB (Q 32 + K bzw. V^T 16 + P 16) - dafuer Bank-Konflikte (Probe; XOR-Verschraenkung folgt, wenn es lohnt).
Ausserdem "nodrop": Dropout-Zweig entfernt (Inferenz: soglia = 0, riscala = 1 -> p * 1 = p, bitgleich), spart Register.

  P1P3          Referenz aus flash_prefetch.py (1,05-1,06x gegen v6, bitgleich)
  P1P3-nodrop   ohne Dropout-Zweig
  B64           BC=64, ohne Padding, nodrop, V-Pipeline (P3), K-Prefetch (2 u4 je Thread)
  B64-ohneP1    wie B64 ohne K-Prefetch
Prueft: VGPR/Scratch/LDS, Fehler gegen fp32 (S=2048) im Vergleich zu v6, Zeit S=4608/8704/16896.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_bc64.py    Ergebnis: output\\flash_bc64.txt"""
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_prefetch as fp
import flash_varianten as fv
from flash_gfx906 import _fa, _v6, pruefe_geraet


def ersetze(src, alt, neu, anzahl=1):
    assert src.count(alt) == anzahl, f"{src.count(alt)}x statt {anzahl}x: {alt[:90]}"
    return src.replace(alt, neu)


def nodrop(src):
    src = ersetze(src, "        sr[i] = seme_riga(s0, s1, bh, r0 + tr + RS * i);\n", "")
    src = ersetze(src, "    unsigned int sr[RI];\n", "")
    return ersetze(src, "(soglia == 0u || tenuto(sr[i], c0 + tc + 16 * j, soglia)) ? p * riscala : 0.0f", "p")


def ohne_padding(src):
    src = ersetze(src, "#define QSTR (D2 + 4)", "#define QSTR (D2)")
    src = ersetze(src, "#define VSTR (HEAD_DIM + 4)", "#define VSTR (HEAD_DIM)")
    return ersetze(src, "#define PSTR (BC / 2 + 4)", "#define PSTR (BC / 2)")


K_VOR_ALLG = fp.K_VOR + """    /* Prefetch: KPN u4 des K-Blocks je Thread, Block 0 schon vor der Schleife */
    #define KPN (BC * (D2 / 4) / NT)
    static_assert(BC * (D2 / 4) == KPN * NT, "K-Prefetch: ganze u4 je Thread");
    u4 kn[KPN];
    #pragma unroll
    for (int q = 0; q < KPN; ++q) {
        const int idx = t + q * NT, rr = idx / (D2 / 4), cc = (idx - rr * (D2 / 4)) * 4;
        u4 z = {0u, 0u, 0u, 0u};
        kn[q] = z;
        if (rr < Sk) kn[q] = *(const u4*)(Kp + (i64)rr * ks_ + 2 * cc);
    }
"""
K_LADEN_ALLG = """        #pragma unroll
        for (int q = 0; q < KPN; ++q) {
            const int idx = t + q * NT, rr = idx / (D2 / 4), cc = (idx - rr * (D2 / 4)) * 4;
            *(u4*)(KV + rr * QSTR + cc) = kn[q];
        }
        if (bk + 1 < n_blocchi) {
            #pragma unroll
            for (int q = 0; q < KPN; ++q) {
                const int idx = t + q * NT, rr = idx / (D2 / 4), cc = (idx - rr * (D2 / 4)) * 4, rn = c0 + BC + rr;
                u4 z = {0u, 0u, 0u, 0u};
                kn[q] = z;
                if (rn < Sk) kn[q] = *(const u4*)(Kp + (i64)rn * ks_ + 2 * cc);
            }
        }
"""


def p1_allg(src):
    return ersetze(ersetze(src, fp.K_VOR, K_VOR_ALLG), fp.K_LADEN, K_LADEN_ALLG)


V6_64 = _v6(fv.k256(512, 128, 64)[0])
VARIANTEN = {
    "v6": fp.V6,
    "P1P3": fp.p3(fp.p1(fp.V6)),
    "P1P3-nodrop": nodrop(fp.p3(fp.p1(fp.V6))),
    "B64": p1_allg(fp.p3(nodrop(ohne_padding(V6_64)))),
    "B64-ohneP1": fp.p3(nodrop(ohne_padding(V6_64))),
}


def main():
    torch.cuda.set_device(0)
    pruefe_geraet(torch.device("cuda:0"))
    zeilen = [f"Flash BC=64-Probe, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}"]
    print(zeilen[0], flush=True)
    g = torch.Generator(device="cpu").manual_seed(1)
    qs, ks, vs = (torch.randn(1, 24, 2048, 128, generator=g).cuda().half() for _ in range(3))
    ref32 = torch.softmax((qs.float() @ ks.float().transpose(-1, -2)) * 128 ** -0.5, dim=-1) @ vs.float()
    daten = {n: tuple(torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3)) for n, _ in fp.FORMEN}
    basis, ref = {}, {}
    for name, src in VARIANTEN.items():
        _fa.KERNEL["fa_avanti"] = (src, 512, 128)
        _fa._funzioni.pop(("fa_avanti", 128), None)
        try:
            fehler = (_fa.avanti(qs, ks, vs)[0].float() - ref32).abs().max().item()
            ausg = {n: _fa.avanti(*daten[n])[0].clone() for n, _ in fp.FORMEN}
            zeiten = {n: fv.zeit(*daten[n], wdh=9) for n, _ in fp.FORMEN}
        except Exception as e:  # noqa: BLE001
            zeile = f"{name:<12} FEHLER {type(e).__name__}: {str(e)[:600]}"
            zeilen.append(zeile)
            print(zeile, flush=True)
            continue
        at = fv.attribute(name)
        if name == "v6":
            basis, ref = zeiten, ausg
        gleich = all(torch.equal(ausg[n], ref[n]) for n, _ in fp.FORMEN)
        maxd = max((ausg[n].float() - ref[n].float()).abs().max().item() for n, _ in fp.FORMEN)
        zeile = (f"{name:<12} VGPR {at.get('VGPR')} Scratch {at.get('Scratch')} LDS {at.get('LDS')} "
                 f"Fehler fp32 {fehler:.1e} bitgleich v6 {gleich} (max {maxd:.1e})")
        for n, t in fp.FORMEN:
            tf = 4 * n * n * 128 * 24 / zeiten[n] / 1e12
            zeile += f" | {t} {zeiten[n] * 1000:6.1f} ms {tf:4.1f} TF {basis[n] / zeiten[n]:4.2f}x"
        zeilen.append(zeile)
        print(zeile, flush=True)
    with open(r"C:\flux-train\output\flash_bc64.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
