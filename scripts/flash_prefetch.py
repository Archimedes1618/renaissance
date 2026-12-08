# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Flash v6 mit Prefetch (01.12.2026). Befund aus flash_zeitanteile.py / flash_isa.py: globale K-Loads liegen frei
(carica: laden -> sofort in die LDS schreiben, ~15 %), und in P*V wird jeder V-Lesebefehl sofort abgewartet
(128-VGPR-Grenze, nur 2 Wavefronts je SIMD).

  P1   K-Prefetch: der K-Block bk+1 wird waehrend Block bk in Register geladen (ein u4 je Thread, BC*D2/4 == NT)
       und erst zu Beginn der naechsten Runde in die LDS geschrieben. Gleiche Rechnung -> bitgleich zu v6.
  P3   P*V mit vorgezogenem V-Lesen: V^T der Schluesselpaare e+1 wird vor der Rechnung mit e gelesen.
  P1P3 beides.

Prueft: VGPR/Scratch, bitgleich zu v6, Zeit bei S=4608/8704/16896.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_prefetch.py    Ergebnis: output\\flash_prefetch.txt"""
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_varianten as fv
from flash_gfx906 import _fa, _v6, pruefe_geraet

V6 = _v6(fv.k256(512, 128, 32)[0])


def ersetze(src, alt, neu):
    assert src.count(alt) == 1, f"nicht eindeutig: {alt[:80]}"
    return src.replace(alt, neu)


K_VOR = "    const int vc = t & (D2 - 1), vk = t / D2;   /* colonna (dword) e coppia di partenza per V */\n"
K_VOR_NEU = K_VOR + """    /* Prefetch: ein u4 des K-Blocks je Thread (BC * D2 / 4 == NT), Block 0 schon vor der Schleife */
    static_assert(BC * (D2 / 4) == NT, "K-Prefetch: ein u4 je Thread");
    const int kr_r = t / (D2 / 4), kr_c = (t - kr_r * (D2 / 4)) * 4;
    u4 kn = {0u, 0u, 0u, 0u};
    if (kr_r < Sk) kn = *(const u4*)(Kp + (i64)kr_r * ks_ + 2 * kr_c);
"""
K_LADEN = "        carica(KV, Kp, ks_, c0, BC, Sk, t, NT);\n"
K_LADEN_NEU = """        *(u4*)(KV + kr_r * QSTR + kr_c) = kn;
        if (bk + 1 < n_blocchi) {
            const int rn = c0 + BC + kr_r;
            u4 z = {0u, 0u, 0u, 0u};
            kn = z;
            if (rn < Sk) kn = *(const u4*)(Kp + (i64)rn * ks_ + 2 * kr_c);
        }
"""
PV_V6 = """            #pragma unroll
            for (int e = 0; e < 4; ++e)
                #pragma unroll
                for (int w = 0; w < DU / 4; ++w) {
                    const u4 v4 = *(const u4*)(KV + (kp4 + e) * VSTR + 4 * tc + 64 * w);
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const h2 vv = come_h2(el(v4, z));
                        #pragma unroll
                        for (int i = 0; i < RI; ++i) o[i][4 * w + z] = DOT2(come_h2(el(pa[i], e)), vv, o[i][4 * w + z]);
                    }
                }"""
PV_PIPE = """            u4 vcur[DU / 4];
            #pragma unroll
            for (int w = 0; w < DU / 4; ++w) vcur[w] = *(const u4*)(KV + kp4 * VSTR + 4 * tc + 64 * w);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                u4 vnext[DU / 4];
                if (e < 3) {
                    #pragma unroll
                    for (int w = 0; w < DU / 4; ++w) vnext[w] = *(const u4*)(KV + (kp4 + e + 1) * VSTR + 4 * tc + 64 * w);
                }
                #pragma unroll
                for (int w = 0; w < DU / 4; ++w)
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const h2 vv = come_h2(el(vcur[w], z));
                        #pragma unroll
                        for (int i = 0; i < RI; ++i) o[i][4 * w + z] = DOT2(come_h2(el(pa[i], e)), vv, o[i][4 * w + z]);
                    }
                if (e < 3) {
                    #pragma unroll
                    for (int w = 0; w < DU / 4; ++w) vcur[w] = vnext[w];
                }
            }"""


def p1(src):
    return ersetze(ersetze(src, K_VOR, K_VOR_NEU), K_LADEN, K_LADEN_NEU)


def p3(src):
    return ersetze(src, PV_V6, PV_PIPE)


VARIANTEN = {"v6": V6}
FORMEN = [(4608, "Lauf 1024"), (8704, "Aktion+Ref"), (16896, "Lauf 2048")]


def main():
    torch.cuda.set_device(0)
    pruefe_geraet(torch.device("cuda:0"))
    # PV-Text im v6 pruefen (nach _v6: Schleife ueber e aussen? sonst Hinweis)
    if V6.count(PV_V6) != 1:
        i = V6.find("for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {")
        print("PV-Abschnitt in v6 anders als erwartet:\n" + V6[i:i + 1200], flush=True)
        VARIANTEN.update({"P1": p1(V6)})
    else:
        VARIANTEN.update({"P1": p1(V6), "P3": p3(V6), "P1P3": p3(p1(V6))})
    zeilen = [f"Flash v6 + Prefetch, D=128, 24 Koepfe, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}"]
    print(zeilen[0], flush=True)
    g = torch.Generator(device="cpu").manual_seed(1)
    daten = {n: tuple(torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3)) for n, _ in FORMEN}
    basis, ref = {}, {}
    for name, src in VARIANTEN.items():
        _fa.KERNEL["fa_avanti"] = (src, 512, 128)
        _fa._funzioni.pop(("fa_avanti", 128), None)
        try:
            ausg = {n: _fa.avanti(*daten[n])[0].clone() for n, _ in FORMEN}
            zeiten = {n: fv.zeit(*daten[n], wdh=9) for n, _ in FORMEN}
        except Exception as e:  # noqa: BLE001
            zeile = f"{name:<6} FEHLER {type(e).__name__}: {str(e)[:400]}"
            zeilen.append(zeile)
            print(zeile, flush=True)
            continue
        at = fv.attribute(name)
        if name == "v6":
            basis, ref = zeiten, ausg
        gleich = all(torch.equal(ausg[n], ref[n]) for n, _ in FORMEN)
        maxd = max((ausg[n].float() - ref[n].float()).abs().max().item() for n, _ in FORMEN)
        zeile = f"{name:<6} VGPR {at.get('VGPR')} Scratch {at.get('Scratch')} LDS {at.get('LDS')}  bitgleich {gleich} (max {maxd:.1e})"
        for n, t in FORMEN:
            tf = 4 * n * n * 128 * 24 / zeiten[n] / 1e12
            zeile += f" | {t} {zeiten[n] * 1000:6.1f} ms {tf:4.1f} TF {basis[n] / zeiten[n]:4.2f}x"
        zeilen.append(zeile)
        print(zeile, flush=True)
    with open(r"C:\flux-train\output\flash_prefetch.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
