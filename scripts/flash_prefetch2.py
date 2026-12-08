# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Flash v6 mit Prefetch, Runde 2 (01.12.2026). Aufbauend auf flash_prefetch.py (P1P3: K-Prefetch + V-Pipeline in
P*V, 1,05-1,06x, bitgleich). Hier zusaetzlich weniger Barrieren (ein Block je CU -> jede Barriere haelt alle 8
Wavefronts an):

  P4  eigener LDS-Puffer fuer V^T (62 statt 53,7 KB) und V-Prefetch wie K: K und V^T des Blocks werden am
      Rundenanfang aus Registern geschrieben, danach der naechste Block geladen. 3 Barrieren je Block statt 4.
  P5  wie P4, aber P (Softmax-Ergebnis) nur per Wavefront-Fence statt __syncthreads: die Zeilen tr + RS*i von P
      schreiben und lesen dieselben 16 Lanes (gleiches tr = dieselbe Wavefront). 2 Barrieren je Block.

Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_prefetch2.py    Ergebnis: output\\flash_prefetch2.txt"""
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_prefetch as fp
import flash_varianten as fv
from flash_gfx906 import _fa, pruefe_geraet

V6 = fp.V6
SCHLEIFE = "    for (int bk = 0; bk < n_blocchi; ++bk) {\n"
QK_START = "        float s[RI][NJ];\n"
VT_SYNC = "        __syncthreads();                    /* K letta da tutti: lo spazio passa a V^T */\n"
PV_START = "        #pragma unroll 2\n        for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {\n"
EPILOG = "\n    #pragma unroll\n    for (int i = 0; i < RI; ++i) {\n        const int r = r0 + tr + RS * i;\n        if (r < Sq) {"
LDS_KV = "    __shared__ unsigned int KV[KVN];       /* K, poi V trasposta a coppie di chiavi */\n"


def stueck(src, a, b):
    i, j = src.index(a), src.index(b)
    assert src.count(a) == 1 and src.count(b) == 1 and i < j
    return src[i:j]


def neu(wave_fence):
    src = fp.p3(V6)  # P*V mit V-Pipeline (liest noch aus KV)
    qk_softmax = stueck(src, QK_START, VT_SYNC)
    pv = stueck(src, PV_START, EPILOG).replace("*(const u4*)(KV + ", "*(const u4*)(Vt + ")
    assert pv.count("(Vt + ") == 2
    if wave_fence:
        sync_p = ("        /* P: Zeilen tr + RS*i schreiben und lesen dieselben 16 Lanes (eine Wavefront) */\n"
                  "        __asm__ volatile(\"s_waitcnt lgkmcnt(0)\" ::: \"memory\");\n")
    else:
        sync_p = "        __syncthreads();\n"
    schleife = SCHLEIFE + """        const int c0 = bk * BC;
        __syncthreads();                    /* K, V^T und P der Vorrunde von allen gelesen */
        *(u4*)(KV + kr_r * QSTR + kr_c) = kn;
        #pragma unroll
        for (int n = 0; n < NV; ++n) {
            const h2 ha = come_h2(vna[n]), hz = come_h2(vnz[n]);
            const h2 lo = {ha.x, hz.x}, hi = {ha.y, hz.y};
            u2 x = {come_u(lo), come_u(hi)};
            *(u2*)(Vt + (vk + n * (NT / D2)) * VSTR + 2 * vc) = x;
        }
        if (bk + 1 < n_blocchi) {           /* naechsten Block schon laden (Latenz liegt unter Q*K und P*V) */
            const int c1 = c0 + BC, rn = c1 + kr_r;
            u4 z = {0u, 0u, 0u, 0u};
            kn = z;
            if (rn < Sk) kn = *(const u4*)(Kp + (i64)rn * ks_ + 2 * kr_c);
            #pragma unroll
            for (int n = 0; n < NV; ++n) {
                const int k = c1 + 2 * (vk + n * (NT / D2));
                vna[n] = (k < Sk) ? *(const unsigned int*)(Vp + (i64)k * vs_ + 2 * vc) : 0u;
                vnz[n] = (k + 1 < Sk) ? *(const unsigned int*)(Vp + (i64)(k + 1) * vs_ + 2 * vc) : 0u;
            }
        }
        __syncthreads();
""" + qk_softmax + sync_p + pv
    i0, i1 = src.index(SCHLEIFE), src.index(EPILOG)
    src = src[:i0] + schleife + src[i1:]
    src = src.replace(LDS_KV, LDS_KV + "    __shared__ unsigned int Vt[(BC / 2) * VSTR];   /* V^T, eigener Puffer */\n")
    vor = fp.K_VOR_NEU + """    unsigned int vna[NV], vnz[NV];
    #pragma unroll
    for (int n = 0; n < NV; ++n) {
        const int k = 2 * (vk + n * (NT / D2));
        vna[n] = (k < Sk) ? *(const unsigned int*)(Vp + (i64)k * vs_ + 2 * vc) : 0u;
        vnz[n] = (k + 1 < Sk) ? *(const unsigned int*)(Vp + (i64)(k + 1) * vs_ + 2 * vc) : 0u;
    }
"""
    return fp.ersetze(src, fp.K_VOR, vor)


VARIANTEN = {"v6": V6, "P1P3": fp.p3(fp.p1(V6)), "P4": neu(False), "P5": neu(True)}


def main():
    fp.VARIANTEN.clear()
    fp.VARIANTEN.update(VARIANTEN)
    alt_main_aus = r"C:\flux-train\output\flash_prefetch.txt"
    torch.cuda.set_device(0)
    pruefe_geraet(torch.device("cuda:0"))
    zeilen = [f"Flash v6 Prefetch Runde 2, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}"]
    print(zeilen[0], flush=True)
    g = torch.Generator(device="cpu").manual_seed(1)
    daten = {n: tuple(torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3)) for n, _ in fp.FORMEN}
    basis, ref = {}, {}
    for name, src in VARIANTEN.items():
        _fa.KERNEL["fa_avanti"] = (src, 512, 128)
        _fa._funzioni.pop(("fa_avanti", 128), None)
        try:
            ausg = {n: _fa.avanti(*daten[n])[0].clone() for n, _ in fp.FORMEN}
            zeiten = {n: fv.zeit(*daten[n], wdh=9) for n, _ in fp.FORMEN}
        except Exception as e:  # noqa: BLE001
            zeile = f"{name:<5} FEHLER {type(e).__name__}: {str(e)[:600]}"
            zeilen.append(zeile)
            print(zeile, flush=True)
            continue
        at = fv.attribute(name)
        if name == "v6":
            basis, ref = zeiten, ausg
        gleich = all(torch.equal(ausg[n], ref[n]) for n, _ in fp.FORMEN)
        maxd = max((ausg[n].float() - ref[n].float()).abs().max().item() for n, _ in fp.FORMEN)
        zeile = f"{name:<5} VGPR {at.get('VGPR')} Scratch {at.get('Scratch')} LDS {at.get('LDS')} bitgleich {gleich} (max {maxd:.1e})"
        for n, t in fp.FORMEN:
            tf = 4 * n * n * 128 * 24 / zeiten[n] / 1e12
            zeile += f" | {t} {zeiten[n] * 1000:6.1f} ms {tf:4.1f} TF {basis[n] / zeiten[n]:4.2f}x"
        zeilen.append(zeile)
        print(zeile, flush=True)
    with open(r"C:\flux-train\output\flash_prefetch2.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)
    del alt_main_aus


if __name__ == "__main__":
    main()
