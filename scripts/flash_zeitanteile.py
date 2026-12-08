# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Wo verliert Flash v6 die Zeit? (01.12.2026) Ablation am Vorwaertskernel D=128 (512 Threads, 128 Queries x 32 Keys).
Jede Variante laesst einen Teil weg oder nimmt dessen LDS-Lesebefehle aus der Schleife (Adresse ohne Laufindex,
der Compiler zieht den Load heraus). Ergebnisse dieser Varianten sind falsch, nur die Zeit zaehlt.

  v6                  vollstaendig (im Server)
  ohne QK             Q*K^T-Schleife leer (Scores 0)
  ohne PV             P*V-Schleife leer
  ohne QK+PV          nur Laden, Softmax, Barrieren
  ohne exp            exp2 durch Subtraktion ersetzt (Softmax-Rechnung sonst gleich)
  QK ohne K-LDS       K-Zeilen nur einmal je Block gelesen (statt je c)
  QK ohne Q-LDS       Q-Zeilen nur einmal je Block gelesen
  PV ohne V-LDS       V^T nur einmal gelesen
  PV ohne P-LDS       P nur einmal gelesen
  ohne globale Loads  K/V nicht aus dem Grafikspeicher geladen (LDS-Inhalt beliebig)

Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript flash_zeitanteile.py   (Karte frei)
Ergebnis: C:\\flux-train\\output\\flash_zeitanteile.txt"""
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_varianten as fv
from flash_gfx906 import _fa, _v6, pruefe_geraet

V6 = _v6(fv.k256(512, 128, 32)[0])


def ersetze(src, *paare):
    for alt, neu in paare:
        assert src.count(alt) >= 1, f"nicht gefunden: {alt}"
        src = src.replace(alt, neu)
    return src


QK_SCHLEIFE = "for (int c = 0; c < D2; c += 4) {"
PV_SCHLEIFE = "for (int kp4 = 0; kp4 < BC / 2; kp4 += 4) {"
VARIANTEN = {
    "v6": V6,
    "ohne QK": ersetze(V6, (QK_SCHLEIFE, "for (int c = 0; c < 0; c += 4) {")),
    "ohne PV": ersetze(V6, (PV_SCHLEIFE, "for (int kp4 = 0; kp4 < 0; kp4 += 4) {")),
    "ohne QK+PV": ersetze(V6, (QK_SCHLEIFE, "for (int c = 0; c < 0; c += 4) {"),
                          (PV_SCHLEIFE, "for (int kp4 = 0; kp4 < 0; kp4 += 4) {")),
    "ohne exp": ersetze(V6, ("__builtin_amdgcn_exp2f(s[i][j] - mn)", "(s[i][j] - mn)"),
                        ("__builtin_amdgcn_exp2f(m[i] - mn)", "(m[i] - mn)")),
    "QK ohne K-LDS": ersetze(V6, ("KV + (tc + 16 * j) * QSTR + c)", "KV + (tc + 16 * j) * QSTR)")),
    "QK ohne Q-LDS": ersetze(V6, ("Qs + (tr + RS * i) * QSTR + c)", "Qs + (tr + RS * i) * QSTR)")),
    "PV ohne V-LDS": ersetze(V6, ("(const u4*)(KV + (kp4 + e) * VSTR + 4 * tc + 64 * w)", "(const u4*)(KV + 4 * tc + 64 * w)")),
    "PV ohne P-LDS": ersetze(V6, ("(const u4*)(Ps + (tr + RS * i) * PSTR + kp4)", "(const u4*)(Ps + (tr + RS * i) * PSTR)")),
    "ohne globale Loads": ersetze(V6, ("carica(KV, Kp, ks_, c0, BC, Sk, t, NT);", ""),
                                  ("va[n] = (k < Sk) ? *(const unsigned int*)(Vp + (i64)k * vs_ + 2 * vc) : 0u;", "va[n] = k;"),
                                  ("vz[n] = (k + 1 < Sk) ? *(const unsigned int*)(Vp + (i64)(k + 1) * vs_ + 2 * vc) : 0u;",
                                   "vz[n] = k + 1;")),
}
FORMEN = [(4608, "Lauf 1024"), (8704, "Aktion 1024+Ref"), (16896, "Lauf 2048")]


def main():
    torch.cuda.set_device(0)
    pruefe_geraet(torch.device("cuda:0"))
    zeilen = [f"Flash v6 Zeitanteile D=128, 24 Koepfe, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}"]
    print(zeilen[0], flush=True)
    g = torch.Generator(device="cpu").manual_seed(1)
    daten = {n: tuple(torch.randn(1, 24, n, 128, generator=g).cuda().half() for _ in range(3)) for n, _ in FORMEN}
    kopf = f"{'Variante':<20} {'VGPR':>5} {'LDS':>6}" + "".join(f" {t + ' ms':>17} {'%v6':>5}" for _, t in FORMEN)
    zeilen.append(kopf)
    print(kopf, flush=True)
    basis = {}
    for name, src in VARIANTEN.items():
        _fa.KERNEL["fa_avanti"] = (src, 512, 128)  # src enthaelt schon "#define NT 512" (k256)
        _fa._funzioni.pop(("fa_avanti", 128), None)
        try:
            zeiten = {n: fv.zeit(*daten[n], wdh=9) for n, _ in FORMEN}
        except Exception as e:  # noqa: BLE001
            zeile = f"{name:<20} FEHLER {type(e).__name__}: {str(e)[:200]}"
            zeilen.append(zeile)
            print(zeile, flush=True)
            continue
        at = fv.attribute(name)  # Register/LDS des gerade geladenen Kernels
        if not basis:  # erste Variante ist die Basis
            basis = zeiten
        zeile = f"{name:<20} {at.get('VGPR', '?'):>5} {at.get('LDS', '?'):>6}"
        for n, _ in FORMEN:
            tf = 4 * n * n * 128 * 24 / zeiten[n] / 1e12
            zeile += f" {zeiten[n] * 1000:8.1f} ({tf:4.1f} TF) {zeiten[n] / basis[n] * 100:4.0f}%"
        zeilen.append(zeile)
        print(zeile, flush=True)
    with open(r"C:\flux-train\output\flash_zeitanteile.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
