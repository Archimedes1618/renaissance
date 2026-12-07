r"""Auswertung FLUX 3 Klein (07.12.2026): Zeiten, Faktoren gegen den Ausgangsstand, TFLOPS und Abstand zu Gold
(PSNR ganzes Bild und grob = 64x64) aus api\test_output\flux3 (api\test_flux3.py). Keine GPU noetig.
Aufruf: python flux3_auswerten.py   Ergebnis: Ausgabe und docs\results\flux3_gesamt.jsonl (Rohzeilen + PSNR)"""
import json
import os

import numpy as np
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(API, "test_output", "flux3")
STUFEN = ["alt", "hd", "hdfast", "quality", "speed", "superspeed"]


def lade(p, klein=False):
    im = Image.open(p).convert("RGB")
    if klein:
        im = im.resize((64, 64), Image.Resampling.BOX)
    return np.asarray(im, dtype=np.float64)


def psnr(a, b):
    m = ((a - b) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def main():
    zeilen = []
    for name in ("ergebnisse_fp32.jsonl", "ergebnisse_mixed.jsonl"):
        p = os.path.join(D, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                zeilen += [json.loads(z) for z in f if z.strip()]
    werte = {(z["motiv"], z["groesse"], z["stufe"]): z for z in zeilen if "fehler" not in z}
    for z in werte.values():
        gold = os.path.join(D, f"f3_{z['motiv']}_{z['groesse']}_gold.png")
        if z["stufe"] != "gold" and os.path.exists(gold) and os.path.exists(z["pfad"]):
            z["psnr_gold"] = round(psnr(lade(z["pfad"]), lade(gold)), 2)
            z["psnr_gold_grob"] = round(psnr(lade(z["pfad"], True), lade(gold, True)), 2)
    for motiv in sorted({k[0] for k in werte}):
        groessen = sorted({k[1] for k in werte if k[0] == motiv})
        print(f"\n=== {motiv} (16 Schritte, Entrauschen; Faktor gegen alt; PSNR zu Gold ganz / grob) ===")
        for s in ["gold"] + STUFEN:
            teile = []
            for g in groessen:
                z = werte.get((motiv, g, s))
                if not z:
                    teile.append(f"{g}: –")
                    continue
                alt = werte.get((motiv, g, "alt"))
                fak = f" ({alt['denoise_s'] / z['denoise_s']:.2f}x)" if alt and s != "gold" else ""
                ps = f", {z['psnr_gold']:.1f}/{z['psnr_gold_grob']:.1f} dB" if "psnr_gold" in z else ""
                teile.append(f"{g}: {z['denoise_s']:.1f} s{fak}, {z['tflops_eff']:.1f} TF, {z['spitze_gb']:.1f} GB{ps}")
            print(f"{s:10s} | " + " | ".join(teile))
    fehler = [z for z in zeilen if "fehler" in z and (z["motiv"], z["groesse"], z["stufe"]) not in werte]  # nachgeholt
    if fehler:
        print("\nFehler:", [(z["motiv"], z["groesse"], z["stufe"], z["fehler"]) for z in fehler])
    ziel = os.path.join(os.path.dirname(API), "docs", "results", "flux3_gesamt.jsonl")
    with open(ziel, "w", encoding="utf-8") as f:
        for z in zeilen:
            f.write(json.dumps(z, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
