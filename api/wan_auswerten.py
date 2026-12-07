r"""Auswertung Wan 2.2-TI2V-5B (07.12.2026): Zeiten, Faktoren gegen den Ausgangsstand, TFLOPS und Abstand zu Gold
(PSNR ueber alle Frames, ganz und grob = 64x36 je Frame) aus api\test_output\wan (api\test_wan.py). Keine GPU noetig.
Ergebnis: Ausgabe und docs\results\wan_gesamt.jsonl"""
import json
import os

import numpy as np
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get("FT_AUS") or os.path.join(API, "test_output", "wan")
STUFEN = ["alt", "hd", "quality", "speed", "superspeed"]


def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def grob(v):
    return np.stack([np.asarray(Image.fromarray(f).resize((64, 36), Image.Resampling.BOX)) for f in v])


def main():
    zeilen = []
    for name in ("ergebnisse_fp32.jsonl", "ergebnisse_mixed.jsonl"):
        p = os.path.join(D, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                zeilen += [json.loads(z) for z in f if z.strip()]
    werte = {(z["motiv"], z["frames"], z["steps"], z["stufe"]): z for z in zeilen}
    for (motiv, fr, st, stufe), z in werte.items():
        g = werte.get((motiv, fr, st, "gold"))
        if stufe != "gold" and g and os.path.exists(g["pfad"] + ".npy") and os.path.exists(z["pfad"] + ".npy"):
            a, b = np.load(z["pfad"] + ".npy"), np.load(g["pfad"] + ".npy")
            z["psnr_gold"] = round(psnr(a, b), 2)
            z["psnr_gold_grob"] = round(psnr(grob(a), grob(b)), 2)
    for motiv, fr, st in sorted({k[:3] for k in werte}):
        print(f"\n=== {motiv}, {fr} Frames, {st} Schritte (Entrauschen; Faktor gegen alt; PSNR zu Gold ganz / grob) ===")
        alt = werte.get((motiv, fr, st, "alt"))
        for s in ["gold"] + STUFEN:
            z = werte.get((motiv, fr, st, s))
            if not z:
                continue
            fak = f" ({alt['denoise_s'] / z['denoise_s']:.2f}x)" if alt and s != "gold" else ""
            ps = f", {z['psnr_gold']:.1f}/{z['psnr_gold_grob']:.1f} dB" if "psnr_gold" in z else ""
            print(f"{s:10s} | {z['denoise_s']:7.1f} s{fak:9s} {z['je_durchlauf_s']:6.2f} s/Durchlauf, "
                  f"{z['tflops_eff']:5.1f} TF, VAE {z.get('decode_s', 0):5.1f} s, DiT {z['spitze_dit_gb']:.1f} GB{ps}"
                  f"{'' if z.get('endlich', True) else ', NaN!'}")
    ziel = os.path.join(os.path.dirname(API), "docs", "results", "wan_gesamt.jsonl")
    with open(ziel, "w", encoding="utf-8") as f:
        for z in werte.values():
            f.write(json.dumps(z, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
