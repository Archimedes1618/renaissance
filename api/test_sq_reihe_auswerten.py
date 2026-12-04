r"""Auswertung der SmoothQuant-Reihe (test_referenz.py, Satz sqreihe, 03.12.2026): je Motiv und Groesse Rauschabstand
zu Gold fuer speed/v7_w8a8 und superspeed/v7_voll; Differenz = Gewinn durch SmoothQuant (positiv = naeher an Gold).
Aufruf: python test_sq_reihe_auswerten.py   Ergebnis: test_output\referenz\sqreihe_ergebnis.txt"""
import os
import statistics
import sys

import numpy as np
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
REF = os.path.join(API, "test_output", "referenz", "sqreihe")
# Motive/Groessen wie in test_referenz.py (ohne torch zu importieren)
quelle = open(os.path.join(API, "test_referenz.py"), encoding="utf-8").read()
MOTIVE = [z.split('("')[1].split('"')[0] for z in quelle.split("SQ_MOTIVE = OrderedDict([")[1].split("])")[0].splitlines()
          if z.strip().startswith('("')]
ART = {m: ("sheet" if f'("{m}", ("sheet"' in quelle else "foto") for m in MOTIVE}
GROESSEN = [1024, 1536]
PAARE = [("speed", "v7_w8a8"), ("superspeed", "v7_voll")]


def rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def grob(a):
    h, w = a.shape[0] // 64, a.shape[1] // 64
    return a[:h * 64, :w * 64].reshape(64, h, 64, w, 3).mean(axis=(1, 3))


def main():
    zeilen = ["SmoothQuant-Reihe: Rauschabstand zu Gold [dB] (voll / grob 64x64); Gewinn = mit SQ minus ohne SQ", ""]
    gewinn = {}
    for g in GROESSEN:
        zeilen.append(f"{g} px")
        zeilen.append(f"{'Motiv':<11} {'Art':<5} {'v7_w8a8':>12} {'speed':>12} {'Gewinn':>13} | {'v7_voll':>12} "
                      f"{'superspeed':>12} {'Gewinn':>13}")
        for m in MOTIVE:
            pfad = lambda s: os.path.join(REF, f"sq_{m}_{g}_{s}.png")  # noqa: E731
            if not os.path.exists(pfad("gold")):
                continue
            gold = rgb(pfad("gold"))
            gg = grob(gold)
            teile = []
            for mit, ohne in PAARE:
                if not (os.path.exists(pfad(mit)) and os.path.exists(pfad(ohne))):
                    teile.append(f"{'-':>12} {'-':>12} {'-':>13}")
                    continue
                a, b = rgb(pfad(ohne)), rgb(pfad(mit))
                po, pm = psnr(a, gold), psnr(b, gold)
                go, gm = psnr(grob(a), gg), psnr(grob(b), gg)
                gewinn.setdefault((g, mit, "voll"), []).append((m, pm - po))
                gewinn.setdefault((g, mit, "grob"), []).append((m, gm - go))
                teile.append(f"{po:5.1f}/{go:5.1f}  {pm:5.1f}/{gm:5.1f}  {pm - po:+5.1f}/{gm - go:+5.1f}")
            zeilen.append(f"{m:<11} {ART[m]:<5} " + " | ".join(teile))
        zeilen.append("")
    zeilen.append("Zusammenfassung Gewinn durch SmoothQuant [dB] (Mittel, Median, Min, Max, positiv/gesamt)")
    for (g, mit, art), werte in sorted(gewinn.items()):
        for gruppe in ("alle", "sheet", "foto"):
            w = [x for m, x in werte if gruppe == "alle" or ART[m] == gruppe]
            if not w:
                continue
            zeilen.append(f"  {g} px {mit:<10} {art:<4} {gruppe:<5}: {statistics.mean(w):+5.2f}  {statistics.median(w):+5.2f}  "
                          f"{min(w):+5.1f}  {max(w):+5.1f}  {sum(x > 0 for x in w)}/{len(w)}")
    text = "\n".join(zeilen) + "\n"
    print(text)
    with open(os.path.join(API, "test_output", "referenz", "sqreihe_ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
