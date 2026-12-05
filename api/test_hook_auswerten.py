r"""Auswertung LoRA-Hook neu gegen alt (05.12.2026, Plan Ansatz 1): Bilder mit dem neuen Hook
(test_output\hook_neu\sqreihe, test_referenz.py mit FT_AUS) gegen die Bilder der sqgross-Reihe mit dem alten Hook
und gegen Gold (beide nur gelesen aus C:\flux-train\api\test_output\referenz\sqreihe).
Je Bild: Rauschabstand neu<->alt und Abstand zu Gold alt/neu (voll und grob 64x64).
Aufruf: python test_hook_auswerten.py   Ergebnis: test_output\hook_neu\ergebnis.txt"""
import glob
import os
import statistics

import numpy as np
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
ORDNER = os.environ.get("FT_ORDNER", "hook_neu")  # z. B. hook_merge
NEU = os.path.join(API, "test_output", ORDNER, "sqreihe")
ALT = r"C:\flux-train\api\test_output\referenz\sqreihe"
# FT_ALT: Ordner der Vergleichsbilder (z. B. test_output\qk_rope\sqreihe); Gold kommt immer aus der Referenz
GOLD = ALT
ALT = os.environ.get("FT_ALT") or ALT
NAMEN = {"hd": "hd", "quality": "quality", "v7_w8a8": "speed", "v7_voll": "superspeed"}


def rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 99.0 if m == 0 else float(10 * np.log10(255.0 ** 2 / m))


def grob(a):
    h, w = a.shape[0] // 64, a.shape[1] // 64
    return a[:h * 64, :w * 64].reshape(64, h, 64, w, 3).mean(axis=(1, 3))


def main():
    zeilen = []
    werte = {}
    for p in sorted(glob.glob(os.path.join(NEU, "*.png"))):
        datei = os.path.basename(p)
        stufe = next((s for s in NAMEN if datei.endswith(f"_{s}.png")), None)
        if stufe is None or (os.environ.get("FT_GROESSE") and f"_{os.environ['FT_GROESSE']}_" not in datei):
            continue
        basis = datei[: -len(f"_{stufe}.png")]
        alt, gold = os.path.join(ALT, datei), os.path.join(GOLD, f"{basis}_gold.png")
        if not os.path.exists(alt):  # 2048 px: sqgross rechnete ueber test_referenz_tausch.py (ohne SmoothQuant gleich)
            alt = os.path.join(ALT, f"{basis}_{stufe}_tausch_stueck.png")
        if not (os.path.exists(alt) and os.path.exists(gold)):
            continue
        n, a, g = rgb(p), rgb(alt), rgb(gold)
        w = {"neu_alt": psnr(n, a), "gold_alt": psnr(a, g), "gold_neu": psnr(n, g),
             "grob_gold_alt": psnr(grob(a), grob(g)), "grob_gold_neu": psnr(grob(n), grob(g)),
             "pixelgleich": bool(np.array_equal(n, a))}
        werte.setdefault(stufe, []).append(w)
        zeilen.append(f"{basis:28s} {NAMEN[stufe]:10s} neu<->alt {w['neu_alt']:5.1f} dB | Gold: alt {w['gold_alt']:5.1f} "
                      f"neu {w['gold_neu']:5.1f} (Diff {w['gold_neu'] - w['gold_alt']:+5.1f}) | grob alt "
                      f"{w['grob_gold_alt']:5.1f} neu {w['grob_gold_neu']:5.1f}{' PIXELGLEICH' if w['pixelgleich'] else ''}")
    zeilen.append("\nMedian je Stufe:")
    for stufe, liste in werte.items():
        med = {k: statistics.median(x[k] for x in liste) for k in ("neu_alt", "gold_alt", "gold_neu",
                                                                     "grob_gold_alt", "grob_gold_neu")}
        diff = [x["gold_neu"] - x["gold_alt"] for x in liste]
        rng = np.random.default_rng(0)  # 95-%-Bootstrap-Intervall des Medians (wie test_sqgross_auswerten.py)
        boot = np.median(rng.choice(np.array(diff), size=(10000, len(diff)), replace=True), axis=1)
        ki = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
        zeilen.append(f"  {NAMEN[stufe]:10s} ({len(liste)} Bilder): neu<->alt {med['neu_alt']:5.1f} dB, Gold alt "
                      f"{med['gold_alt']:5.1f} / neu {med['gold_neu']:5.1f} dB (Diff Median {statistics.median(diff):+5.2f} "
                      f"[{ki[0]:+.2f}; {ki[1]:+.2f}], "
                      f"Mittel {statistics.mean(diff):+5.2f}, besser {sum(d > 0 for d in diff)}/{len(diff)}), grob "
                      f"{med['grob_gold_alt']:5.1f} / {med['grob_gold_neu']:5.1f}")
    text = "\n".join(zeilen)
    print(text)
    endung = f"_{os.environ['FT_GROESSE']}" if os.environ.get("FT_GROESSE") else ""
    with open(os.path.join(API, "test_output", ORDNER, f"ergebnis{endung}.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
