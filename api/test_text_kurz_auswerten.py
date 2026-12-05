r"""Auswertung Text kuerzen (05.12.2026, Plan Ansatz 5): Bilder mit FT_TEXT_KURZ=1 (test_referenz.py, FT_VARIANTE=kurz,
FT_AUS=test_output\text_kurz) gegen Gold und die ungekuerzten Bilder der sqgross-Reihe (nur gelesen aus
C:\flux-train\api\test_output\referenz\sqreihe).
Je Bild <basis>_<stufe>_kurz.png:
  gold:   Abstand gold_kurz <-> gold (Modelleffekt der Kuerzung, ohne Quantisierung)
  Stufen: Abstand zu Gold gekuerzt gegen ungekuerzt (gepaart, Diff = kurz - voll), dazu kurz <-> voll und, falls da,
          Abstand zu gold_kurz (nur Quantisierung).
Voll und grob (64x64). FT_GROESSE filtert. Ergebnis: test_output\text_kurz\ergebnis[_<groesse>].txt, Bogen bogen_gold.png"""
import glob
import os
import statistics

import numpy as np
from PIL import Image

from test_hook_auswerten import grob, psnr, rgb

API = os.path.dirname(os.path.abspath(__file__))
ORDNER = os.path.join(API, "test_output", os.environ.get("FT_ORDNER", "text_kurz"))
NEU = os.path.join(ORDNER, "sqreihe")
SUFFIX = os.environ.get("FT_SUFFIX", "kurz")  # Bildendung = FT_VARIANTE des Laufs, z. B. kurz256
ALT = r"C:\flux-train\api\test_output\referenz\sqreihe"
NAMEN = {"gold": "gold", "hd": "hd", "quality": "quality", "v7_w8a8": "speed", "v7_voll": "superspeed",
         "speed": "speed", "superspeed": "superspeed"}


def ki(werte):
    rng = np.random.default_rng(0)  # 95-%-Bootstrap-Intervall des Medians
    boot = np.median(rng.choice(np.array(werte), size=(10000, len(werte)), replace=True), axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def bogen(paare, pfad, kante=256):
    """Je Zeile: Gold | Gold gekuerzt (verkleinert), fuer den Blick auf Layout und Stil."""
    if not paare:
        return
    bild = Image.new("RGB", (2 * kante, kante * len(paare)), "white")
    for i, (a, b) in enumerate(paare):
        for j, p in enumerate((a, b)):
            bild.paste(Image.open(p).convert("RGB").resize((kante, kante), Image.LANCZOS), (j * kante, i * kante))
    bild.save(pfad)


def main():
    groesse = os.environ.get("FT_GROESSE")
    zeilen, werte, paare = [], {}, []
    for p in sorted(glob.glob(os.path.join(NEU, f"*_{SUFFIX}.png"))):
        datei = os.path.basename(p)[: -len(f"_{SUFFIX}.png")]
        stufe = next((s for s in NAMEN if datei.endswith(f"_{s}")), None)
        if stufe is None or (groesse and f"_{groesse}_" not in datei + "_"):
            continue
        basis = datei[: -len(f"_{stufe}")]
        gold = os.path.join(ALT, f"{basis}_gold.png")
        if not os.path.exists(gold):
            continue
        n, g = rgb(p), rgb(gold)
        w = {"gold_kurz": psnr(n, g), "grob_kurz": psnr(grob(n), grob(g))}
        if stufe == "gold":
            paare.append((gold, p))
            zeilen.append(f"{basis:28s} gold       kurz<->gold {w['gold_kurz']:5.1f} dB, grob {w['grob_kurz']:5.1f} dB")
        else:
            voll = os.path.join(ALT, f"{basis}_{stufe}.png")
            if not os.path.exists(voll):
                continue
            v = rgb(voll)
            w.update({"gold_voll": psnr(v, g), "grob_voll": psnr(grob(v), grob(g)), "kurz_voll": psnr(n, v)})
            gk = os.path.join(NEU, f"{basis}_gold_{SUFFIX}.png")
            if os.path.exists(gk):
                w["goldkurz"] = psnr(n, rgb(gk))
            zeilen.append(f"{basis:28s} {NAMEN[stufe]:10s} Gold: voll {w['gold_voll']:5.1f} kurz {w['gold_kurz']:5.1f} "
                          f"(Diff {w['gold_kurz'] - w['gold_voll']:+5.1f}) | grob voll {w['grob_voll']:5.1f} kurz "
                          f"{w['grob_kurz']:5.1f} | kurz<->voll {w['kurz_voll']:5.1f}"
                          + (f" | zu gold_kurz {w['goldkurz']:5.1f}" if "goldkurz" in w else ""))
        werte.setdefault(stufe, []).append(w)
    zeilen.append("\nMedian je Stufe:")
    for stufe, liste in werte.items():
        if stufe == "gold":
            x = [w["gold_kurz"] for w in liste]
            y = [w["grob_kurz"] for w in liste]
            zeilen.append(f"  gold       ({len(liste)} Bilder): kurz<->gold Median {statistics.median(x):5.1f} dB "
                          f"(min {min(x):5.1f}, max {max(x):5.1f}), grob {statistics.median(y):5.1f} dB "
                          f"(min {min(y):5.1f}); >= 35 dB: {sum(v >= 35 for v in x)}/{len(x)}")
            continue
        diff = [w["gold_kurz"] - w["gold_voll"] for w in liste]
        dgrob = [w["grob_kurz"] - w["grob_voll"] for w in liste]
        k, kg = ki(diff), ki(dgrob)
        gk = [w["goldkurz"] for w in liste if "goldkurz" in w]
        zeilen.append(f"  {NAMEN[stufe]:10s} ({len(liste)} Bilder): Gold voll {statistics.median(w['gold_voll'] for w in liste):5.1f}"
                      f" / kurz {statistics.median(w['gold_kurz'] for w in liste):5.1f} dB, Diff Median "
                      f"{statistics.median(diff):+5.2f} [{k[0]:+.2f}; {k[1]:+.2f}], besser {sum(d > 0 for d in diff)}/"
                      f"{len(diff)}; grob Diff {statistics.median(dgrob):+5.2f} [{kg[0]:+.2f}; {kg[1]:+.2f}]; kurz<->voll "
                      f"{statistics.median(w['kurz_voll'] for w in liste):5.1f} dB"
                      + (f"; zu gold_kurz {statistics.median(gk):5.1f} dB" if gk else ""))
        # Quantisierungsabstand je Stufe zum eigenen Gold: (Stufe N <-> Gold N) - (Stufe 512 <-> Gold 512), gepaart
        eigen = [w["goldkurz"] - w["gold_voll"] for w in liste if "goldkurz" in w]
        if eigen:
            ke = ki(eigen)
            zeilen.append(f"  {'':10s} zum eigenen Gold: {SUFFIX} {statistics.median(gk):5.1f} dB gegen 512 "
                          f"{statistics.median(w['gold_voll'] for w in liste if 'goldkurz' in w):5.1f} dB, Diff Median "
                          f"{statistics.median(eigen):+5.2f} [{ke[0]:+.2f}; {ke[1]:+.2f}], besser "
                          f"{sum(d > 0 for d in eigen)}/{len(eigen)}")
    text = "\n".join(zeilen)
    print(text)
    endung = (f"_{SUFFIX}" if SUFFIX != "kurz" else "") + (f"_{groesse}" if groesse else "")
    with open(os.path.join(ORDNER, f"ergebnis{endung}.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    bogen(paare, os.path.join(ORDNER, f"bogen_gold{endung}.png"))


if __name__ == "__main__":
    main()
