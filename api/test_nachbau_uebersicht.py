r"""Uebersichtsseiten zum Nachbau der distilled 2k-Sheets (02.12.2026, test_nachbau_xl64.py):
je Zeile RTX Pro 6000 (Unsloth) | MI50 v4ext | MI50 v4ext2 (Endstand, 3000 Schritte), je 512 px,
darunter PSNR zur RTX. 4 Zeilen je Seite. Ergebnis: test_output\xl64_nachbau\uebersicht_NN.png
Aufruf: python test_nachbau_uebersicht.py [tag1] [tag2]"""
import glob
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

API = os.path.dirname(os.path.abspath(__file__))
QUELLE = r"D:\xl64_output\xl64_output"
AUS = os.path.join(API, "test_output", "xl64_nachbau")
TAGS = sys.argv[1:3] if len(sys.argv) >= 3 else ["v4ext", "v4ext2"]
K, ZEILEN = 512, 4


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def grob(bild):
    """auf 64x64 verkleinert (Layout und Farbflaechen; Pixelversatz an Kanten faellt weg)"""
    return np.asarray(bild.convert("RGB").resize((64, 64), Image.BOX), dtype=np.float64)


eintraege = []
for p in sorted(glob.glob(os.path.join(AUS, f"*_{TAGS[0]}.png"))):
    bid = os.path.basename(p)[: -len(f"_{TAGS[0]}.png")]
    ref = os.path.join(QUELLE, bid + ".png")
    if os.path.exists(ref):
        eintraege.append((bid, ref, [os.path.join(AUS, f"{bid}_{t}.png") for t in TAGS]))
seiten = []
for s in range(0, len(eintraege), ZEILEN):
    teil = eintraege[s:s + ZEILEN]
    seite = Image.new("RGB", (3 * K + 2 * 8, len(teil) * (K + 26)), "white")
    zeichne = ImageDraw.Draw(seite)
    for z, (bid, ref, pfade) in enumerate(teil):
        r = np.asarray(Image.open(ref).convert("RGB"), dtype=np.float64)
        rg = grob(Image.open(ref))
        y = z * (K + 26)
        seite.paste(Image.open(ref).convert("RGB").resize((K, K), Image.LANCZOS), (0, y))
        zeichne.text((4, y + K + 6), f"RTX {bid[:8]}", fill="black")
        for i, (t, p) in enumerate(zip(TAGS, pfade)):
            x = (i + 1) * (K + 8)
            if os.path.exists(p):
                b = Image.open(p).convert("RGB")
                seite.paste(b.resize((K, K), Image.LANCZOS), (x, y))
                zeichne.text((x + 4, y + K + 6), f"MI50 {t}: {psnr(np.asarray(b, dtype=np.float64), r):.1f} dB, "
                             f"grob {psnr(grob(b), rg):.1f} dB zur RTX", fill="black")
            else:
                zeichne.text((x + 4, y + K // 2), f"{t}: noch nicht gerechnet", fill="black")
    pfad = os.path.join(AUS, f"uebersicht_{TAGS[0]}_{TAGS[1]}_{len(seiten) + 1:02d}.png")
    seite.save(pfad)
    seiten.append(pfad)
print(f"{len(eintraege)} Sheets, {len(seiten)} Seiten:", *seiten, sep="\n")
