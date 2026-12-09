r"""Titelbild fuer die README (08.12.2026): FLUX 3 Image Klein, Fotomotiv "Fischer", 1024 px, vier Stufen
nebeneinander mit englischer Beschriftung und Entrauschzeit (eine MI60, 16 Schritte; Werte aus
docs\flux3_klein_messung.md bzw. den Rohwerten von api\test_flux3.py).

Aufruf: venv-zluda\Scripts\python.exe scripts\readme_titelbild.py <ordner mit f3_fischer_1024_*.png>
Ergebnis: docs\results\readme_flux3_stages.jpg
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

QUELLE = sys.argv[1]
ZIEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results",
                    "readme_flux3_stages.jpg")
PANELE = [  # Datei-Stufe, Titel, Zeile 2
    ("gold", "Gold (full fp32)", "99.7 s  ·  reference"),
    ("alt", "Baseline", "59.2 s"),
    ("hd", "hd", "51.6 s  ·  1.15× faster"),
    ("superspeed", "superspeed", "23.9 s  ·  2.5× faster"),  # mit Hadamard-Rotation (09.12.2026; vorher 23,7 s)
]
B = 640          # Kantenlaenge je Bild
RAND = 12        # Abstand zwischen den Bildern
BAND = 84        # Beschriftung unter den Bildern
INK, INK2, HG = (31, 31, 31), (95, 95, 95), (255, 255, 255)

f1 = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 30)
f2 = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 24)
breite = len(PANELE) * B + (len(PANELE) - 1) * RAND
bild = Image.new("RGB", (breite, B + BAND), HG)
d = ImageDraw.Draw(bild)
for i, (stufe, titel, zeile2) in enumerate(PANELE):
    x = i * (B + RAND)
    im = Image.open(os.path.join(QUELLE, f"f3_fischer_1024_{stufe}.png")).convert("RGB")
    bild.paste(im.resize((B, B), Image.LANCZOS), (x, 0))
    d.text((x + 4, B + 10), titel, font=f1, fill=INK)
    d.text((x + 4, B + 48), zeile2, font=f2, fill=INK2)
bild.save(ZIEL, quality=88, optimize=True, progressive=True)
print(ZIEL, bild.size, os.path.getsize(ZIEL) // 1024, "KB")
