r"""Englische Diagramme fuer die README (08.12.2026). Schreibt SVG/HTML nach docs\results und rendert PNG ueber
Edge headless (kein matplotlib noetig).

  readme_speedup.png  Beschleunigung superspeed gegen den Ausgangsstand je Modell (eine MI60, nur Entrauschen)
  readme_stages.png   FLUX.2 klein base 4B, 2048 px: Entrauschzeit je Stufe

Werte: docs\zusammenfassung_presets.md, docs\klein9b_messung.md, docs\flux3_klein_messung.md, docs\wan5b_messung.md.
Aufruf: python scripts\readme_diagramme.py
"""
import os
import subprocess

HIER = os.path.dirname(os.path.abspath(__file__))
ZIEL = os.path.join(os.path.dirname(HIER), "docs", "results")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

BLUE, GRAY = "#3a7fc1", "#a3a3a3"
INK, INK2, MUTED, GRID, SURF = "#1f1f1f", "#555555", "#8a8a8a", "#e6e6e6", "#ffffff"
FONT = "Segoe UI, Helvetica, Arial, sans-serif"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.o = w, h, []

    def text(self, x, y, s, size=13, color=INK, anchor="start", weight="normal"):
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                      f'font-weight="{weight}">{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                      f'stroke-width="{width}"{da}/>')

    def bar(self, x, y, w, h, color):
        # waagerechter Balken, Grundlinie links eckig, Datenende rechts mit 4 px Rundung
        r = min(4, h / 2, w)
        self.o.append(f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
                      f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" '
                      f'fill="{color}"/>')

    def schreibe(self, name):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}"><rect width="{self.w}" height="{self.h}" '
               f'fill="{SURF}"/>' + "".join(self.o) + "</svg>")
        html = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>" + name + "</title><style>html,body"
                "{margin:0;padding:0;background:#fff}</style></head><body>" + svg + "</body></html>")
        pfad_html = os.path.join(ZIEL, name + ".html")
        with open(pfad_html, "w", encoding="utf-8") as fh:
            fh.write(html)
        png = os.path.join(ZIEL, name + ".png")
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size={self.w},{self.h}", f"--screenshot={png}",
                        "file:///" + pfad_html.replace("\\", "/")], check=True, capture_output=True)
        os.remove(pfad_html)
        print(png, os.path.getsize(png) // 1024, "KB")


# --- 1. Beschleunigung je Modell --------------------------------------------------------------------------------
ZEILEN = [  # Modell, Fall, Ausgangsstand s, superspeed s
    ("FLUX.2 klein base 4B + LoRA", "image 2048 px, 20 steps, CFG", 813.5, 325.9),
    ("FLUX.2 klein 4B distilled", "image 2048 px, 8 steps", 162.5, 66.1),
    ("FLUX.2 klein 9B distilled", "image 2048 px, 8 steps", 397.3, 142.7),
    ("FLUX 3 Image Klein", "image 2048 px, 16 steps", 415.5, 167.2),
    ("Wan 2.2 TI2V-5B", "video 720p, 33 frames, 50 steps, CFG", 799.0, 355.0),
    ("Wan 2.2 TI2V-5B, two cards", "same clip, CFG split across both cards", 799.0, 180.0),
    # LongCat: Ausgangsstand passt nur je Block auf die Karte -> je Schritt = Block x 48 (docs\longcat_avatar_messung.md);
    # zwei Karten = superspeed-Hochrechnung / gemessenem Context-Parallel-Faktor 1,83
    ("LongCat-Video-Avatar 1.6 *", "talking video 736×544, per step", 275.8, 112.4),
    ("LongCat-Video-Avatar 1.6, two cards *", "context parallel across both cards", 275.8, 112.4 / 1.83),
]
W, ZH = 1100, 58
X0, X1 = 360, 1000
TOP = 118
s = Svg(W, TOP + ZH * len(ZEILEN) + 90)
s.text(32, 42, "Speed-up with Renaissance superspeed", 22, INK, weight="bold")
s.text(32, 68, "Denoising time of the project's starting point divided by superspeed, same model, same inputs, one "
               "AMD Instinct MI60 (gfx906) unless noted", 13, INK2)
VMAX = 5.0


def xv(v):
    return X0 + (X1 - X0) * v / VMAX


for v in range(0, 6):
    s.line(xv(v), TOP - 10, xv(v), TOP + ZH * len(ZEILEN) - 8)
    s.text(xv(v), TOP + ZH * len(ZEILEN) + 12, f"{v}×", 12, MUTED, "middle")
s.line(xv(1), TOP - 10, xv(1), TOP + ZH * len(ZEILEN) - 8, MUTED, 1.5, "4 4")
s.text(xv(1) + 6, TOP - 14, "baseline = 1×", 12, MUTED)
for i, (modell, fall, alt, neu) in enumerate(ZEILEN):
    y = TOP + i * ZH
    f = alt / neu
    s.text(32, y + 18, modell, 14.5, INK, weight="bold")
    s.text(32, y + 37, fall, 12.5, INK2)
    s.bar(X0, y + 8, xv(f) - X0, 24, BLUE)
    s.text(xv(f) + 10, y + 26, f"{f:.1f}×", 15, INK, weight="bold")
    s.text(xv(f) + 58, y + 26, f"{alt:.0f} s → {neu:.0f} s", 12.5, INK2)
s.text(32, TOP + ZH * len(ZEILEN) + 44, "Starting point (24 Nov 2026): original La Ruota flash kernel, fp16 mixed "
       "precision, no int8 paths. Text encoder and VAE not included. Details: docs/ in this repository.", 12, MUTED)
s.text(32, TOP + ZH * len(ZEILEN) + 64, "* LongCat does not fit on one card in fp16: one transformer block measured per "
       "stage, step time = block × 48 (real superspeed run: 109 s per step, 60 s on two cards).", 12, MUTED)
s.schreibe("readme_speedup")

# --- 2. Stufen FLUX.2 klein base 4B, 2048 px ---------------------------------------------------------------------
STUFEN = [
    ("baseline", "starting point, 24 Nov 2026", 813.5),
    ("hd", "flash attention v7", 587.4),
    ("hdfast", "+ fp16 weights, merged LoRA, fused kernels", 537.8),
    ("quality", "hdfast for 40 % of steps, then int8", 440.5),
    ("speed", "int8 weights and activations (W8A8)", 375.3),
    ("superspeed", "+ int8 Q·Kᵀ in attention", 325.9),
]
W, ZH = 1100, 52
X0, X1 = 400, 960
TOP = 112
s = Svg(W, TOP + ZH * len(STUFEN) + 66)
s.text(32, 42, "FLUX.2 klein base 4B at 2048 px: denoising time per image", 22, INK, weight="bold")
s.text(32, 68, "20 steps with CFG, LoRA rank 128, one AMD Instinct MI60 (gfx906); text encoder and VAE not included",
       13, INK2)
VMAX = 900.0


def xs(v):
    return X0 + (X1 - X0) * v / VMAX


for v in range(0, 901, 150):
    s.line(xs(v), TOP - 8, xs(v), TOP + ZH * len(STUFEN) - 6)
    s.text(xs(v), TOP + ZH * len(STUFEN) + 12, f"{v} s", 12, MUTED, "middle")
basis = STUFEN[0][2]
for i, (name, was, t) in enumerate(STUFEN):
    y = TOP + i * ZH
    s.text(32, y + 17, name, 14.5, INK, weight="bold")
    s.text(32, y + 35, was, 12.5, INK2)
    s.bar(X0, y + 8, xs(t) - X0, 22, GRAY if i == 0 else BLUE)
    s.text(xs(t) + 10, y + 25, f"{t:.0f} s", 14.5, INK, weight="bold")
    if i:
        s.text(xs(t) + 62, y + 25, f"{basis / t:.1f}× faster", 12.5, INK2)
s.text(32, TOP + ZH * len(STUFEN) + 42, "Distance to an all-fp32 reference: hd and hdfast match it as closely as plain "
       "fp16; quality about 30 dB; speed and superspeed 22–26 dB (same image, small details differ).", 12, MUTED)
s.schreibe("readme_stages")
