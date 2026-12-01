r"""Test der freigeschalteten Bildgroessen (30.11.2026): erzeugt ueber die laufende API je ein Bild in den genannten
Groessen (20 Schritte, Seed 11, ohne LoRA/Referenz) und speichert es mit Metadaten in test_output\groessen\.
Aufruf: python test_groessen.py 16 64 2048 1024x576  (Zahl = quadratisch, BxH = Breite x Hoehe)"""
import json
import os
import sys
import time

import requests

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
HOST = f"http://127.0.0.1:{CFG['port']}"
S = requests.Session()
S.headers["Authorization"] = f"Bearer {CFG['api_key']}"
AUS = os.path.join(API, "test_output", "groessen")
os.makedirs(AUS, exist_ok=True)
PROMPT = "pixel art sprite of a wizard in a purple robe holding a wooden staff, plain magenta background"

for arg in sys.argv[1:]:
    b, h = (int(x) for x in arg.lower().split("x")) if "x" in arg.lower() else (int(arg), int(arg))
    g = f"{b}x{h}"
    t0 = time.time()
    r = S.post(f"{HOST}/api/inference/images/generate", timeout=3600,
               json={"prompt": PROMPT, "seed": 11, "width": b, "height": h, "steps": 20, "guidance": 5.0,
                     "skip_existing": False})
    if r.status_code != 200:
        print(f"{g:>9s} px: HTTP {r.status_code} {r.text[:300]}", flush=True)
        continue
    b = r.json()["images"][0]
    png = S.get(HOST + b["url"], timeout=120).content
    pfad = os.path.join(AUS, f"g{g}.png")
    with open(pfad, "wb") as f:
        f.write(png)
    from PIL import Image
    im = Image.open(pfad)
    m = json.loads(im.text["unsloth"])
    print(f"{g:>9s} px: {im.size}, {time.time() - t0:.0f} s, Zeiten {m.get('timings')}", flush=True)
