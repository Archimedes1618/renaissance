"""Zwei-GPU-Test: 4 Bilder (Seeds 11, 11, 22, 22) in einem Aufruf -> laufen parallel auf beiden Workern.
Prueft Durchsatz und ob beide Karten bei gleichem Seed pixelgleiche Bilder liefern."""
import io
import json
import os
import time

import requests
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
HOST = f"http://127.0.0.1:{CFG['port']}"
S = requests.Session()
S.headers["Authorization"] = f"Bearer {CFG['api_key']}"
LAUF = ("A pixel art spritesheet of an old wizard with a long white beard and a purple robe on a solid magenta background. "
        "The spritesheet is a 3 by 3 grid of three rows of three frames - first row is 3 walking frames facing down, "
        "second row is 3 walking frames facing right, third row is 3 walking frames back view facing up.")
body = {"prompt": LAUF, "seeds": [11, 11, 22, 22], "width": 512, "height": 512, "steps": 20, "guidance": 5.0,
        "loras": [{"id": "train_walk3x3dru_v5test_z35_deosz_S32_512__checkpoint-1700", "weight": 1.0}]}
t0 = time.time()
r = S.post(f"{HOST}/api/inference/images/generate", json=body, timeout=1800)
r.raise_for_status()
dauer = time.time() - t0
bilder = []
for b in r.json()["images"]:
    png = S.get(HOST + b["url"]).content
    meta = json.loads(Image.open(io.BytesIO(png)).text["unsloth"])
    bilder.append((b["seed"], meta["gpu_worker"], Image.open(io.BytesIO(png)).tobytes()))
    print(f"Seed {b['seed']}: Worker {meta['gpu_worker']}, {meta['timings']}")
print(f"4 Bilder in {dauer:.0f} s ({dauer / 4:.1f} s je Bild)")
ref = Image.open(os.path.join(API, "test_output", "lauf_0.png")).tobytes()  # Seed 11 von Worker 0 (frueherer Lauf)
for seed in (11, 22):
    paar = [x for x in bilder if x[0] == seed]
    print(f"Seed {seed}: Worker {[p[1] for p in paar]} pixelgleich: {paar[0][2] == paar[1][2]}")
print("Seed 11 gleich dem frueheren Lauf:", all(x[2] == ref for x in bilder if x[0] == 11))
