"""Praezisions-Gegenprobe aus der APG-Uebergabe: je Adapterart dasselbe Bild in mixed und in fp32.
Aufruf (venv-zluda-Python):
  python test_praezision.py erzeuge      Bilder mit der Praezision erzeugen, auf die der Server gerade eingestellt ist
  python test_praezision.py vergleich    mixed gegen fp32 vergleichen (Zahlen + Vergleichsbilder)
Ergebnisse: test_output\\praezision\\"""
import base64
import io
import json
import os
import sys
import time

import numpy as np
import requests
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
HOST = f"http://127.0.0.1:{CFG['port']}"
S = requests.Session()
S.headers["Authorization"] = f"Bearer {CFG['api_key']}"
AUS = os.path.join(API, "test_output", "praezision")
os.makedirs(AUS, exist_ok=True)

LAUF = ("A pixel art spritesheet of an old wizard with a long white beard and a purple robe on a solid magenta background. "
        "The spritesheet is a 3 by 3 grid of three rows of three frames - first row is 3 walking frames facing down, "
        "second row is 3 walking frames facing right, third row is 3 walking frames back view facing up.")
AKTION = ("Turn this walking spritesheet into a 3 by 3 action spritesheet of the same character facing right on a solid magenta "
          "background - first row is 3 attack frames swinging a staff, second row is getting hit, blocking and evading, "
          "third row is casting a spell, cheering and lying defeated.")
REF = os.path.join(API, "test_output", "lauf1024_0.png")  # Lauf-Sheet 1024 px aus test_api.py (gleiches Bild fuer beide Laeufe)

FAELLE = [  # name, lora, groesse, seed, mit Referenz
    ("lauf_S32_512_s11", "train_walk3x3dru_v5test_z35_deosz_S32_512__checkpoint-1700", 512, 11, False),
    ("lauf_S32_512_s22", "train_walk3x3dru_v5test_z35_deosz_S32_512__checkpoint-1700", 512, 22, False),
    ("lauf_XL64_1024_s11", "train_walk3x3dru_v4ext2_deosz_XL64_1024__checkpoint-900", 1024, 11, False),
    ("aktion_v1-500_s11", "APG_Actionsheet_v1__APG_Actionsheet_v1_000000500", 1024, 11, True),
    ("aktion_v1-500_s22", "APG_Actionsheet_v1__APG_Actionsheet_v1_000000500", 1024, 22, True),
]


def erzeuge():
    st = S.get(f"{HOST}/api/inference/images/status").json()
    praez = st["precision"]
    print(f"Server: {st['device']}, Praezision {praez}")
    with open(REF, "rb") as f:
        ref = "data:image/png;base64," + base64.b64encode(f.read()).decode()
    items = []
    for name, lora, groesse, seed, mit_ref in FAELLE:
        b = {"prompt": AKTION if mit_ref else LAUF, "seed": seed, "width": groesse, "height": groesse, "steps": 20,
             "guidance": 5.0, "loras": [{"id": lora, "weight": 1.0}]}
        if mit_ref:
            b["init_image"] = ref
        items.append(b)
    t0 = time.time()
    job = S.post(f"{HOST}/api/jobs", json={"name": f"praezision_{praez}", "items": items}).json()
    print(f"Job {job['job_id']}: {job['total']} Bilder")
    while True:
        j = S.get(f"{HOST}/api/jobs/{job['job_id']}").json()
        if j["status"] not in ("queued", "running"):
            break
        print(f"  {time.time() - t0:5.0f} s  {j['counts']}", flush=True)
        time.sleep(30)
    for (name, *_), t in zip(FAELLE, j["tasks"]):
        if t["status"] != "done":
            print(f"FEHLER {name}: {t['status']} {t['error']}")
            continue
        png = S.get(HOST + t["image"]["url"]).content
        meta = json.loads(Image.open(io.BytesIO(png)).text["unsloth"])
        with open(os.path.join(AUS, f"{praez}_{name}.png"), "wb") as f:
            f.write(png)
        print(f"{name}: {meta['precision']}, {meta['duration_s']:.0f} s, Karte {meta['gpu_worker']}")
    print(f"fertig nach {time.time() - t0:.0f} s")


def vergleich():
    zeilen = ["Praezisions-Gegenprobe mixed gegen fp32 (gleiche Seeds und Einstellungen, 20 Steps, Guidance 5)", "",
              f"{'Fall':22s} {'PSNR dB':>8s} {'mittl. Abw.':>11s} {'Pixel >32':>10s} {'max':>5s}"]
    for name, *_ in FAELLE:
        a, b = (os.path.join(AUS, f"{p}_{name}.png") for p in ("mixed", "fp32"))
        if not (os.path.exists(a) and os.path.exists(b)):
            zeilen.append(f"{name:22s} fehlt")
            continue
        x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
        y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
        d = np.abs(x - y)
        mse = (d ** 2).mean()
        psnr = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
        anteil = (d.max(axis=2) > 32).mean() * 100
        zeilen.append(f"{name:22s} {psnr:8.1f} {d.mean():11.2f} {anteil:9.2f}% {d.max():5.0f}")
        # Vergleichsbild: mixed | fp32 | Differenz (x4 verstaerkt)
        diff = np.clip(d.max(axis=2) * 4, 0, 255).astype(np.uint8)
        w, h = Image.open(a).size
        m = Image.new("RGB", (w * 3, h), (40, 40, 40))
        m.paste(Image.open(a).convert("RGB"), (0, 0))
        m.paste(Image.open(b).convert("RGB"), (w, 0))
        m.paste(Image.fromarray(diff).convert("RGB"), (w * 2, 0))
        m.save(os.path.join(AUS, f"vergleich_{name}.png"))
    text = "\n".join(zeilen)
    print(text)
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


{"erzeuge": erzeuge, "vergleich": vergleich}[sys.argv[1] if len(sys.argv) > 1 else "erzeuge"]()
