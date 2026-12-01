"""Kleiner Testclient fuer den flux-train API-Server.
Aufruf: python test_api.py <test> [server]
  status   - Status und LoRA-Liste
  lauf     - Lauf-Sheet (Text-zu-Bild) mit dem S32-512-Checkpoint, Seed 11, 512 px
  aktion   - Aktions-Sheet: Referenzbild (letztes Lauf-Bild) + APG_Actionsheet_v1__APG_Actionsheet_v1_000000500, 1024 px
  gleich   - Reproduzierbarkeit: lauf zweimal, Pixelvergleich
"""
import base64
import io
import json
import os
import sys
import time

import requests
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
HOST = sys.argv[2] if len(sys.argv) > 2 else f"http://127.0.0.1:{CFG['port']}"
S = requests.Session()
S.headers["Authorization"] = f"Bearer {CFG['api_key']}"
AUS = os.path.join(API, "test_output")
os.makedirs(AUS, exist_ok=True)

LAUF = ("A pixel art spritesheet of an old wizard with a long white beard and a purple robe on a solid magenta background. "
        "The spritesheet is a 3 by 3 grid of three rows of three frames - first row is 3 walking frames facing down, "
        "second row is 3 walking frames facing right, third row is 3 walking frames back view facing up.")
AKTION = ("Turn this walking spritesheet into a 3 by 3 action spritesheet of the same character facing right on a solid magenta "
          "background - first row is 3 attack frames swinging a staff, second row is getting hit, blocking and evading, "
          "third row is casting a spell, cheering and lying defeated.")


def erzeuge(body, name):
    t0 = time.time()
    r = S.post(f"{HOST}/api/inference/images/generate", json=body, timeout=1800)
    if r.status_code != 200:
        print("FEHLER", r.status_code, r.text[:500])
        sys.exit(1)
    pfade = []
    for i, b in enumerate(r.json()["images"]):
        png = S.get(HOST + b["url"], timeout=60).content
        p = os.path.join(AUS, f"{name}_{i}.png")
        with open(p, "wb") as f:
            f.write(png)
        meta = json.loads(Image.open(io.BytesIO(png)).text["unsloth"])
        print(f"{name}_{i}: {time.time() - t0:.0f} s, Seed {b['seed']}, Zeiten {meta['timings']}")
        pfade.append(p)
    return pfade


test = sys.argv[1] if len(sys.argv) > 1 else "status"
if test == "status":
    print(json.dumps(S.get(f"{HOST}/api/inference/images/status").json(), indent=1))
    for l in S.get(f"{HOST}/api/models/diffusion-loras").json()["loras"]:
        print(f"  {l['id']:70s} {l['format']:9s} r{l['lora_rank']} steps {l.get('steps')} {l['size_bytes'] / 2**20:.0f} MB")
elif test in ("lauf", "gleich"):
    body = {"prompt": LAUF, "seed": 11, "width": 512, "height": 512, "steps": 20, "guidance": 5.0,
            "loras": [{"id": "train_walk3x3dru_v5test_z35_deosz_S32_512__checkpoint-1700", "weight": 1.0}]}
    a = erzeuge(body, "lauf")[0]
    if test == "gleich":
        b = erzeuge(body, "lauf_wdh")[0]
        x, y = Image.open(a).tobytes(), Image.open(b).tobytes()
        print("Pixelgleich:", x == y)
elif test == "aktion":
    ref = sys.argv[3] if len(sys.argv) > 3 else os.path.join(AUS, "lauf1024_0.png")
    if not os.path.exists(ref):
        body = {"prompt": LAUF, "seed": 11, "width": 1024, "height": 1024, "steps": 20, "guidance": 5.0,
                "loras": [{"id": "train_walk3x3dru_v4ext2_deosz_XL64_1024__checkpoint-900", "weight": 1.0}]}
        ref = erzeuge(body, "lauf1024")[0]
    with open(ref, "rb") as f:
        init = "data:image/png;base64," + base64.b64encode(f.read()).decode()
    body = {"prompt": AKTION, "seed": 11, "width": 1024, "height": 1024, "steps": 20, "guidance": 5.0,
            "loras": [{"id": "APG_Actionsheet_v1__APG_Actionsheet_v1_000000500", "weight": 1.0}], "init_image": init}
    erzeuge(body, "aktion")
