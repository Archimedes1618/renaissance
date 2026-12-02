r"""Nachbau der distilled 2k-Sheets ueber den Server als Auftraege (02.12.2026), schneller Pfad zum Vergleich mit dem
In-Prozess-Nachbau (test_nachbau_xl64.py: v6, ohne Turbo).
  python test_nachbau_auftraege.py einreihen [lora-id] [tag]   -> legt einen Job an (kehrt sofort zurueck)
  python test_nachbau_auftraege.py abholen [tag]               -> laedt fertige Bilder, Zeiten, Uebersicht
Standard: die Sheets, die test_nachbau_xl64.py mit dem Tag "v4ext2" schon gerechnet hat; LoRA
endst__train_walk3x3dru_v4ext2_deosz_XL64_1024; "model": "klein-4b", "flash": "v7", "turbo": "w8a8"; Tag v4ext2_v7w8a8.
Ergebnisse: test_output\xl64_nachbau\<bild-id>_<tag>.png, job_<tag>.json"""
import glob
import io
import json
import os
import subprocess
import sys

import requests
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
QUELLE = r"D:\xl64_output\xl64_output"
AUS = os.path.join(API, "test_output", "xl64_nachbau")
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
SERVER = f"http://127.0.0.1:{CFG['port']}"
H = {"Authorization": f"Bearer {CFG['api_key']}"}
befehl = sys.argv[1] if len(sys.argv) > 1 else "einreihen"


def referenzen(basis_tag="v4ext2"):
    aus = []
    for p in sorted(glob.glob(os.path.join(AUS, f"*_{basis_tag}.png"))):
        bid = os.path.basename(p)[: -len(f"_{basis_tag}.png")]
        m = json.loads(Image.open(os.path.join(QUELLE, bid + ".png")).text["unsloth"])
        aus.append((bid, m["prompt"], int(m["seed"]), int(m["steps"])))
    return aus


if befehl == "einreihen":
    lid = sys.argv[2] if len(sys.argv) > 2 else "endst__train_walk3x3dru_v4ext2_deosz_XL64_1024"
    tag = sys.argv[3] if len(sys.argv) > 3 else "v4ext2_v7w8a8"
    refs = referenzen()
    items = [{"prompt": p, "seed": s, "steps": n, "width": 2048, "height": 2048, "guidance": 1.0, "model": "klein-4b",
              "flash": "v7", "turbo": "w8a8", "loras": [{"id": lid, "weight": 1.0}]} for _, p, s, n in refs]
    r = requests.post(f"{SERVER}/api/jobs", json={"items": items, "name": f"xl64-nachbau {tag}", "skip_existing": False},
                      headers=H, timeout=60)
    if r.status_code != 200:
        sys.exit(f"HTTP {r.status_code}: {r.text[:400]}")
    j = r.json()
    with open(os.path.join(AUS, f"job_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"job_id": j["job_id"], "refs": [b for b, *_ in refs], "lora": lid}, f, indent=1)
    print(f"Job {j['job_id']}: {j['tasks']} Auftraege eingereiht ({tag}, LoRA {lid})")
elif befehl == "abholen":
    tag = sys.argv[2] if len(sys.argv) > 2 else "v4ext2_v7w8a8"
    with open(os.path.join(AUS, f"job_{tag}.json"), encoding="utf-8") as f:
        job = json.load(f)
    d = requests.get(f"{SERVER}/api/jobs/{job['job_id']}", headers=H, timeout=30).json()
    print(f"Job {job['job_id']}: {d['status']} {d['counts']}")
    refs = {(s, n, p): b for b, p, s, n in referenzen()}
    for t in d["tasks"]:
        p = t["params"]
        bid = refs.get((p["seed"], p["steps"], p["prompt"]), "?")
        if t["status"] != "done" or "image" not in t:
            print(f"  {bid[:8]} {t['status']} {t.get('error') or ''}")
            continue
        png = requests.get(SERVER + t["image"]["url"], headers=H, timeout=120).content
        with open(os.path.join(AUS, f"{bid}_{tag}.png"), "wb") as f:
            f.write(png)
        meta = json.loads(Image.open(io.BytesIO(png)).text["unsloth"])
        z = meta["timings"]
        print(f"  {bid[:8]} Seed {p['seed']} {p['steps']:2d} Schritte: Entrauschen {z['denoise_s']:6.1f} s, "
              f"gesamt {z['total_s']:6.1f} s ({meta.get('model_version')}, {meta.get('flash_kernel')}, Worker {meta.get('gpu_worker')})")
    subprocess.run([sys.executable, os.path.join(API, "test_nachbau_uebersicht.py"), "v4ext2", tag], check=False)
