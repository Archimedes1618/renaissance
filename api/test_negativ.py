"""Rueckfrage APG 28.11.2026 (Waffen bei APG_Actionsheet_v1 Schritt 300): Negativ-Prompt "" (wie diffusers
Flux2KleinPipeline) gegen " " (bisheriger Server-Standard). Wiederholt den Original-Job mit identischen Eingaengen
(Prompts, Referenzbilder, Seed 11, 20 Steps, Guidance 5, 1024 px), nur mit negative_prompt "".
Aufruf (venv-zluda-Python, Server muss "" durchlassen, also seit 28.11.2026 abends):
  python test_negativ.py erzeuge      Job abschicken und warten (15 Bilder, ~36 min auf zwei Karten)
  python test_negativ.py vergleich    Angriffsreihen " " | "" nebeneinander, je Figur ein Bild
Ergebnisse: test_output\\negativ\\"""
import base64
import json
import os
import re
import sys
import time

import numpy as np
import requests
from PIL import Image, ImageDraw

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
HOST = f"http://127.0.0.1:{CFG['port']}"
S = requests.Session()
S.headers["Authorization"] = f"Bearer {CFG['api_key']}"
AUS = os.path.join(API, "test_output", "negativ")
os.makedirs(AUS, exist_ok=True)
ORIGINAL_JOB = "aktion APG_Actionsheet_v1_000000300 waffen"
NEUER_JOB = "negativ_leer APG_Actionsheet_v1_000000300 waffen"


def original_tasks():
    with open(os.path.join(API, "state.json"), encoding="utf-8") as f:
        z = json.load(f)
    job_ids = [j for j, d in z["jobs"].items() if d.get("name") == ORIGINAL_JOB]
    if not job_ids:
        sys.exit(f"Original-Job '{ORIGINAL_JOB}' nicht in state.json")
    ts = sorted((t for t in z["tasks"].values() if t["job_id"] == job_ids[0]), key=lambda t: t["created"])
    return ts, z


def waffe(prompt):
    m = re.search(r"attack frames (.+?), second row", prompt)
    return m.group(1) if m else "?"


def erzeuge():
    ts, _ = original_tasks()
    items = []
    for t in ts:
        p = dict(t["params"])
        with open(t["ref_paths"][0], "rb") as f:
            ref = "data:image/png;base64," + base64.b64encode(f.read()).decode()
        items.append({"prompt": p["prompt"], "negative_prompt": "", "seed": p["seed"], "width": p["width"],
                      "height": p["height"], "steps": p["steps"], "guidance": p["guidance"], "loras": p["loras"],
                      "init_image": ref})
    t0 = time.time()
    job = S.post(f"{HOST}/api/jobs", json={"name": NEUER_JOB, "items": items}).json()
    print(f"Job {job['job_id']}: {job['total']} Bilder")
    while True:
        j = S.get(f"{HOST}/api/jobs/{job['job_id']}").json()
        if j["status"] not in ("queued", "running"):
            break
        print(f"  {time.time() - t0:5.0f} s  {j['counts']}", flush=True)
        time.sleep(60)
    for i, t in enumerate(j["tasks"]):
        if t["status"] != "done":
            print(f"FEHLER Bild {i}: {t['status']} {t['error']}")
            continue
        with open(os.path.join(AUS, f"leer_{i:02d}.png"), "wb") as f:
            f.write(S.get(HOST + t["image"]["url"]).content)
    print(f"fertig nach {time.time() - t0:.0f} s")


def vergleich():
    ts, z = original_tasks()
    figuren = {}
    for i, t in enumerate(ts):
        figuren.setdefault(t["ref_paths"][0], []).append((i, t))
    for nr, (ref, liste) in enumerate(figuren.items()):
        zeilen = []
        for i, t in liste:
            alt = Image.open(z["bilder"][t["image_id"]]["path"]).convert("RGB")
            neu_pfad = os.path.join(AUS, f"leer_{i:02d}.png")
            if not os.path.exists(neu_pfad):
                print(f"fehlt: {neu_pfad}")
                return
            neu = Image.open(neu_pfad).convert("RGB")
            w, h = alt.size
            zeilen.append((waffe(t["params"]["prompt"]), alt.crop((0, 0, w, h // 3)), neu.crop((0, 0, w, h // 3))))
        w, hz = zeilen[0][1].size
        rand, kopf = 8, 28
        m = Image.new("RGB", (2 * w + rand, kopf + len(zeilen) * (hz + rand)), (30, 31, 34))
        d = ImageDraw.Draw(m)
        d.text((10, 8), 'links: Negativ " " (bisher)', fill=(230, 230, 230))
        d.text((w + rand + 10, 8), 'rechts: Negativ "" (wie diffusers/Studio)', fill=(230, 230, 230))
        for k, (name, a, b) in enumerate(zeilen):
            y = kopf + k * (hz + rand)
            m.paste(a, (0, y))
            m.paste(b, (w + rand, y))
            d.text((10, y + 6), name, fill=(255, 255, 255))
        ziel = os.path.join(AUS, f"vergleich_figur{nr + 1}.png")
        m.save(ziel)
        # kleine Vorschau des Referenzbildes, damit die Figur zuzuordnen ist
        Image.open(ref).convert("RGB").resize((256, 256)).save(os.path.join(AUS, f"referenz_figur{nr + 1}.png"))
        print(ziel)


{"erzeuge": erzeuge, "vergleich": vergleich}[sys.argv[1] if len(sys.argv) > 1 else "erzeuge"]()
