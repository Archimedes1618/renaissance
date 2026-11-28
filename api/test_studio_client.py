"""Test mit dem echten APG-Client (C:\\adaptercheckpoint\\studio_client.py, unveraendert importiert).
Host und Schluessel werden nur im Prozess gesetzt (keine .studio_key-Datei)."""
import json
import os
import sys
import threading
import time

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
os.environ["UNSLOTH_API_KEY"] = CFG["api_key"]
sys.path.insert(0, r"C:\adaptercheckpoint")
import studio_client as sc  # noqa: E402

sc.STUDIO_HOST = sys.argv[1] if len(sys.argv) > 1 else f"http://127.0.0.1:{CFG['port']}"
S32 = "train_walk3x3dru_v5test_z35_deosz_S32_512__checkpoint-1700"
LAUF = ("A pixel art spritesheet of an old wizard with a long white beard and a purple robe on a solid magenta background. "
        "The spritesheet is a 3 by 3 grid of three rows of three frames - first row is 3 walking frames facing down, "
        "second row is 3 walking frames facing right, third row is 3 walking frames back view facing up.")
ok = True


def pruefe(name, bedingung, info=""):
    global ok
    ok &= bool(bedingung)
    print(("OK   " if bedingung else "FEHL ") + name, info, flush=True)


st = sc.check_studio_status()
pruefe("check_studio_status", st["connected"] and st["loaded"] and "base" in st["repo_id"],
       f"{st['repo_id']}, {st['device']}, {st['dtype']}, workflows {st['workflows']}")
loras = sc.get_available_loras()
pruefe("get_available_loras", any(l["id"] == S32 for l in loras), f"{len(loras)} LoRAs")
pruefe("reload_model", sc.reload_model()[0])

# Fortschritt waehrend eines Bildes mitlesen
beob = []
stop = threading.Event()


def lesen():
    while not stop.is_set():
        p = sc.get_generate_progress()
        if p.get("active"):
            beob.append((round(p["fraction"], 2), p["eta_seconds"]))
        time.sleep(4)


th = threading.Thread(target=lesen, daemon=True)
th.start()
erfolg, res = sc.generate_spritesheet(LAUF, lora_id=S32, width=512, height=512, seed=11)
stop.set()
th.join()
pruefe("generate_spritesheet", erfolg and res["image"].size == (512, 512), f"id {res['id'] if erfolg else res}")
ref_bild = os.path.join(API, "test_output", "lauf_0.png")  # gibt es nur auf dem Server-Rechner
if erfolg and os.path.exists(ref_bild):
    from PIL import Image
    gleich = res["image"].convert("RGB").tobytes() == Image.open(ref_bild).convert("RGB").tobytes()
    pruefe("Seed 11 pixelgleich zum frueheren Lauf", gleich)
elif erfolg:
    print("--   Pixelvergleich uebersprungen (Referenzbild test_output\\lauf_0.png nur auf dem Server-Rechner)", flush=True)
pruefe("get_generate_progress (fraction, eta_seconds)", len(beob) >= 3 and any(e is not None for _, e in beob), str(beob))

erfolg, bilder = sc.generate_images([LAUF, LAUF], [22, 33], [{"id": S32, "weight": 1.0}], 512, 512, 20, 5.0)
pruefe("generate_images (2 Paare)", erfolg and len(bilder) == 2, "" if erfolg else str(bilder))

# Abbruch waehrend der Erzeugung
ergebnis = {}
th = threading.Thread(target=lambda: ergebnis.update(r=sc.generate_spritesheet(LAUF, lora_id=S32, width=512, height=512,
                                                                                 seed=int(time.time()) % 100000)))
th.start()
time.sleep(12)
pruefe("cancel_generation", sc.cancel_generation())
th.join(timeout=60)
pruefe("abgebrochener Aufruf meldet Fehler", ergebnis.get("r") and ergebnis["r"][0] is False, str(ergebnis.get("r"))[:120])

# Standard-lora_id des Clients gibt es hier nicht -> verstaendlicher Fehler statt Haengen
erfolg, res = sc.generate_spritesheet(LAUF, width=512, height=512, seed=1)
pruefe("unbekannte Standard-LoRA -> Fehlermeldung", not erfolg and "nicht gefunden" in str(res), str(res)[:120])
print("ALLES OK" if ok else "ES GAB FEHLER")
