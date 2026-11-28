"""Funktionstest der Verwaltungs-Endpunkte (Auth, Upload, Loeschen, Jobs, Abbruch/Fortsetzen, Ablehnungen)."""
import json
import os
import time

import requests

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
HOST = f"http://127.0.0.1:{CFG['port']}"
S = requests.Session()
S.headers["Authorization"] = f"Bearer {CFG['api_key']}"
LAUF = ("A pixel art spritesheet of an old wizard with a long white beard and a purple robe on a solid magenta background. "
        "The spritesheet is a 3 by 3 grid of three rows of three frames - first row is 3 walking frames facing down, "
        "second row is 3 walking frames facing right, third row is 3 walking frames back view facing up.")
S32 = "train_walk3x3dru_v5test_z35_deosz_S32_512__checkpoint-1700"
ok = True


def pruefe(name, bedingung, info=""):
    global ok
    ok &= bool(bedingung)
    print(("OK   " if bedingung else "FEHL ") + name, info)


pruefe("ohne Schluessel -> 401", requests.get(f"{HOST}/api/inference/images/status").status_code == 401)
pruefe("falscher Schluessel -> 401", requests.get(f"{HOST}/api/models/diffusion-loras",
                                                  headers={"Authorization": "Bearer falsch"}).status_code == 401)
pruefe("health ohne Schluessel", requests.get(f"{HOST}/api/health").status_code == 200)
pruefe("internal von aussen ohne Token -> 403", requests.post(f"{HOST}/internal/next", json={"wid": 0}).status_code == 403)
r = S.post(f"{HOST}/api/inference/images/generate", json={"prompt": "x", "init_image": "AAAA", "strength": 0.6})
pruefe("img2img (strength) -> 400", r.status_code == 400, r.text[:80])
r = S.post(f"{HOST}/api/inference/images/generate", json={"prompt": "x", "loras": [{"id": "gibtsnicht"}]})
pruefe("unbekannte LoRA -> 404", r.status_code == 404)
r = S.post(f"{HOST}/api/inference/images/generate", json={"prompt": "x", "width": 1000})
pruefe("Breite kein Vielfaches von 16 -> 400", r.status_code == 400)
r = S.post(f"{HOST}/api/inference/images/load", json={"repo_id": "black-forest-labs/FLUX.2-klein-4B"})
pruefe("load destilliert -> 400", r.status_code == 400)
pruefe("load base", S.post(f"{HOST}/api/inference/images/load", json={"repo_id": CFG["model"]["repo_id"]}).json()["loaded"])
pruefe("load-progress", S.get(f"{HOST}/api/inference/images/load-progress").json()["loaded"])
pruefe("unload", S.post(f"{HOST}/api/inference/images/unload").status_code == 200)

# Upload / Loeschen
quelle = r"C:\flux-train\output\pipeline_test_lora.safetensors"
with open(quelle, "rb") as f:
    r = S.post(f"{HOST}/api/models/diffusion-loras/upload", files={"file": ("x.safetensors", f)}, data={"id": "upload_test"})
pruefe("Upload", r.status_code == 200 and not r.json()["skipped"], r.text[:120])
with open(quelle, "rb") as f:
    r = S.post(f"{HOST}/api/models/diffusion-loras/upload", files={"file": ("x.safetensors", f)}, data={"id": "upload_test"})
pruefe("Upload gleich -> skipped", r.status_code == 200 and r.json()["skipped"])
r = S.post(f"{HOST}/api/models/diffusion-loras/upload", files={"file": ("x.safetensors", b"kein safetensors")}, data={"id": "kaputt"})
pruefe("Upload Muell -> 400", r.status_code == 400 and not os.path.exists(os.path.join(CFG["upload_dir"], "kaputt.safetensors")))
r = S.post(f"{HOST}/api/models/diffusion-loras/upload", files={"file": ("x.safetensors", b"x")}, data={"id": "../boese"})
pruefe("Upload id mit Pfad -> 400", r.status_code == 400)
pruefe("Info hochgeladen", S.get(f"{HOST}/api/models/diffusion-loras/upload_test").json()["format"] == "musubi")
pruefe("Adapterordner nicht loeschbar -> 403", S.delete(f"{HOST}/api/models/diffusion-loras/{S32}").status_code == 403)
pruefe("Loeschen hochgeladen", S.delete(f"{HOST}/api/models/diffusion-loras/upload_test").json().get("deleted"))
pruefe("weg nach Loeschen -> 404", S.get(f"{HOST}/api/models/diffusion-loras/upload_test").status_code == 404)

# Jobs: bereits erzeugte Bilder werden uebersprungen
basis = {"prompt": LAUF, "width": 512, "height": 512, "steps": 20, "guidance": 5.0, "loras": [{"id": S32, "weight": 1.0}]}
r = S.post(f"{HOST}/api/jobs", json={"name": "skip-test", "items": [{**basis, "seeds": [11, 22]}]}).json()
pruefe("Job: fertige Bilder uebersprungen", r["skipped_existing"] == 2 and r["status"] == "done", str(r["counts"]))

# Job abbrechen und fortsetzen
r = S.post(f"{HOST}/api/jobs", json={"name": "abbruch-test", "items": [{**basis, "seeds": [33, 44, 55]}]}).json()
jid = r["job_id"]
time.sleep(8)
S.post(f"{HOST}/api/jobs/{jid}/cancel")
for _ in range(60):
    st = S.get(f"{HOST}/api/jobs/{jid}").json()
    if st["status"] not in ("running", "queued"):
        break
    time.sleep(2)
pruefe("Job abgebrochen", st["status"] == "cancelled", str(st["counts"]))
S.post(f"{HOST}/api/jobs/{jid}/resume")
t0 = time.time()
while time.time() - t0 < 600:
    st = S.get(f"{HOST}/api/jobs/{jid}").json()
    if st["status"] not in ("running", "queued"):
        break
    time.sleep(5)
pruefe("Job fortgesetzt und fertig", st["status"] == "done", f"{st['counts']} in {time.time() - t0:.0f} s")
urls = [t["image"]["url"] for t in st["tasks"] if t.get("image")]
pruefe("Bild-URL ohne Schluessel abrufbar", requests.get(HOST + urls[0]).status_code == 200)
pruefe("Jobliste", any(j["job_id"] == jid for j in S.get(f"{HOST}/api/jobs").json()["jobs"]))
print("ALLES OK" if ok else "ES GAB FEHLER")
