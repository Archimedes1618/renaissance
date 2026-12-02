r"""Taugt ein Checkpoint fuer 2048 px (sauberes 3x3-Raster)? (01.12.2026) Ein Bild je Aufruf, In-Prozess wie
test_flash_v7.py. Prompt aus den Server-Auftraegen (Zauberer / Ritter / Goblin), schnellster Pfad (v7 + "voll").
Umgebung: FT_LORA (LoRA-ID), FT_FIGUR (zauberer|ritter|goblin), FT_GROESSE (Standard 2048), FT_SEED (11),
FT_TURBO (voll), FT_KERNEL (v7). Ergebnis: test_output\layout\<figur>_<lora>_<groesse>_s<seed>.png
Start: $env:FT_LORA='...'; $env:FT_FIGUR='ritter'; scripts\profil_schritt.ps1 -Karte 0 -Skript ..\api\test_layout_2048.py"""
import json
import os
import sys
import time
from collections import OrderedDict

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
os.environ.setdefault("FT_QWEN3_TOKENIZER", r"C:\flux-train\models\qwen3-4b-tokenizer")
import torch  # noqa: E402

import worker  # noqa: E402
import flash_gfx906  # noqa: E402
import vae_schnell  # noqa: E402
import w8a8  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

AUS = os.path.join(API, "test_output", "layout")
os.makedirs(AUS, exist_ok=True)
FIGUREN = {"zauberer": "an old wizard with a long white beard and a purple robe",
           "ritter": "a knight in silver armor with a red cape", "goblin": "a green goblin in leather rags"}
VORLAGE = ("A pixel art spritesheet of {} on a solid magenta background. The spritesheet is a 3 by 3 grid of three rows "
           "of three frames - first row is 3 walking frames facing down, second row is 3 walking frames facing right, "
           "third row is 3 walking frames back view facing up.")


class KeinServer:
    wid = 9

    def post(self, *a, **k):
        return {}


def main():
    # Entweder FT_LORA (ID aus den Server-Auftraegen) oder FT_CKPTS: Checkpoint-Ordner/-Dateien, durch Komma getrennt
    # (werden nacheinander gerechnet, das Modell bleibt geladen)
    figur = os.environ.get("FT_FIGUR", "zauberer")
    groesse = int(os.environ.get("FT_GROESSE", "2048"))
    seed = int(os.environ.get("FT_SEED", "11"))
    turbo = os.environ.get("FT_TURBO", "voll")  # "aus" = ohne Turbo (leere Variable loescht PowerShell)
    turbo = None if turbo.lower() in ("", "aus", "none", "false") else turbo
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        m = json.load(f)["model"]
    with open(os.path.join(API, "state.json"), encoding="utf-8") as f:
        aufgaben = json.load(f)["tasks"].values()
    liste = []
    if os.environ.get("FT_LORA"):
        lid = os.environ["FT_LORA"]
        liste.append((lid, next(t["lora_resolved"] for t in aufgaben if t["lora_resolved"]
                                and t["lora_resolved"][0]["id"] == lid and os.path.exists(t["lora_resolved"][0]["path"]))))
    for pfad in [x.strip() for x in os.environ.get("FT_CKPTS", "").split(",") if x.strip()]:
        datei = os.path.join(pfad, "adapter_model.safetensors") if os.path.isdir(pfad) else pfad
        teile = os.path.normpath(datei).split(os.sep)
        lid = f"{teile[-3]}__{teile[-2]}" if datei.endswith("adapter_model.safetensors") else os.path.basename(datei)
        liste.append((lid, [{"id": lid, "weight": 1.0, "path": datei, "format": "peft",
                             "sig": f"{datei}:{os.path.getmtime(datei)}"}]))
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    # FT_DIT=klein-4b: distilled statt Base (Pfad wie Server-Standard model.alternativen)
    if os.environ.get("FT_DIT") == "klein-4b":
        m["model_version"] = "klein-4b"
        m["dit"] = os.path.join("C:" + os.sep, "vegaflux-studio2", "models", "black-forest-labs_FLUX.2-klein-4B",
                                "flux-2-klein-4b.safetensors")
    info = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
    te = flux2_utils.load_text_embedder(info, m["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(m["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, m["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    voll_fp32 = not os.environ.get("FT_AUTOCAST")  # -Praezision fp32: keine fp16-Gewichte, kein W8A8, LoRA fp32
    if not voll_fp32:
        w8a8.einbauen(modell, danach_fp16=True)
    schalter = worker.LoraSchalter(modell, torch.float32 if voll_fp32 else torch.float16, device, 2)
    cache = OrderedDict()

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te
    for lid, loras in liste:
        kurz = lid.split("__")[-1] if "__" in lid else lid
        name = f"{figur}_{lid.split('__')[0][-20:]}_{kurz}_{groesse}_s{seed}"
        erzeuge_eins(name, figur, seed, groesse, loras, turbo, schalter, kodiere, ae, modell, info, device)
    print("fertig", flush=True)


def erzeuge_eins(name, figur, seed, groesse, loras, turbo, schalter, kodiere, ae, modell, info, device):
    prompt = os.environ.get("FT_PROMPT") or VORLAGE.format(FIGUREN[figur])  # FT_PROMPT: eigener Prompt (ganzer Text)
    t = {"task_id": name, "prompt": prompt, "negative_prompt": "", "seed": seed,
         "width": groesse, "height": groesse, "steps": int(os.environ.get("FT_STEPS", "20")),
         "guidance": float(os.environ.get("FT_GUIDANCE", "5.0")), "loras": loras, "ref_images": [],
         "vae": "fp16", "flash": os.environ.get("FT_KERNEL", "v7"), "out_path": os.path.join(AUS, name + ".png"), "meta": {"test": name}}
    if turbo:
        t["turbo"] = turbo
    t0 = time.time()
    erg = worker.erzeuge(t, KeinServer(), schalter, kodiere, ae, modell, info, device,
                         "mixed" if os.environ.get("FT_AUTOCAST") else "fp32", melden=False)
    print(f"{name}: {time.time() - t0:.0f} s, {erg['meta']['timings']}", flush=True)


if __name__ == "__main__":
    main()
