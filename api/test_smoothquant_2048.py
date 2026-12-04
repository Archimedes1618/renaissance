r"""Gegentest 03.12.2026: Warum sind speed/superspeed bei 2048 px doppelt so langsam wie v7 w8a8 / v7 voll?
Gleicher Auftrag wie test_turbo_stufen (Zauberer, v4ext2-Endstand, Seed 11, Guidance 5, VAE fp16), 2048 px, 2 Schritte.
Faelle: v7 voll ohne Glaettung; v7 voll + Ballast (gefuellter Tensor, 3,4 GB = Groesse des SmoothQuant-Satzes, dann 5 GB);
superspeed (voll + SmoothQuant). Ist "voll + 3,4 GB Ballast" ebenso langsam wie superspeed -> Speicher; sonst Rechnung.
Start: scripts\profil_schritt.ps1 -Karte 1 -Skript ..\api\test_smoothquant_2048.py
Ergebnisse: test_output\smoothquant_2048\ergebnis.txt"""
import json
import os
import sys

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import test_referenz as tr  # noqa: E402
import torch  # noqa: E402

worker, w8a8, flash_gfx906, vae_schnell, flux2_utils = tr.worker, tr.w8a8, tr.flash_gfx906, tr.vae_schnell, tr.flux2_utils
AUS = os.path.join(API, "test_output", "smoothquant_2048")
# (Name, turbo, Ballast GB, Bildgroesse)
FALL = [("aufwaermen voll", "voll", 0, 2048), ("voll", "voll", 0, 2048), ("voll + 3,4 GB Ballast", "voll", 3.4, 2048),
        ("superspeed", "superspeed", 0, 2048), ("voll + 5 GB Ballast", "voll", 5.0, 2048), ("voll (nochmal)", "voll", 0, 2048),
        ("superspeed 1664", "superspeed", 0, 1664), ("voll 1664", "voll", 0, 1664)]
GB = 2**30


class OhneServer:
    wid = 9

    def post(self, *a, **k):
        return {}


def main():
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        mc = json.load(f)["model"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * GB) / gesamt, device)
    print(f"Karte {gesamt / GB:.2f} GB, Grenze {(gesamt - 2 * GB) / GB:.2f} GB", flush=True)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    info = flux2_utils.FLUX2_MODEL_INFO[mc["model_version"]]
    te = flux2_utils.load_text_embedder(info, mc["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(mc["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, mc["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    torch.cuda.empty_cache()
    w8a8.einbauen(modell, danach_fp16=True)
    worker.SMOOTHQUANT_PFAD = os.path.join(API, worker.SMOOTHQUANT_STANDARD)
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2)
    cache = {}

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te
    loras = tr.lora_aufloesen(tr.ENDSTAND)
    os.makedirs(AUS, exist_ok=True)
    zeilen = []
    for name, turbo, ballast_gb, g in FALL:
        ballast = None
        if ballast_gb:
            ballast = torch.ones(int(ballast_gb * GB) // 2, dtype=torch.float16, device=device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        grund = torch.cuda.memory_allocated(device) / GB
        t = {"task_id": "sq2048", "prompt": tr.VORLAGE.format(tr.FIGUREN["zauberer"]), "negative_prompt": "",
             "seed": 11, "width": g, "height": g, "steps": 2, "guidance": 5.0, "loras": loras,
             "ref_images": [], "vae": "fp16", "flash": "v7", "turbo": turbo,
             "out_path": os.path.join(AUS, f"{name.replace(' ', '_').replace(',', '')}.png"), "meta": {"test": "sq2048"}}
        erg = worker.erzeuge(t, OhneServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=True)
        z = erg["meta"]["timings"]
        frei, _ = torch.cuda.mem_get_info(device)
        zeile = (f"{name:<24} {g} px: Entrauschen {z['denoise_s']:6.1f} s, belegt vorher {grund:5.2f} GB, "
                 f"Spitze belegt {torch.cuda.max_memory_allocated(device) / GB:5.2f} / reserviert "
                 f"{torch.cuda.max_memory_reserved(device) / GB:5.2f} GB, Treiber frei danach {frei / GB:5.2f} GB, "
                 f"kernel {erg['meta']['flash_kernel']}")
        print(zeile, flush=True)
        zeilen.append(zeile)
        del ballast
        torch.cuda.empty_cache()
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
