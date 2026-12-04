r"""Probe 03.12.2026: SmoothQuant-Satz TAUSCHEN statt doppeln. Beim Anlegen ersetzt der geglaettete int8-Satz Schicht
fuer Schicht die normalen int8-Gewichte (_w8/_sw), beim Freigeben entstehen sie neu aus den fp16-Gewichten. Damit
belegt speed/superspeed nicht mehr 3,4 GB zusaetzlich. Nur hier im Test per Ersatzfunktion, worker/w8a8 unveraendert.
Prueft: (1) entstehen die normalen int8-Gewichte aus fp16 bitgleich zu denen aus fp32 (einbauen)?
(2) 2048 px, 20 Schritte: v7 voll, superspeed, speed - Zeiten (Ziel superspeed ~370 s) und Pixelgleichheit zu den
Server-Bildern vom 03.12. (test_output\reihe_modi\v4ext2_zauberer_2048_*.png, mit doppeltem Satz gerechnet).
(3) nach dem Zuruecktauschen sind die normalen int8-Gewichte wieder bitgleich zum Start.
Start: scripts\profil_schritt.ps1 -Karte 1 -Skript ..\api\test_smoothquant_tausch.py
Ergebnisse: test_output\smoothquant_tausch\ergebnis.txt"""
import json
import os
import sys

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import test_referenz as tr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

worker, w8a8, flash_gfx906, vae_schnell, flux2_utils = tr.worker, tr.w8a8, tr.flash_gfx906, tr.vae_schnell, tr.flux2_utils
AUS = os.path.join(API, "test_output", "smoothquant_tausch")
SERVER = os.path.join(API, "test_output", "reihe_modi")
# (Name, turbo, Server-Vergleichsbild oder None)
FALL = [("voll", "voll", None), ("superspeed", "superspeed", "superspeed"), ("speed", "speed", "speed")]
GB = 2**30


class OhneServer:
    wid = 9

    def post(self, *a, **k):
        return {}


def eingebaut(modell):
    return [(n, m) for n, m in modell.named_modules() if getattr(m, "_w8_eingebaut", False)]


def tausch_laden(modell, pfad, alpha=None):
    """wie w8a8.glaetten_laden, aber der geglaettete Satz ersetzt _w8/_sw (kein zweiter Satz im Speicher)."""
    alpha = w8a8.ALPHA if alpha is None else alpha
    kal = torch.load(pfad, map_location="cpu")
    n = 0
    with torch.no_grad():
        for name, m in eingebaut(modell):
            if name not in kal:
                continue
            ax = kal[name]["amax"].to(m.weight.device).float().clamp(min=1e-5)
            if ax.shape[0] != m.in_features:
                continue
            aw = m.weight.float().abs().amax(dim=0).clamp(min=1e-5)
            s = (ax.pow(alpha) / aw.pow(1 - alpha)).clamp(min=1e-3, max=1e3)
            m._glatt = s.contiguous()
            m._w8s, m._sws = w8a8.quant_gewicht(m.weight.float() * s[None, :])
            m._w8, m._sw = m._w8s, m._sws  # alter Satz wird hier frei
            n += 1
    torch.cuda.empty_cache()
    w8a8.GLATT_SCHICHTEN = n
    return n


def tausch_frei(modell):
    with torch.no_grad():
        for _, m in eingebaut(modell):
            if hasattr(m, "_w8s"):
                for a in ("_glatt", "_w8s", "_sws"):
                    delattr(m, a)
                m._w8, m._sw = w8a8.quant_gewicht(m.weight)
    w8a8.GLATT_SCHICHTEN = 0
    torch.cuda.empty_cache()


def fingerabdruck(modell):
    return {n: (m._w8.to(torch.int64).sum().item(), (m._w8.to(torch.int64) ** 2).sum().item(),
                m._sw.double().sum().item()) for n, m in eingebaut(modell)}


def main():
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        mc = json.load(f)["model"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * GB) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    info = flux2_utils.FLUX2_MODEL_INFO[mc["model_version"]]
    te = flux2_utils.load_text_embedder(info, mc["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(mc["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, mc["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    torch.cuda.empty_cache()
    w8a8.einbauen(modell, danach_fp16=True)
    zeilen = []

    def melde(z):
        print(z, flush=True)
        zeilen.append(z)

    # (1) int8 aus fp16 == int8 aus fp32?
    gleich = 0
    with torch.no_grad():
        for _, m in eingebaut(modell):
            w8, sw = w8a8.quant_gewicht(m.weight)
            gleich += int(torch.equal(w8, m._w8) and torch.equal(sw, m._sw))
            del w8, sw
    n_ges = len(eingebaut(modell))
    melde(f"(1) int8 aus fp16-Gewichten bitgleich zu einbauen (fp32): {gleich}/{n_ges} Schichten")
    start = fingerabdruck(modell)
    w8a8.glaetten_laden, w8a8.glaetten_frei = tausch_laden, tausch_frei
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
    for name, turbo, vgl in FALL:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        grund = torch.cuda.memory_allocated(device) / GB
        ziel = os.path.join(AUS, f"zauberer_2048_{name}.png")
        t = {"task_id": "sqtausch", "prompt": tr.VORLAGE.format(tr.FIGUREN["zauberer"]), "negative_prompt": "",
             "seed": 11, "width": 2048, "height": 2048, "steps": 20, "guidance": 5.0, "loras": loras,
             "ref_images": [], "vae": "fp16", "flash": "v7", "turbo": turbo, "out_path": ziel, "meta": {"test": "sqtausch"}}
        erg = worker.erzeuge(t, OhneServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=True)
        z = erg["meta"]["timings"]
        txt = ""
        if vgl:
            a = np.asarray(Image.open(ziel).convert("RGB")).astype(np.float64)
            b = np.asarray(Image.open(os.path.join(SERVER, f"v4ext2_zauberer_2048_{vgl}.png")).convert("RGB")).astype(np.float64)
            mse = np.mean((a - b) ** 2)
            txt = ", zu Server-Bild: " + ("PIXELGLEICH" if mse == 0 else f"{10 * np.log10(255 ** 2 / mse):.1f} dB")
        melde(f"(2) {name:<11} 2048 px 20 Schritte: Entrauschen {z['denoise_s']:6.1f} s, Decode {z['decode_s']:5.1f} s, "
              f"belegt vorher {grund:5.2f} GB, Spitze {torch.cuda.max_memory_allocated(device) / GB:5.2f} / reserviert "
              f"{torch.cuda.max_memory_reserved(device) / GB:5.2f} GB, kernel {erg['meta']['flash_kernel']}{txt}")
    if w8a8.GLATT_SCHICHTEN:
        tausch_frei(modell)
    ende = fingerabdruck(modell)
    melde(f"(3) normale int8-Gewichte nach dem Zuruecktauschen gleich zum Start: "
          f"{sum(start[k] == ende[k] for k in start)}/{len(start)} Schichten")
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
