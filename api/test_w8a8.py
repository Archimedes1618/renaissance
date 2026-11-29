"""W8A8-Prototyp am echten Bild (29.11.2026), eigenstaendig auf einer freien Karte mit dem Code des API-Workers.
Rechnet das Zauberer-Axt-Testbild (Eingaben aus test_output\\negativ\\leer_00.png bzw. state.json) dreimal:
  1. normal (Kernel v6)          -> muss pixelgleich zu test_output\\negativ\\v6_00.png sein (Kontrolle des Aufbaus)
  2. W8A8 (scripts\\w8a8.py)
  3. W8A8 + Turbo (int8-Q·K^T)
und vergleicht Zeiten und PSNR. Ergebnisse: test_output\\w8a8\\
Start: $env:FT_FLASH_AVANTI128='v6'; scripts\\profil_schritt.ps1 -Karte 1 -Skript ..\\api\\test_w8a8.py"""
import json
import os
import sys
import time
from collections import OrderedDict

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
os.environ.setdefault("FT_QWEN3_TOKENIZER", r"C:\flux-train\models\qwen3-4b-tokenizer")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import worker  # noqa: E402  (setzt sys.path fuer musubi und scripts)
import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

AUS = os.path.join(API, "test_output", "w8a8")
os.makedirs(AUS, exist_ok=True)


class KeinServer:
    wid = 1

    def post(self, *a, **k):
        return {}


def psnr(a, b):
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
    d = np.abs(x - y)
    mse = (d ** 2).mean()
    return (99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)), (d.max(axis=2) > 32).mean() * 100, d


def main():
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        cfg = json.load(f)
    m = cfg["model"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    info = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
    te = flux2_utils.load_text_embedder(info, m["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    te.eval()
    ae = flux2_utils.load_ae(m["vae"], dtype=torch.float32, device=device, disable_mmap=True)
    ae.eval()
    modell = flux2_utils.load_flow_model(device, info, m["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2)
    cache = OrderedDict()

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te

    # Auftrag wie vom Server: Eingaben des A/B-Bildes leer_00 (Zauberer, Axt, Seed 11, Negativ "", 1024, Referenz)
    ursprung = json.loads(Image.open(os.path.join(API, "test_output", "negativ", "leer_00.png")).text["unsloth"])
    with open(os.path.join(API, "state.json"), encoding="utf-8") as f:
        z = json.load(f)
    st = next(t for t in z["tasks"].values() if t["task_id"] == ursprung["task_id"])
    p = st["params"]
    kodiere(p["prompt"])
    kodiere(p["negative_prompt"])
    te.to("cpu")  # Platz fuer die int8-Gewichte; die Prompts liegen im Cache
    torch.cuda.empty_cache()

    def auftrag(name, turbo):
        t = {"task_id": name, **p, "loras": st["lora_resolved"], "ref_images": st["ref_paths"],
             "out_path": os.path.join(AUS, f"{name}.png"), "meta": {**p, "test": name}}
        if turbo:
            t["turbo"] = True
        erg = worker.erzeuge(t, KeinServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=False)
        return t["out_path"], erg["meta"]["timings"]

    zeilen = [f"W8A8-Prototyp am Testbild (Zauberer, Axt, 1024, Referenz, 20 Schritte), {time.strftime('%Y-%m-%d %H:%M')}"]
    w8a8.AKTIV = False
    normal = os.path.join(AUS, "normal_v6.png")
    if os.path.exists(normal) and "neu" not in sys.argv:  # aus einem frueheren Lauf (fp32-Gewichte)
        zt_n = json.loads(Image.open(normal).text["unsloth"])["timings"]
    else:
        normal, zt_n = auftrag("normal_v6", False)
    v6_server = os.path.join(API, "test_output", "negativ", "v6_00.png")
    if os.path.exists(v6_server):
        ps, _, _ = psnr(normal, v6_server)
        zeilen.append(f"Kontrolle: normal hier gegen v6_00 vom Server: PSNR {ps:.1f} dB (99 = pixelgleich)")
    zeilen.append(f"normal (v6, fp32-Gewichte): Entrauschen {zt_n['denoise_s']:.1f} s, gesamt {zt_n['total_s']:.1f} s")

    t0 = time.time()
    n = w8a8.einbauen(modell)
    # Speicher: Linear-Gewichte der Bloecke in fp16 ablegen. Unter autocast fp16 ("mixed") werden sie ohnehin bei
    # jedem Aufruf nach fp16 gewandelt - die Rechnung muss also bitgleich bleiben (Kontrolle unten).
    for name_m, mod in modell.named_modules():
        if getattr(mod, "_w8_eingebaut", False):
            mod.weight.data = mod.weight.data.half()
    torch.cuda.empty_cache()
    zeilen.append(f"W8A8 eingebaut: {n} Linear-Schichten quantisiert, Gewichte fp16, in {time.time() - t0:.1f} s; "
                  f"Grafikspeicher belegt {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    pfad, zt = auftrag("normal_v6_fp16gewichte", False)
    ps, anteil, _ = psnr(pfad, normal)
    zeilen.append(f"normal, fp16-Gewichte: Entrauschen {zt['denoise_s']:.1f} s; gegen fp32-Gewichte PSNR {ps:.1f} dB "
                  f"(99 = pixelgleich), Pixel >32: {anteil:.2f} %")
    w8a8.AKTIV = True
    for name, turbo in (("w8a8", False), ("w8a8_turbo", True)):
        pfad, zt = auftrag(name, turbo)
        ps, anteil, d = psnr(pfad, normal)
        zeilen.append(f"{name:18s}  Entrauschen {zt['denoise_s']:.1f} s ({zt['denoise_s'] / zt_n['denoise_s'] - 1:+.0%}), "
                      f"gesamt {zt['total_s']:.1f} s; gegen normal PSNR {ps:.1f} dB, Pixel >32: {anteil:.2f} %")
        diff = np.clip(d.max(axis=2) * 4, 0, 255).astype(np.uint8)
        a, b = Image.open(normal).convert("RGB"), Image.open(pfad).convert("RGB")
        w, h = a.size
        v = Image.new("RGB", (3 * w, h))
        v.paste(a, (0, 0))
        v.paste(b, (w, 0))
        v.paste(Image.fromarray(diff).convert("RGB"), (2 * w, 0))
        v.save(os.path.join(AUS, f"vergleich_{name}.png"))
    w8a8.AKTIV = False
    flash_gfx906.TURBO = False
    text = "\n".join(zeilen)
    print(text, flush=True)
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
