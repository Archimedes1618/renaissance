"""W4A4-Qualitaet simuliert (29.11.2026): Fake-Quantisierung (auf int4 runden, in fp16 weiterrechnen) der 80 Linear-
Schichten der Doppel-/Einzelbloecke. Das Bild entspricht dem eines echten int4-Kernels (bis auf Rundung der
fp16-Summen), ist aber nicht schneller. Testbild wie test_w8a8.py (Zauberer, Axt, Seed 11, 1024, Referenz, 20 Schritte).

Varianten (Aktivierungen dynamisch je Token, Gewichte je Ausgangskanal, symmetrisch):
  w8a8_sim     int8, eine Skala je Zeile                 -> Kontrolle gegen das echte W8A8 (26,2 dB)
  w4a4         int4, eine Skala je Zeile
  w4a4_g64     int4, eine Skala je 64 Werte entlang K
  w4a4_g64_sq  wie g64, plus SmoothQuant-Glaettung (alpha 0,5; Kalibrierung an einem anderen Bild des Jobs)
  w4a4_g64_svd wie g64_sq, plus SVDQuant-Zweig: Rang 32 der geglaetteten Gewichte bleibt fp16, nur der Rest int4
Ergebnisse: test_output\\w4a4\\
Start: $env:FT_FLASH_AVANTI128='v6'; scripts\\profil_schritt.ps1 -Karte 1 -Skript ..\\api\\test_w4a4_sim.py"""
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
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

import worker  # noqa: E402
import flash_gfx906  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

AUS = os.path.join(API, "test_output", "w4a4")
NORMAL = os.path.join(API, "test_output", "w8a8", "normal_v6_fp16gewichte.png")
W8A8_ECHT = os.path.join(API, "test_output", "w8a8", "w8a8.png")
VOLL_ECHT = os.path.join(API, "test_output", "w8a8", "w8a8_turbo.png")
os.makedirs(AUS, exist_ok=True)
MODUS = None  # None = normal, "kalib" = Aktivierungsmaxima sammeln, sonst Simulation aktiv


class KeinServer:
    wid = 1

    def post(self, *a, **k):
        return {}


def fq(x, bits, gruppe):
    """symmetrische Fake-Quantisierung entlang der letzten Achse (je Zeile bzw. je Gruppe), x float32."""
    qmax = 2 ** (bits - 1) - 1
    form = x.shape
    if gruppe:
        x = x.reshape(*form[:-1], form[-1] // gruppe, gruppe)
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    y = torch.round(x / s).clamp_(-qmax, qmax).mul_(s)
    return y.reshape(form)


def neues_forward(m):
    orig = m.forward

    def forward(x):
        if MODUS is None or not torch.is_autocast_enabled():
            return orig(x)
        if MODUS == "kalib":
            a = x.detach().reshape(-1, x.shape[-1]).abs().amax(dim=0).float()
            m._amax = a if not hasattr(m, "_amax") else torch.maximum(m._amax, a)
            return orig(x)
        c = m._sim
        x2 = x.reshape(-1, x.shape[-1]).float()
        if c["s"] is not None:
            x2 = x2 / c["s"]
        y = F.linear(fq(x2, c["bits"], c["gruppe"]).half(), m.weight.half())
        if c["L2"] is not None:
            y = y + F.linear(F.linear(x2.half(), c["L2"]), c["L1"])
        if m.bias is not None:
            y = y + m.bias.half()
        return y.reshape(*x.shape[:-1], m.out_features)

    return forward


def stelle_ein(schichten, bits, gruppe, glaetten=False, rang=0):
    """Gewichte der Variante aus den fp16-Originalen erzeugen (Fake-Quantisierung einmal vorab)."""
    for m in schichten:
        w = m._orig.float()
        s = None
        if glaetten:
            aw = w.abs().amax(dim=0).clamp(min=1e-5)
            s = (m._amax.clamp(min=1e-5).sqrt() / aw.sqrt()).clamp(min=1e-2, max=1e2)  # alpha 0,5
            w = w * s[None, :]
        L1 = L2 = None
        if rang:
            u, sv, v = torch.svd_lowrank(w.cpu(), q=rang + 8, niter=2)
            u, sv, v = u[:, :rang], sv[:rang], v[:, :rang]
            lr = (u * sv) @ v.T
            L1 = (u * sv).to(w.device).half().contiguous()
            L2 = v.T.to(w.device).half().contiguous()
            w = w - lr.to(w.device)
        m.weight.data = fq(w, bits, gruppe).half()
        m._sim = {"bits": bits, "gruppe": gruppe, "s": s, "L1": L1, "L2": L2}
    torch.cuda.empty_cache()


def psnr(a, b):
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
    d = np.abs(x - y)
    mse = (d ** 2).mean()
    return (99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)), (d.max(axis=2) > 32).mean() * 100, d


def main():
    global MODUS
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
    schichten = []
    for name, mod in modell.named_modules():
        if isinstance(mod, torch.nn.Linear) and (name.startswith("double_blocks.") or name.startswith("single_blocks.")):
            mod.weight.data = mod.weight.data.half()  # unter autocast fp16 pixelgleich (test_w8a8.py)
            mod._orig = mod.weight.data.clone()
            mod.forward = neues_forward(mod)
            schichten.append(mod)
    torch.cuda.empty_cache()
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2)
    cache = OrderedDict()

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te
    with open(os.path.join(API, "state.json"), encoding="utf-8") as f:
        z = json.load(f)

    def aufgabe(png):
        u = json.loads(Image.open(os.path.join(API, "test_output", "negativ", png)).text["unsloth"])
        return next(t for t in z["tasks"].values() if t["task_id"] == u["task_id"])

    test, kalib = aufgabe("leer_00.png"), aufgabe("leer_01.png")
    for st in (test, kalib):
        kodiere(st["params"]["prompt"])
        kodiere(st["params"]["negative_prompt"])
    te.to("cpu")
    torch.cuda.empty_cache()

    def auftrag(st, name):
        p = st["params"]
        t = {"task_id": name, **p, "loras": st["lora_resolved"], "ref_images": st["ref_paths"],
             "out_path": os.path.join(AUS, f"{name}.png"), "meta": {**p, "test": name}}
        erg = worker.erzeuge(t, KeinServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=False)
        return t["out_path"], erg["meta"]["timings"]

    zeilen = [f"W4A4 simuliert am Testbild (Zauberer, Axt, 1024, Referenz, 20 Schritte), {time.strftime('%Y-%m-%d %H:%M')}",
              f"Referenz: {os.path.relpath(NORMAL, API)} (normal, v6, fp16-Gewichte)"]
    for name, pfad in (("W8A8 echt", W8A8_ECHT), ("voll echt (W8A8 + Q·K int8)", VOLL_ECHT)):
        ps, anteil, _ = psnr(pfad, NORMAL)
        zeilen.append(f"{name:28s} PSNR {ps:5.1f} dB, Pixel >32: {anteil:5.2f} %")
    print("\n".join(zeilen), flush=True)

    t0 = time.time()
    MODUS = "kalib"
    auftrag(kalib, "kalibrierung_leer01")
    zeilen.append(f"Kalibrierung (Aktivierungsmaxima je Eingangskanal, Bild leer_01): {time.time() - t0:.0f} s")
    print(zeilen[-1], flush=True)

    varianten = [("w8a8_sim", dict(bits=8, gruppe=0)),
                 ("w4a4", dict(bits=4, gruppe=0)),
                 ("w4a4_g64", dict(bits=4, gruppe=64)),
                 ("w4a4_g64_sq", dict(bits=4, gruppe=64, glaetten=True)),
                 ("w4a4_g64_svd", dict(bits=4, gruppe=64, glaetten=True, rang=32))]
    bilder = [("normal", NORMAL), ("W8A8 echt", W8A8_ECHT), ("voll echt", VOLL_ECHT)]
    for name, kw in varianten:
        t0 = time.time()
        MODUS = None
        stelle_ein(schichten, **kw)
        vorb = time.time() - t0
        MODUS = "sim"
        pfad, zt = auftrag(test, name)
        MODUS = None
        ps, anteil, d = psnr(pfad, NORMAL)
        zeilen.append(f"{name:28s} PSNR {ps:5.1f} dB, Pixel >32: {anteil:5.2f} %  (Vorbereitung {vorb:.0f} s, "
                      f"Entrauschen {zt['denoise_s']:.0f} s, simuliert, nicht schneller)")
        print(zeilen[-1], flush=True)
        if name == "w8a8_sim":
            ps2, _, _ = psnr(pfad, W8A8_ECHT)
            zeilen.append(f"{'':28s} gegen W8A8 echt: PSNR {ps2:.1f} dB (Kontrolle der Simulation)")
            print(zeilen[-1], flush=True)
        diff = np.clip(d.max(axis=2) * 4, 0, 255).astype(np.uint8)
        a, b = Image.open(NORMAL).convert("RGB"), Image.open(pfad).convert("RGB")
        w, h = a.size
        v = Image.new("RGB", (3 * w, h))
        v.paste(a, (0, 0))
        v.paste(b, (w, 0))
        v.paste(Image.fromarray(diff).convert("RGB"), (2 * w, 0))
        v.save(os.path.join(AUS, f"vergleich_{name}.png"))
        bilder.append((name, pfad))
        with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(zeilen) + "\n")

    # Uebersicht: alle Bilder nebeneinander, halbe Groesse
    from PIL import ImageDraw
    kl = [Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS) for _, p in bilder]
    spalten = 4
    reihen = (len(kl) + spalten - 1) // spalten
    ueb = Image.new("RGB", (spalten * 512, reihen * 540), "white")
    dr = ImageDraw.Draw(ueb)
    for i, ((name, _), im) in enumerate(zip(bilder, kl)):
        x, y = (i % spalten) * 512, (i // spalten) * 540
        ueb.paste(im, (x, y + 28))
        dr.text((x + 6, y + 6), name, fill="black")
    ueb.save(os.path.join(AUS, "uebersicht.png"))
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
