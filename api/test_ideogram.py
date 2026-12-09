r"""Ideogram 4.6 dev (Text-zu-Bild) auf unserem Stack (09.12.2026): Funktionstest und Stufen. Modell:
scripts\ideogram46.py. Eine Karte, Server nicht noetig. Gold (fp32, 37 GB) passt nicht auf eine Karte: Referenz ist hd.

Ablauf: Prompt mit Qwen3-VL-8B (bf16) kodieren, Encoder freigeben, DiT laden (Block-Linears fp16; Gewichtssatz int8:
danach W8A8 eingebaut und fp16 verworfen), je Stufe entrauschen (12 Schritte, ohne CFG), FLUX.2-VAE fp16.
Umgebung:
  FT_IG_DIR        Standard D:\models\ideogram-4.6-dev
  FT_IG_GEWICHTE   fp16 (hd) | int8 (speed, superspeed)
  FT_GES_STUFEN    Standard hd bzw. speed,superspeed
  FT_GROESSEN      Standard 1024
  FT_IG_PROMPTS    Komma-Liste aus MOTIVE (Standard katze)
  FT_HADAMARD      1 (Standard wie im Server): int8-Saetze Hadamard-rotiert
Start: scripts\profil_schritt.ps1 -Karte 1 -Praezision mixed -Skript ..\api\test_ideogram.py
Ergebnis: api\test_output\ideogram\ig_<motiv>_<groesse>_<stufe>.png und ergebnisse.jsonl"""
import gc
import json
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import worker  # noqa: E402  (setzt musubi-tuner und scripts in den Suchpfad)
import w8a8  # noqa: E402
import flash_gfx906  # noqa: E402
import vae_schnell  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
import ideogram46 as ig  # noqa: E402

DIR = os.environ.get("FT_IG_DIR", r"D:\models\ideogram-4.6-dev")
AUS = os.environ.get("FT_AUS") or os.path.join(API, "test_output", "ideogram")
HAD = os.environ.get("FT_HADAMARD", "1") == "1"
MOTIVE = {
    "katze": "a ginger cat wearing a tiny wizard hat reading a spellbook",
    "plakat": ("A vintage travel poster for the Alps: a red mountain train crossing a stone viaduct under snowy peaks, "
               "bold lettering at the top reading \"SWISS ALPS\" and smaller text at the bottom reading \"EXPRESS 1926\"."),
    "fischer": ("Portrait photo of an elderly fisherman with a deeply weathered face and a grey stubble beard, wearing "
                "a dark blue knitted cap and a yellow oilskin jacket. He sits by a small window of a wooden harbour "
                "hut; soft overcast daylight falls from the left, the background is a blurred harbour with boats. "
                "Shot on 85mm, shallow depth of field, natural colors."),
}
STUFEN = {"hd": ("v7", False, False), "speed": ("v7", False, True), "superspeed": ("v7", True, True)}


def vae_laden(device):
    """FLUX.2-VAE aus vae/ (diffusers) einmal ins BFL-Format von musubi-tuner wandeln (neben die Datei)."""
    sys.path.insert(0, os.path.join(os.path.dirname(API), "scripts"))
    import convert_vae_diffusers_to_bfl as conv
    from safetensors.torch import load_file, save_file

    quelle = os.path.join(DIR, "vae", "diffusion_pytorch_model.safetensors")
    ziel = os.path.join(DIR, "vae", "ae-bfl.safetensors")
    if not os.path.exists(ziel):
        sd = {conv.convert_key(k): v for k, v in load_file(quelle).items()}
        for k, v in sd.items():  # Attention im Mittelblock: diffusers Linear [512, 512], BFL Faltung 1x1
            if ".attn_1." in k and k.endswith(".weight") and v.dim() == 2:
                sd[k] = v[:, :, None, None].contiguous()
        save_file(sd, ziel)
    return vae_schnell.Vae(flux2_utils.load_ae(ziel, dtype=torch.float32, device=device, disable_mmap=True).eval())


def main():
    satz = os.environ.get("FT_IG_GEWICHTE", "fp16")
    stufen = [x.strip() for x in os.environ.get("FT_GES_STUFEN", "hd" if satz == "fp16" else "speed,superspeed")
              .split(",") if x.strip()]
    assert all(STUFEN[s][2] == (satz == "int8") for s in stufen), f"Stufen {stufen} passen nicht zu {satz}"
    groessen = [int(x) for x in os.environ.get("FT_GROESSEN", "1024").split(",") if x.strip()]
    motive = [x.strip() for x in os.environ.get("FT_IG_PROMPTS", "katze").split(",") if x.strip()]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    print(f"Ideogram 4.6 dev: Gewichte {satz}, Stufen {stufen}, Groessen {groessen}, Motive {motive}, "
          f"Hadamard {HAD}", flush=True)

    t0 = time.time()
    te = ig.TextEncoder(DIR, device)
    texte = {m: te(MOTIVE[m]) for m in motive}
    del te
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Text kodiert ({', '.join(f'{m}: {n} Token' for m, (_, n) in texte.items())}; {time.time() - t0:.1f} s), "
          f"Encoder freigegeben", flush=True)
    for m, (t, _) in texte.items():
        assert torch.isfinite(t.float()).all(), f"Text-Merkmale {m} nicht endlich"

    t0 = time.time()
    modell = ig.laden(DIR, device)
    n8 = 0
    if satz == "int8":
        n8 = w8a8.einbauen(modell, danach_fp16=True, praefixe=ig.BLOCK_PRAEFIXE, had=HAD)
        for m in modell.modules():
            if getattr(m, "_w8_eingebaut", False):
                m.weight.data = torch.empty(0, dtype=torch.float16, device=device)
    n13 = ig.w13_verbinden(modell)
    torch.cuda.empty_cache()
    print(f"DiT geladen ({time.time() - t0:.1f} s): {n8} Schichten int8, w1|w3 verbunden in {n13} Bloecken, Fusion "
          f"{ig.FUSION}; belegt "
          f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GB", flush=True)
    ae = vae_laden(device)

    def erzeuge(motiv, g, stufe, schritte, ziel=None):
        flash, turbo, an_w8 = STUFEN[stufe]
        flash_gfx906.waehle(flash)
        flash_gfx906.TURBO, w8a8.AKTIV, w8a8.GLATT = turbo, an_w8, False
        vae_schnell.setze("fp16")
        gh = gw = g // ig.PIXEL_JE_TOKEN
        llm, n_text = texte[motiv]
        pos, _ = ig.positionen(n_text, gh, gw)
        cos, sin = ig.mrope(pos, device)
        plan = ig.zeitplan(g, g, schritte)
        gen = torch.Generator().manual_seed(11)
        z = torch.randn(gh * gw, ig.IN_KANAELE, generator=gen).to(device)
        torch.cuda.synchronize(device)
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            basis = ig.bedingung(modell, llm, None, n_text, 0, gh * gw)
            for i in range(schritte):
                v = ig.vorwaerts(modell, z, basis, n_text, cos, sin, plan[i])
                z = z + (plan[i + 1] - plan[i]) * v
                torch.cuda.synchronize(device)
        t_entr = time.time() - t0
        endlich = bool(torch.isfinite(z).all())
        t0 = time.time()
        with torch.no_grad():
            pixel = ig.dekodieren(ae.fuer("fp16"), z, gh, gw).cpu()
        t_dec = time.time() - t0
        if ziel:
            arr = ((pixel + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
            Image.fromarray(arr).save(ziel)
        return t_entr, t_dec, endlich

    os.makedirs(AUS, exist_ok=True)
    for stufe in stufen:
        erzeuge(motive[0], 512, stufe, 1)
    print("aufgewaermt", flush=True)
    liste = [(m, g, s) for m in motive for g in groessen for s in stufen]
    for n, (motiv, g, stufe) in enumerate(liste, 1):
        ziel = os.path.join(AUS, f"ig_{motiv}_{g}_{stufe}.png")
        if os.path.exists(ziel):
            continue
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_entr, t_dec, endlich = erzeuge(motiv, g, stufe, ig.SCHRITTE, ziel)
        spitze = torch.cuda.max_memory_allocated(device) / 2**30
        zeile = {"motiv": motiv, "groesse": g, "stufe": stufe, "gewichte": satz, "hadamard": HAD,
                 "entrauschen_s": round(t_entr, 2), "vae_s": round(t_dec, 2), "spitze_gb": round(spitze, 2),
                 "endlich": endlich}
        with open(os.path.join(AUS, "ergebnisse.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(liste)}] {motiv} {g} {stufe}: Entrauschen {t_entr:.1f} s ({t_entr / ig.SCHRITTE:.2f} s je "
              f"Schritt), VAE {t_dec:.1f} s, Spitze {spitze:.1f} GB, endlich {endlich}", flush=True)
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
