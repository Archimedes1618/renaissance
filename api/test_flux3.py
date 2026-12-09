r"""FLUX 3 Image Klein (distilled) auf unserem Stack (07.12.2026): Funktionstest, Gold (fp32) und die Stufen des
Branches performance wie api\test_klein9b.py. Modell: scripts\flux3_klein.py. Eine Karte, Server nicht noetig.

Ablauf: Prompt mit Qwen3-VL-4B kodieren (Encoder danach freigeben), DiT laden (fp32 auf die Karte, Bloecke je nach
Gewichtssatz fp16 und/oder int8), je Stufe entrauschen (Flow-Map, Standard 16 Schritte), VAE wie FLUX.2.
Umgebung:
  FT_F3_DIR        Standard D:\models\flux3-klein (model.safetensors, ae.safetensors, text_encoder\)
  FT_GROESSEN      Standard 1024,1536,2048
  FT_GES_STUFEN    Standard hd,hdfast,quality,speed,superspeed; Gold: Praezision fp32 und FT_GES_STUFEN=gold;
                   Ausgangsstand "alt" mit FT_LORA_HOOK=alt FT_QK_ROPE=0 FT_GATE_RES=0 FT_SWIGLU=0 FT_LN_MOD=0
  FT_F3_GEWICHTE   fp16 (alt, hd, hdfast) | int8 (speed, superspeed) | beide (Standard; quality) | fp32 (gold)
  FT_GES_SCHRITTE  Standard 16
  FT_F3_PROMPTS    Komma-Liste der Motive aus MOTIVE (Standard zauberer)
Start (Karte frei):  scripts\profil_schritt.ps1 -Karte 1 -Praezision mixed `
      -Skript ..\.claude\worktrees\mi50-vllm-vorabtest-ea64c0\api\test_flux3.py   (Gold: -Praezision fp32)
Ergebnis: api\test_output\flux3\*.png und ergebnisse_<praez>.jsonl"""
import gc
import json
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import test_referenz as tr  # noqa: E402  (Gold: SDPA in fp32; importiert worker, w8a8, vae_schnell, flash_gfx906)
from test_referenz import worker, w8a8, vae_schnell, flash_gfx906, flux2_utils  # noqa: E402
import flux3_klein as f3  # noqa: E402

DIR3 = os.environ.get("FT_F3_DIR", r"D:\models\flux3-klein")
AUS = os.environ.get("FT_AUS") or os.path.join(API, "test_output", "flux3")
HAD = os.environ.get("FT_HADAMARD", "1") == "1"  # Hadamard-Rotation vor int8 (Standard wie im Server)
MOTIVE = {
    "zauberer": tr.VORLAGE.format(tr.FIGUREN["zauberer"]),
    "fischer": ("Portrait photo of an elderly fisherman with a deeply weathered face and a grey stubble beard, wearing "
                "a dark blue knitted cap and a yellow oilskin jacket. He sits by a small window of a wooden harbour "
                "hut; soft overcast daylight falls from the left, the background is a blurred harbour with boats. "
                "Shot on 85mm, shallow depth of field, natural colors."),
}


def flops(params, li, lt):
    """Linear 2*Gewichte*Token des Abschnitts, Attention 4*L^2*hidden je Block (Modus-Bloecke nur ihr Abschnitt)."""
    f = 0
    for name, n in params:
        if name.startswith("content_mode_blocks.image."):
            f += 2 * n * li
        elif name.startswith("txt_mode_blocks."):
            f += 2 * n * lt
        elif name.startswith("single_blocks."):
            f += 2 * n * (li + lt)
        elif name.startswith(("emb_in.image.", "final_layer.linear")):
            f += 2 * n * li
        elif name.startswith("txt_in"):
            f += 2 * n * lt
        elif not name.startswith(("content_mode_blocks.image_cond", "emb_in.image_cond")):
            f += 2 * n
    return f + f3.DEPTH * 4 * (li ** 2 + lt ** 2) * f3.HIDDEN + f3.DEPTH_SINGLE * 4 * (li + lt) ** 2 * f3.HIDDEN


def main():
    praez = "fp32" if tr.GOLD else "mixed"
    groessen = [int(x) for x in os.environ.get("FT_GROESSEN", "1024,1536,2048").split(",") if x.strip()]
    stufen = [x.strip() for x in os.environ.get("FT_GES_STUFEN", "gold" if tr.GOLD else
                                                "hd,hdfast,quality,speed,superspeed").split(",") if x.strip()]
    schritte = int(os.environ.get("FT_GES_SCHRITTE", "16"))
    motive = [x.strip() for x in os.environ.get("FT_F3_PROMPTS", "zauberer").split(",") if x.strip()]
    satz = "fp32" if tr.GOLD else os.environ.get("FT_F3_GEWICHTE", "beide")
    erlaubt = {"fp32": {"gold"}, "fp16": {"alt", "hd", "hdfast"}, "int8": {"speed", "superspeed"},
               "beide": set(tr.STUFEN) - {"gold"}}[satz]
    assert set(stufen) <= erlaubt, f"Stufen {stufen} passen nicht zum Gewichtssatz {satz}"
    liste = [(motiv, g, s) for motiv in motive for g in groessen for s in stufen]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    print(f"{len(liste)} Auftraege ({praez}, Gewichtssatz {satz}), Stufen {stufen}, Groessen {groessen}, "
          f"{schritte} Schritte, Motive {motive}", flush=True)

    # 1. Text kodieren, Encoder freigeben
    t0 = time.time()
    te = f3.TextEncoder3(os.path.join(DIR3, "text_encoder"), device)
    texte = {}
    with torch.no_grad():
        for motiv in motive:
            texte[motiv] = te(MOTIVE[motiv])
    del te
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Text kodiert ({', '.join(f'{m}: {t.shape[0]} Token ({n} echt)' for m, (t, n) in texte.items())}, "
          f"{time.time() - t0:.1f} s), Encoder freigegeben", flush=True)

    # 2. DiT: fp32 laden, dann je Gewichtssatz
    t0 = time.time()
    modell = f3.laden(os.path.join(DIR3, "model.safetensors"), device, torch.float32)
    params = [(n, p.numel()) for n, p in modell.named_parameters() if p.ndim == 2]
    n8 = 0
    if satz in ("int8", "beide"):
        n8 = w8a8.einbauen(modell, danach_fp16=True, praefixe=f3.BLOCK_PRAEFIXE, had=HAD)
    elif satz == "fp16":
        for name, m in modell.named_modules():
            if isinstance(m, torch.nn.Linear) and name.startswith(f3.BLOCK_PRAEFIXE):
                m.weight.data = m.weight.data.half()
    if satz == "int8":  # der int8-Weg liest nur _w8/_sw; ein Zugriff auf weight faellt mit leerem Tensor sofort auf
        for m in modell.modules():
            if getattr(m, "_w8_eingebaut", False):
                m.weight.data = torch.empty(0, dtype=torch.float16, device=device)
    n_sicher = f3.fp16_sicher(modell) if not tr.GOLD else 0
    torch.cuda.empty_cache()
    print(f"linear2 mit fp32-Ausgabe: {n_sicher} Schichten", flush=True)
    print(f"DiT geladen ({time.time() - t0:.1f} s, flow_map {modell.flow_map}): {n8} Schichten int8, Gewichtssatz "
          f"{satz}; belegt {torch.cuda.memory_allocated(device) / 2**30:.1f} GB", flush=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(os.path.join(DIR3, "ae.safetensors"), dtype=torch.float32, device=device,
                                             disable_mmap=True).eval())

    def erzeuge(motiv, g, stufe, n_schritte, ziel=None):
        flash, turbo, vae = tr.STUFEN[stufe]
        if tr.GOLD and g > 1280:
            vae = "fp16"  # wie test_referenz (dort ab 1664 px; hier liegen 22 GB fp32-DiT daneben, 1536 px lief an die
            # Grenze): fp32-VAE braucht bei 2048 px 16 GB am Stueck, fp16 liegt 72-75 dB an fp32
        basis, _, n16 = worker.turbo_stufe(turbo, n_schritte)
        an_turbo, an_w8 = basis is True or basis == "voll", basis in ("w8a8", "voll")
        flash_gfx906.TURBO, w8a8.AKTIV, w8a8.GLATT = (False, False, False) if n16 else (an_turbo, an_w8, False)
        flash_gfx906.waehle(flash or os.environ.get("FT_FLASH_AVANTI128", "alt"))
        exakt = turbo in worker.STUFEN_EXAKT
        worker.qk_rope_setzen(worker.QK_ROPE_AN and not exakt)
        worker.ln_mod_setzen(worker.LN_MOD_AN and not exakt)
        vae_schnell.setze(vae)
        h = w = g // 16
        tok, _ = texte[motiv]
        ctx = tok.to(device, torch.float32)[None]
        ctx_ids = f3.text_ids(tok.shape[0], device)[None]
        x = f3.rauschen(h, w, 11).to(device)
        x_ids = f3.bild_ids(h, w, device)[None]
        plan = f3.zeitplan(n_schritte)
        torch.cuda.synchronize(device)
        t0 = time.time()
        with torch.no_grad(), flux2_utils._ft_autocast(x):
            for i in range(n_schritte):
                if n16 and i == n16:
                    flash_gfx906.TURBO, w8a8.AKTIV = an_turbo, an_w8
                t, dt = plan[i].item(), (plan[i + 1] - plan[i]).item()
                v = modell(x[None], x_ids, ctx, ctx_ids, t, t_ref=plan[i + 1].item())
                x = x + dt * v[0].float()
                torch.cuda.synchronize(device)
        t_entr = time.time() - t0
        t0 = time.time()
        latent = f3.zu_latent(x, h, w)
        a = ae.fuer(vae)
        pixel = None
        try:
            with torch.no_grad():
                pixel = a.decode(latent.to(device, a.dtype))[0].float().cpu()
            t_dec = time.time() - t0
        except torch.cuda.OutOfMemoryError:
            pass  # Wiederholung erst nach dem except-Block: der Traceback haelt sonst die Zwischenwerte fest
        if pixel is None:
            # wie worker (Ausgangsstand, VAE "alt" ab ~1536 px): Decode am Stueck scheitert (Mid-Attention 1536 px 20 GiB),
            # dann ueberlappende Kacheln; gezaehlt wird nur der Kachel-Decode
            gc.collect()
            torch.cuda.empty_cache()
            t0 = time.time()
            with torch.no_grad():
                pixel, kacheln = worker.vae_kacheln(a, latent.to(device, a.dtype), device)
            t_dec = time.time() - t0
            print(f"  (VAE in {kacheln} Kacheln wie der Server im Ausgangsstand)", flush=True)
        if ziel:
            arr = ((pixel.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
            Image.fromarray(arr).save(ziel)
        return t_entr, t_dec, bool(torch.isfinite(pixel).all())

    os.makedirs(AUS, exist_ok=True)
    protokoll = os.path.join(AUS, f"ergebnisse_{praez}.jsonl")
    for stufe in stufen:  # Aufwaermen (512 px, 1 Schritt, nicht gezaehlt)
        erzeuge(motive[0], 512, stufe, 1)
    print("aufgewaermt", flush=True)
    for n, (motiv, g, stufe) in enumerate(liste, 1):
        ziel = os.path.join(AUS, f"f3_{motiv}_{g}_{stufe}.png")
        if os.path.exists(ziel):
            continue
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            t_entr, t_dec, endlich = erzeuge(motiv, g, stufe, schritte, ziel)
        except torch.cuda.OutOfMemoryError as e:
            meldung = str(e).splitlines()[0][:160]
            with open(protokoll, "a", encoding="utf-8") as f:
                f.write(json.dumps({"motiv": motiv, "groesse": g, "stufe": stufe, "fehler": "OOM", "meldung": meldung},
                                   ensure_ascii=False) + "\n")
            print(f"[{n}/{len(liste)}] {motiv} {g} {stufe}: Speicher reicht nicht ({meldung})", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        li, lt = (g // 16) ** 2, texte[motiv][0].shape[0]
        fl = schritte * flops(params, li, lt)
        zeile = {"motiv": motiv, "groesse": g, "stufe": stufe, "steps": schritte, "praezision": praez,
                 "gewichtssatz": satz, "denoise_s": round(t_entr, 2), "decode_s": round(t_dec, 2), "endlich": endlich,
                 "spitze_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2), "token_bild": li,
                 "token_text": lt, "flops": fl, "tflops_eff": round(fl / t_entr / 1e12, 2), "pfad": ziel,
                 "schalter": {k: os.environ.get(k) for k in ("FT_LORA_HOOK", "FT_QK_ROPE", "FT_GATE_RES", "FT_SWIGLU",
                                                             "FT_LN_MOD")}}
        with open(protokoll, "a", encoding="utf-8") as f:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(liste)}] {motiv} {g} {stufe}: Entrauschen {t_entr:.1f} s, VAE {t_dec:.1f} s, "
              f"Spitze {zeile['spitze_gb']:.1f} GB, {zeile['tflops_eff']:.2f} TF{'' if endlich else ', NaN/Inf!'}",
              flush=True)
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
