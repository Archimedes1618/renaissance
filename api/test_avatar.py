r"""LongCat-Video-Avatar 1.6 (Audio + Bild -> sprechendes Video) auf unserem Stack (08.12.2026).
Modell und Pipeline: scripts\longcat (Kopie aus meituan-longcat/LongCat-Video, MIT), Lader: scripts\longcat_avatar.py.

Ablauf wie run_demo_avatar_single_audio_to_video.py mit --model_type avatar-v1.6 --use_distill --mix_steps 4
--mix_alpha 1.0 --stage_1 ai2v (8 Schritte ohne CFG, 25 fps, Abschnitte zu 93 Frames, jede Fortsetzung +80 Frames):
  1. Prompt mit umT5-XXL (fp32 auf der Karte) kodieren, Encoder freigeben
  2. Tonspur mit Whisper-large-v3 einbetten, Whisper freigeben (ohne Vocal-Separator: die Aufnahme soll nur
     Sprache enthalten)
  3. DiT laden (Block-Linears int8, Rest fp32) + LoRAs DMD/OPSD, VAE (Wan 2.1) fp16
  4. Abschnitt 1 aus dem Bild (ai2v), dann Fortsetzungen (avc) mit dem ersten Latent als Referenz
Stufen: speed (Flash v7 + W8A8), superspeed (Turbo + W8A8). fp16-Gewichte (hd) passen mit 27 GB nicht auf eine Karte.
Umgebung:
  FT_AV_BILD, FT_AV_AUDIO, FT_AV_PROMPT   Eingaben (Standard: Beispiel aus dem LongCat-Repo, scratchpad)
  FT_AV_SEGMENTE   Abschnitte (Standard 1; 0 = so viele, wie die Tonspur lang ist)
  FT_AV_STUFE      superspeed (Standard) oder speed
  FT_AV_AUFLOESUNG 480p (Standard) oder 720p
  FT_AV_NAME       Dateiname der Ausgabe (Standard avatar)
  FT_AV_DIR / FT_LC_DIR   D:\models\longcat-avatar-16 / D:\models\longcat-video
  FT_AUS           Ausgabeordner (Standard api\test_output\avatar)
  FT_AV_CP_RANG, FT_AV_CP_PORT, FT_AV_CP_SCHLUESSEL   Context Parallel auf 2 Karten (Ulysses wie im Original,
                   Austausch ueber den Arbeitsspeicher, scripts\host_dist.py); setzt scripts\avatar_zwei_karten.ps1.
                   Rang 0 kodiert Text und Ton und schreibt die Ausgaben, Rang 1 rechnet nur mit.
  FT_HADAMARD      1 (Standard wie im Server): Hadamard-Rotation der int8-Saetze; 0 = ohne
  FT_AV_CP_FP16    1: q/k/v vor dem All-to-All nach fp16 (ein Drittel weniger Austausch, nicht schneller)
Start: scripts\auf_karte.ps1 -Karte 1 -Skript ..\api\test_avatar.py (Umgebung vorher setzen)"""
import gc
import json
import math
import os
import sys
import time

import numpy as np

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
sys.path.insert(0, os.path.join(os.path.dirname(API), "scripts"))
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402
import longcat_avatar as la  # noqa: E402  (setzt scripts\longcat in den Suchpfad)

AV = os.environ.get("FT_AV_DIR", r"D:\models\longcat-avatar-16")
LC = os.environ.get("FT_LC_DIR", r"D:\models\longcat-video")
AUS = os.environ.get("FT_AUS") or os.path.join(API, "test_output", "avatar")
BEISPIEL = r"C:\Users\Archi\AppData\Local\Temp\claude\s\201386921807\scratchpad\fremd_avatar\src\assets\avatar"
STUFEN = {"speed": ("v7", False), "superspeed": ("v7", True)}
NUM_FRAMES, NUM_COND, FPS, SCHRITTE = 93, 13, 25, 8


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def diag_einbauen(pipe):
    """FT_AV_DIAG=1: jede Modul-Ausgabe des DiT auf NaN/Inf pruefen (Abbruch mit Modulname bei der ersten), je
    DiT-Aufruf die groessten |Ausgaben| der Linear-Schichten melden (fp16-Grenze 65504), VAE-Ein-/Ausgang pruefen."""
    maxi = {}
    aufruf = [0]

    def hook(name):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            if not (torch.is_tensor(o) and o.is_floating_point() and o.numel()):
                return
            if not torch.isfinite(o).all():
                xi = inp[0] if inp and torch.is_tensor(inp[0]) else None
                info = (f"Eingang endlich {bool(torch.isfinite(xi).all())}, |Eingang| max {xi.abs().max().item():.4g}"
                        if xi is not None and xi.is_floating_point() else "")
                raise RuntimeError(f"DIAG Aufruf {aufruf[0]}: erste ungueltige Ausgabe in {name} "
                                   f"({mod.__class__.__name__}, {o.dtype}); {info}")
            if getattr(mod, "_w8_eingebaut", False) or name.endswith(("ffn", "attn", "cross_attn")):
                maxi[name] = max(maxi.get(name, 0.0), o.abs().max().item())
        return f

    for name, mod in pipe.dit.named_modules():
        if name:
            mod.register_forward_hook(hook(name))
    org_fwd = pipe.dit.forward

    def dit_forward(*a, **k):
        aufruf[0] += 1
        maxi.clear()
        o = org_fwd(*a, **k)
        oo = o[0] if isinstance(o, tuple) else o
        top = sorted(maxi.items(), key=lambda kv: -kv[1])[:6]
        log(f"DIAG Aufruf {aufruf[0]}: Ausgabe endlich {bool(torch.isfinite(oo).all())}, |max| {oo.abs().max().item():.4g}; "
            "groesste |Ausgaben|: " + ", ".join(f"{n} {v:.4g}" for n, v in top))
        return o

    pipe.dit.forward = dit_forward
    org_dec = pipe.vae.decode

    def vae_decode(z, *a, **k):
        log(f"DIAG VAE: Latent endlich {bool(torch.isfinite(z).all())}, |max| {z.abs().max().item():.4g}, "
            f"dtype {z.dtype}")
        o = org_dec(z, *a, **k)
        oo = o[0] if isinstance(o, (tuple, list)) else o.sample
        log(f"DIAG VAE: Bild endlich {bool(torch.isfinite(oo).all())}, |max| {oo.abs().max().item():.4g}")
        return o

    pipe.vae.decode = vae_decode


def main():
    stufe = os.environ.get("FT_AV_STUFE", "superspeed")
    aufl = os.environ.get("FT_AV_AUFLOESUNG", "480p")
    name = os.environ.get("FT_AV_NAME", "avatar")
    bild = os.environ.get("FT_AV_BILD") or os.path.join(BEISPIEL, "single", "man.png")
    audio = os.environ.get("FT_AV_AUDIO") or os.path.join(BEISPIEL, "single", "man.mp3")
    if os.environ.get("FT_AV_PROMPT"):
        prompt = os.environ["FT_AV_PROMPT"]
    else:
        with open(os.path.join(BEISPIEL, "single_example_1.json"), encoding="utf-8") as f:
            prompt = json.load(f)["prompt"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2.5 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    import ctypes  # wie api\worker.rocblas_ohne_atomics (GEMMs reproduzierbar), ohne den Worker zu laden
    rb = ctypes.CDLL(os.path.join(os.environ["HIP_PATH"], "bin", "rocblas.dll"))
    assert rb.rocblas_set_atomics_mode(ctypes.c_void_p(torch.cuda.current_blas_handle()), ctypes.c_int(0)) == 0
    os.makedirs(AUS, exist_ok=True)
    t_start = time.time()
    cp_rang = int(os.environ.get("FT_AV_CP_RANG", "-1"))
    cp = None
    if cp_rang >= 0:
        import host_dist
        schluessel = os.environ.get("FT_AV_CP_SCHLUESSEL", "")
        if len(schluessel) < 16:
            raise SystemExit(r"FT_AV_CP_SCHLUESSEL fehlt (scripts\avatar_zwei_karten.ps1 setzt ihn)")
        cp = host_dist.verbinden(cp_rang, int(os.environ["FT_AV_CP_PORT"]), schluessel.encode())
        log(f"Context Parallel: Rang {cp_rang} verbunden, Puffer fixiert {cp.fixiert}")
    haupt = cp_rang <= 0

    from transformers import AutoTokenizer, UMT5EncoderModel
    from diffusers.utils import load_image
    from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
    from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
    from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
    from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor

    # Tonspur und Laenge
    sprache, sr = la.audio_laden(audio)
    n_seg = int(os.environ.get("FT_AV_SEGMENTE", "1"))
    if n_seg <= 0:
        n_seg = max(1, math.ceil((len(sprache) / sr - NUM_FRAMES / FPS) / ((NUM_FRAMES - NUM_COND) / FPS)) + 1)
    dauer = NUM_FRAMES / FPS + (n_seg - 1) * (NUM_FRAMES - NUM_COND) / FPS
    soll = int(math.ceil((dauer + 1.0) * sr))
    sprache = np.pad(sprache[:soll], (0, max(0, soll - len(sprache))))
    log(f"Avatar 1.6 ({stufe}, {aufl}): {n_seg} Abschnitte = {dauer:.1f} s Video; Bild {os.path.basename(bild)}, "
        f"Ton {os.path.basename(audio)} ({len(sprache) / sr:.1f} s inkl. Rand)")

    # 1. Text
    t0 = time.time()
    vae = AutoencoderKLWan.from_pretrained(LC, subfolder="vae", torch_dtype=torch.float16).to(device)
    vae.enable_tiling()  # Kacheln: Spitze 2 GB statt 11,5 GB (480p, 13 Frames), 39,4 statt 39,5 dB; Streifen-Faltung
    # liess die Karte haengen (scripts\longcat_pruefen.py, 08.12.2026)
    tok = AutoTokenizer.from_pretrained(LC, subfolder="tokenizer")
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(AV, subfolder="scheduler")
    t5_quelle = os.environ.get("FT_AV_T5") or ("longcat" if os.path.exists(
        os.path.join(LC, "text_encoder", "model-00005-of-00005.safetensors")) else "wan")
    if not haupt:  # Rang 1: Text und Ton kommen von Rang 0
        t5_quelle, te = "Rang 0", None
    elif t5_quelle == "longcat":  # google/umt5-xxl fp32 aus LongCat-Video (transformers)
        import transformers.modeling_utils as tmu
        tmu.caching_allocator_warmup = lambda *a, **k: None  # reserviert sonst 21 GB am Stueck (scheitert hier)
        te = UMT5EncoderModel.from_pretrained(LC, subfolder="text_encoder", torch_dtype=torch.float32,
                                              device_map={"": device}).eval()
    else:  # derselbe google/umt5-xxl-Encoder aus dem Wan-Download (bf16-Kopie), gerechnet in fp32
        te = None
    pipe = LongCatVideoAvatarPipeline(tokenizer=tok, text_encoder=te, vae=vae, scheduler=sched, dit=None,
                                      model_type="avatar-v1.5")
    pipe.device = device
    with torch.no_grad():
        if not haupt:
            pe = maske = None
        elif te is not None:
            pe, maske = pipe._get_t5_prompt_embeds(prompt=prompt, max_sequence_length=512, device=device,
                                                   dtype=torch.float32)
        else:
            import wan_dit
            wan = os.environ.get("FT_WAN_DIR", r"D:\models\wan22-ti2v-5b")
            te, kodiere = wan_dit.t5_laden(os.path.join(wan, "models_t5_umt5-xxl-enc-bf16.pth"),
                                           os.path.join(wan, "google", "umt5-xxl"), device)
            ctx = kodiere(prompt)  # [1, n, 4096], gleiche Textreinigung (ftfy + Leerraum) wie LongCat
            n = ctx.shape[1]
            pe = torch.zeros(1, 1, 512, ctx.shape[2], device=device)
            pe[0, 0, :n] = ctx[0]
            maske = torch.zeros(1, 512, dtype=torch.int64, device=device)
            maske[0, :n] = 1  # Polster-Positionen setzt der DiT ohnehin auf 0 (text_tokens_zero_pad)
            del kodiere, ctx  # kodiere haelt den Encoder (fp32, ~23 GB) fest
    pipe.text_encoder = la.TextEncoderErsatz()
    voll = None
    if haupt:
        assert torch.isfinite(pe).all(), "T5-Ausgabe nicht endlich"
        pe, maske = pe.cpu(), maske.cpu()
        del te
        gc.collect()
        torch.cuda.empty_cache()
        log(f"Text kodiert ({int(maske.sum())} Token, umT5 aus {t5_quelle}, {time.time() - t0:.1f} s), "
            f"Encoder freigegeben")

        # 2. Ton
        t0 = time.time()
        wpfad = os.path.join(AV, "whisper-large-v3")
        pipe.audio_encoder = get_audio_encoder(wpfad, "avatar-v1.5").to(device=device, dtype=torch.float32)
        pipe.audio_feature_extractor = get_audio_feature_extractor(wpfad, "avatar-v1.5")
        with torch.no_grad():
            voll = pipe.get_audio_embedding(sprache, fps=FPS, device=device, sample_rate=sr,
                                            model_type="avatar-v1.5", use_loudness_norm=False).float().cpu()
        assert torch.isfinite(voll).all(), "Audio-Einbettung nicht endlich"
        pipe.audio_encoder = None
        gc.collect()
        torch.cuda.empty_cache()
        log(f"Ton eingebettet ({tuple(voll.shape)}, {time.time() - t0:.1f} s), Whisper freigegeben")

    # 3. DiT
    t0 = time.time()
    zufall = os.environ.get("FT_AV_ZUFALL") == "1"
    dit, n8 = la.dit_laden(os.path.join(AV, "base_model"), device, fehlende_zufall=zufall,
                           cp_split_hw=(1, 2) if cp else (1, 1), had=os.environ.get("FT_HADAMARD", "1") == "1")
    if zufall:
        log("ACHTUNG: fehlende DiT-Teile mit Zufallsgewichten (nur Zeit-/Speichertest)")
    n32 = la.fp32_ausgaenge(dit)  # FFN und Attention-Ausgaenge in fp32 zurueckrechnen (fp16-Ueberlauf, Block 10 ffn.w2)
    gestueckelt = la.speicher_sparen(dit)  # vor den LoRAs: weniger Zwischenspeicher je Block (6 -> 4,6 GB)
    la.loras_laden(dit, AV, mix_steps=4, mix_alpha=1.0)
    pipe.dit = dit
    log(f"DiT geladen ({time.time() - t0:.1f} s): {n8} Schichten int8, fp32-Ausgang {n32}, gestueckelt {gestueckelt}, LoRAs DMD/OPSD; belegt "
        f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GB")
    if haupt:
        la.kodierung_festhalten(pipe, pe, maske)  # Rang 1 bekommt die Kodierung ueber den Broadcast der Pipeline
    if cp:
        from longcat_video.context_parallel import context_parallel_util
        if haupt:
            cp.senden_obj((tuple(voll.shape), str(voll.dtype)))
            cp.tausch(voll, None)
        else:
            form, _ = cp.empfangen_obj()
            voll = torch.empty(form, dtype=torch.float32)
            cp.tausch(None, voll)
        cp.aktivieren(context_parallel_util)
        if os.environ.get("FT_AV_CP_FP16", "0") == "1":
            la.cp_austausch_fp16()
        cp.bytes, cp.sekunden = 0, 0.0
        log(f"Context Parallel aktiv (Rang {cp_rang}, cp_split_hw {dit.cp_split_hw}), Ton-Einbettung geteilt")

    if os.environ.get("FT_AV_DIAG") == "1":
        diag_einbauen(pipe)
    flash, turbo = STUFEN[stufe]
    flash_gfx906.waehle(flash)
    flash_gfx906.TURBO, w8a8.AKTIV = turbo, True
    gen = torch.Generator(device=device).manual_seed(42)
    idx = torch.arange(5) - 2

    def audio_abschnitt(start):
        mitte = torch.arange(start, start + NUM_FRAMES).unsqueeze(1) + idx.unsqueeze(0)
        return voll[mitte.clamp(0, voll.shape[0] - 1)][None].to(device)

    frames, zeiten = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.time()
        out, latent = pipe.generate_ai2v(image=load_image(bild), prompt=prompt, resolution=aufl,
                                         num_frames=NUM_FRAMES, num_inference_steps=SCHRITTE,
                                         text_guidance_scale=1.0, audio_guidance_scale=1.0, output_type="both",
                                         generator=gen, audio_emb=audio_abschnitt(0), use_distill=True)
        torch.cuda.synchronize(device)
        zeiten.append(time.time() - t0)
        arr = (out[0] * 255).astype(np.uint8)
        frames.append(arr)
        teil = os.path.join(AUS, f"{name}_teile")
        os.makedirs(teil, exist_ok=True)
        if haupt:
            la.video_mit_ton(os.path.join(teil, "abschnitt_01.mp4"), arr, None, fps=FPS)  # Zwischenstand ohne Ton
        log(f"Abschnitt 1/{n_seg}: {zeiten[-1]:.1f} s, {arr.shape[0]} Frames {arr.shape[2]}x{arr.shape[1]}, "
            f"Spitze {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB, endlich {bool(np.isfinite(out).all())}"
            + (f", ausgetauscht {cp.bytes / 1e9:.0f} GB (Zeit darin inkl. Warten auf die Karte {cp.sekunden:.0f} s)" if cp else ""))
        video = [Image.fromarray(a) for a in arr]
        ref = latent[:, :, :1].clone()
        start = 0
        for s in range(1, n_seg):
            start += NUM_FRAMES - NUM_COND
            torch.cuda.synchronize(device)
            t0 = time.time()
            out, latent = pipe.generate_avc(video=video, video_latent=latent, prompt=prompt,
                                            height=arr.shape[1], width=arr.shape[2], num_frames=NUM_FRAMES,
                                            num_cond_frames=NUM_COND, num_inference_steps=SCHRITTE,
                                            text_guidance_scale=1.0, audio_guidance_scale=1.0, generator=gen,
                                            output_type="both", use_kv_cache=False, offload_kv_cache=False,
                                            enhance_hf=False, audio_emb=audio_abschnitt(start), ref_latent=ref,
                                            ref_img_index=10, mask_frame_range=0, use_distill=True)
            torch.cuda.synchronize(device)
            zeiten.append(time.time() - t0)
            arr = (out[0] * 255).astype(np.uint8)
            frames.append(arr[NUM_COND:])
            if haupt:
                la.video_mit_ton(os.path.join(teil, f"abschnitt_{s + 1:02d}.mp4"), arr[NUM_COND:], None, fps=FPS)
            video = [Image.fromarray(a) for a in arr]
            log(f"Abschnitt {s + 1}/{n_seg}: {zeiten[-1]:.1f} s, Spitze "
                f"{torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB"
                + (f", ausgetauscht bisher {cp.bytes / 1e9:.0f} GB" if cp else ""))
    flash_gfx906.TURBO, w8a8.AKTIV = False, False
    if not haupt:
        log(f"Rang {cp_rang} fertig: Abschnitte {sum(zeiten):.0f} s")
        cp.schliessen()
        return
    alle = np.concatenate(frames, 0)
    ziel = os.path.join(AUS, name)
    la.video_mit_ton(ziel + ".mp4", alle, audio, fps=FPS)
    i5 = np.linspace(0, len(alle) - 1, 5).round().astype(int)
    Image.fromarray(np.concatenate([alle[i][::2, ::2] for i in i5], 1)).save(ziel + "_bilder.png")
    t_ges = time.time() - t_start
    zeile = {"name": name, "stufe": stufe, "aufloesung": aufl, "segmente": n_seg, "frames": int(len(alle)),
             "video_s": round(len(alle) / FPS, 2), "segment_s": [round(z, 1) for z in zeiten],
             "gesamt_s": round(t_ges, 1), "bild": os.path.basename(bild), "audio": os.path.basename(audio),
             "breite": int(alle.shape[2]), "hoehe": int(alle.shape[1]), "karten": 2 if cp else 1}
    with open(os.path.join(AUS, "ergebnisse.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
    log(f"fertig: {ziel}.mp4, {len(alle)} Frames ({len(alle) / FPS:.1f} s), Abschnitte {sum(zeiten):.0f} s, "
        f"gesamt {t_ges:.0f} s")
    if cp:
        cp.schliessen()


if __name__ == "__main__":
    main()
