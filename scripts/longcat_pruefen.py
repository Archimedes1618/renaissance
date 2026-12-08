r"""Teilpruefung LongCat-Avatar-Port (08.12.2026), ohne DiT:
  attn   flash_attn-Ersatz (scripts\longcat\flash_attn.py) gegen Matmul+Softmax in fp32, in den Formen des Avatar-DiT
  vae    Wan-2.1-VAE (LongCat) fp16: Bild -> 13 Frames kodieren/dekodieren, Zeit, Speicher, PSNR
  ton    Whisper-Einbettung des Beispiel-Audios (Form, endlich, Zeit)
Start: scripts\mi50_vllm_vorabtest.ps1 -Karte 1 -Skript longcat_pruefen.py -Teile attn,vae,ton"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402
import longcat_avatar as la  # noqa: E402
import flash_attn  # noqa: E402  (unser Ersatz aus scripts\longcat)

DEV = torch.device("cuda:0")
LC = r"D:\models\longcat-video"
AV = r"D:\models\longcat-avatar-16"
BEISPIEL = r"C:\Users\Archi\AppData\Local\Temp\claude\s\201386921807\scratchpad\fremd_avatar\src\assets\avatar"


def ref(q, k, v):  # [B, S, H, D]
    q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
    p = torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, -1)
    return (p @ v).transpose(1, 2)


def attn():
    torch.manual_seed(0)
    faelle = [("Self 1 Frame + 3 (B1)", 1, 4 * 1564, 4 * 1564), ("Audio-Cross 23 Frames x 32", 23, 1564, 32),
              ("Text-Cross", 1, 4 * 1564, 40)]
    for name, b, sq, sk in faelle:
        q = torch.randn(b, sq, 32, 128, device=DEV, dtype=torch.float16)
        k = torch.randn(b, sk, 32, 128, device=DEV, dtype=torch.float16)
        v = torch.randn(b, sk, 32, 128, device=DEV, dtype=torch.float16)
        r = ref(q, k, v)
        for turbo in (False, True):
            flash_gfx906.TURBO = turbo
            o = flash_attn.flash_attn_func(q, k, v, softmax_scale=128 ** -0.5).float()
            print(f"{name:28s} Turbo {turbo!s:5s} rel. Fehler {((o - r).norm() / r.norm()).item():.2e}")
        flash_gfx906.TURBO = False
    # varlen (Text-Cross wie MultiHeadCrossAttention: q [N, H, D], k/v [M, H, D])
    q = torch.randn(3000, 32, 128, device=DEV, dtype=torch.float16)
    k = torch.randn(40, 32, 128, device=DEV, dtype=torch.float16)
    v = torch.randn(40, 32, 128, device=DEV, dtype=torch.float16)
    cq = torch.tensor([0, 3000], device=DEV, dtype=torch.int32)
    ck = torch.tensor([0, 40], device=DEV, dtype=torch.int32)
    o = flash_attn.flash_attn_varlen_func(q, k, v, cq, ck, 3000, 40).float()
    r = ref(q[None], k[None], v[None])[0]
    print(f"{'varlen Text-Cross':28s} rel. Fehler {((o - r).norm() / r.norm()).item():.2e}")


def vae():
    from diffusers.utils import load_image
    from diffusers.video_processor import VideoProcessor
    from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
    v = AutoencoderKLWan.from_pretrained(LC, subfolder="vae", torch_dtype=torch.float16).to(DEV)
    if "streifen" in sys.argv[1]:
        print("Streifen:", la.vae_streifen(v), flush=True)
    if "kacheln" in sys.argv[1]:
        v.enable_tiling()
        print("Kacheln an", flush=True)
    vp = VideoProcessor(vae_scale_factor=8)
    img = vp.preprocess(load_image(os.path.join(BEISPIEL, "single", "man.png")), height=544, width=736,
                        resize_mode="crop").to(DEV, torch.float16)
    x = img[:, :, None].repeat(1, 1, 13, 1, 1)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        t0 = time.time()
        z = v.encode(x).latent_dist.mode()
        torch.cuda.synchronize()
        t1 = time.time()
        y = v.decode(z, return_dict=False)[0]
        torch.cuda.synchronize()
        t2 = time.time()
    a = ((x.float().clamp(-1, 1) + 1) * 127.5).cpu().numpy()
    b = ((y.float().clamp(-1, 1) + 1) * 127.5).cpu().numpy()
    psnr = 10 * np.log10(255 ** 2 / ((a - b) ** 2).mean())
    print(f"VAE fp16: Latent {tuple(z.shape)}, kodieren {t1 - t0:.1f} s, dekodieren {t2 - t1:.1f} s, PSNR {psnr:.1f} dB, "
          f"Spitze {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, endlich {bool(torch.isfinite(y).all())}")


def ton():
    from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor
    from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
    s, sr = la.audio_laden(os.path.join(BEISPIEL, "single", "man.mp3"))
    s = s[:int(4.72 * sr)]
    p = LongCatVideoAvatarPipeline.__new__(LongCatVideoAvatarPipeline)
    w = os.path.join(AV, "whisper-large-v3")
    p.audio_encoder = get_audio_encoder(w, "avatar-v1.5").to(DEV, torch.float32)
    p.audio_feature_extractor = get_audio_feature_extractor(w, "avatar-v1.5")
    t0 = time.time()
    with torch.no_grad():
        e = p.get_audio_embedding(s, fps=25, device=DEV, sample_rate=sr, model_type="avatar-v1.5",
                                  use_loudness_norm=False)
    print(f"Whisper: Ton {len(s) / sr:.2f} s -> {tuple(e.shape)} in {time.time() - t0:.1f} s, endlich "
          f"{bool(torch.isfinite(e).all())}, Betrag {e.abs().mean().item():.3f}")


def dit():
    """Echter DiT (int8 + LoRAs) ein Durchlauf in ai2v-Form (480p-Bucket 544x736, 24 Latent-Frames): Zeit gesamt,
    je Block (Synchronisierung), mit und ohne LoRAs. Grundlage, warum der Modell-Lauf langsamer ist als ein Block."""
    import flash_gfx906 as fg
    import w8a8
    t0 = time.time()
    m, n8 = la.dit_laden(os.path.join(AV, "base_model"), DEV)
    la.speicher_sparen(m)
    la.loras_laden(m, AV)
    print(f"DiT {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    torch.manual_seed(0)
    hs = torch.randn(1, 16, 24, 68, 92, device=DEV)
    ts = torch.full((1, 24), 900.0, device=DEV)
    ts[:, 0] = 0
    eh = torch.randn(1, 1, 512, 4096, device=DEV) * 0.1
    em = torch.zeros(1, 512, dtype=torch.int64, device=DEV)
    em[:, :51] = 1
    au = torch.randn(1, 93, 5, 5, 1280, device=DEV)
    zeiten = {}

    def vor(i):
        def f(mod, inp):
            torch.cuda.synchronize()
            zeiten[i] = time.perf_counter()
        return f

    def nach(i):
        def f(mod, inp, out):
            torch.cuda.synchronize()
            zeiten[i] = time.perf_counter() - zeiten[i]
        return f

    fg.waehle("v7")
    fg.TURBO, w8a8.AKTIV = True, True
    for lora in (True, False):
        for netz in m.lora_dict.values():
            for l in netz.loras:
                l.use_lora = lora and netz is m.lora_dict["dmd"]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            m(hs, ts, eh, em, num_cond_latents=1, audio_embs=au)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            m(hs, ts, eh, em, num_cond_latents=1, audio_embs=au)
            torch.cuda.synchronize()
            ganz = time.perf_counter() - t0
            hk = [b.register_forward_pre_hook(vor(i)) for i, b in enumerate(m.blocks)]
            hk += [b.register_forward_hook(nach(i)) for i, b in enumerate(m.blocks)]
            m(hs, ts, eh, em, num_cond_latents=1, audio_embs=au)
            for h in hk:
                h.remove()
        bz = [zeiten[i] * 1000 for i in range(len(m.blocks))]
        print(f"LoRA {'an ' if lora else 'aus'}: Durchlauf {ganz:.1f} s, Bloecke Summe {sum(bz) / 1000:.1f} s, je Block "
              f"min {min(bz):.0f} / median {sorted(bz)[len(bz) // 2]:.0f} / max {max(bz):.0f} ms, Spitze "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    fg.TURBO, w8a8.AKTIV = False, False


if __name__ == "__main__":
    flash_gfx906.pruefe_geraet(DEV)
    frei, ges = torch.cuda.mem_get_info()
    if ges - frei > 3e9:
        sys.exit(f"Karte belegt ({(ges - frei) / 1e9:.1f} GB) - Abbruch")
    teile = (sys.argv[1] if len(sys.argv) > 1 else "attn,vae,ton").split(",")
    for t in teile:
        if t not in ("streifen", "kacheln"):
            globals()[t]()
