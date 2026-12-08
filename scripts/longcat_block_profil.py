r"""Ein LongCat-Avatar-Block (Zufallsgewichte, Block-Linears int8 wie scripts\longcat_avatar.py) in Originalgroesse:
480p-Bucket 544x736 (34x46 Token je Latent-Frame), 24 Latent-Frames (ai2v, L = 37 536), 1 Bedingungs-Frame.
Misst den ganzen Block und seine Teile (Self-Attention, Text-/Audio-Cross-Attention, FFN) mit Synchronisierung
sowie die Speicherspitze - ohne den Speicherdruck des ganzen Modells. Optional mit einer Rang-128-LoRA je Schicht.
Start: scripts\auf_karte.ps1 -Karte 1 -Skript longcat_block_profil.py [-Teile lora]
Stufenvergleich (Ausgangsstand, hd, speed, superspeed): -Teile stufen [,ballast] [,nur=speed+superspeed]"""
import os
import sys
import time

if "ohnesplit" in sys.argv[1:]:  # Allocator ohne max_split_size_mb (vor dem ersten CUDA-Zugriff)
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402
import longcat_avatar as la  # noqa: E402
from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatAvatarSingleStreamBlock  # noqa: E402

DEV = torch.device("cuda:0")
T, H, W = 24, 34, 46


def zeit(f, n=2):
    f()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def main():
    flash_gfx906.pruefe_geraet(DEV)
    frei, ges = torch.cuda.mem_get_info()
    if ges - frei > 3e9:
        sys.exit("Karte belegt - Abbruch")
    ballast = None
    if "ballast" in sys.argv[1:]:  # wie im Modell-Lauf: Speicherlimit und ~16 GB fest belegt (Gewichte der 47 anderen Bloecke)
        torch.cuda.set_per_process_memory_fraction((ges - 2.5 * 2**30) / ges, DEV)
        ballast = [torch.empty(2**30, dtype=torch.uint8, device=DEV) for _ in range(16)]
    torch.manual_seed(0)
    blk = LongCatAvatarSingleStreamBlock(4096, 32, 4, 512, enable_flashattn2=True, cp_split_hw=[1, 1], output_dim=768,
                                         audio_prenorm=False).to(DEV)
    with torch.no_grad():
        for n, p in blk.named_parameters():
            p.normal_(0, 0.02) if p.dim() > 1 else (p.fill_(1.0) if "norm" in n else p.zero_())
    n8 = 0
    for name, m in list(blk.named_modules()):
        if la.INT8_SCHICHTEN.match("blocks.0." + name + ".weight"):
            la._int8_setzen(m, m.weight.data, DEV)
            n8 += 1
    if "sparen" in sys.argv[1:]:
        print("speicher_sparen:", la.speicher_sparen(blk), flush=True)
    if "lora" in sys.argv[1:]:  # Rang-128-LoRA in fp16 wie loraB, Ausgabe in-place addiert
        for name, m in list(blk.named_modules()):
            if getattr(m, "_w8_eingebaut", False):
                d = torch.randn(128, m.in_features, device=DEV, dtype=torch.float16) * 0.01
                u = torch.randn(m.out_features, 128, device=DEV, dtype=torch.float16) * 0.01
                org = m.forward

                def fwd(x, org=org, d=d, u=u):
                    y = org(x)
                    y.add_(torch.nn.functional.linear(torch.nn.functional.linear(x.half(), d), u), alpha=0.5)
                    return y
                m.forward = fwd
    torch.cuda.empty_cache()
    L = T * H * W
    x = torch.randn(1, L, 4096, device=DEV)
    y = torch.randn(1, 51, 4096, device=DEV)
    t = torch.randn(1, T, 512, device=DEV)
    aud = torch.randn(T, 32, 768, device=DEV)
    print(f"Allocator: {os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '(Standard)')}, Ballast "
          f"{len(ballast) if ballast else 0} GB", flush=True)
    print(f"Block: {n8} Schichten int8{' + LoRA' if 'lora' in sys.argv[1:] else ''}, L {L}, Gewichte "
          f"{torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)
    for stufe, turbo in (("speed", False), ("superspeed", True)):
        flash_gfx906.waehle("v7")
        flash_gfx906.TURBO, w8a8.AKTIV = turbo, True
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            torch.cuda.reset_peak_memory_stats()
            basis = torch.cuda.memory_allocated()
            ganz = zeit(lambda: blk(x, y, t, [51], (T, H, W), 1, audio_hidden_states=aud), n=4)
            spitze = (torch.cuda.max_memory_allocated() - basis) / 2**30
            xm = torch.randn(1, L, 4096, device=DEV)
            a = zeit(lambda: blk.attn(xm, shape=(T, H, W), num_cond_latents=1))
            c = zeit(lambda: blk.cross_attn(xm, y, [51], num_cond_latents=1, shape=(T, H, W)))
            au = zeit(lambda: blk.audio_cross_attn(xm, aud, shape=(T, H, W), num_cond_latents=1))
            f = zeit(lambda: blk.ffn(xm))
        print(f"{stufe:10s} Block {ganz:7.0f} ms (x48 = {ganz * 48 / 1000:5.1f} s je Durchlauf), zusaetzliche Spitze "
              f"{spitze:.1f} GB | Self-Attn {a:.0f} ms, Text-Cross {c:.0f} ms, Audio-Cross {au:.0f} ms, FFN {f:.0f} ms",
              flush=True)
    flash_gfx906.TURBO, w8a8.AKTIV = False, False



def attn_teile():
    """Self-Attention (ai2v, 1 Bedingungs-Frame) Schritt fuer Schritt wie Attention.forward, je Teil synchronisiert."""
    flash_gfx906.pruefe_geraet(DEV)
    torch.manual_seed(0)
    blk = LongCatAvatarSingleStreamBlock(4096, 32, 4, 512, enable_flashattn2=True, cp_split_hw=[1, 1], output_dim=768,
                                         audio_prenorm=False).to(DEV)
    a = blk.attn
    with torch.no_grad():
        for n, p in a.named_parameters():
            p.normal_(0, 0.02) if p.dim() > 1 else (p.fill_(1.0) if "norm" in n else p.zero_())
    for name, m in list(a.named_modules()):
        if name in ("qkv", "proj"):
            la._int8_setzen(m, m.weight.data, DEV)
    L = T * H * W
    x = torch.randn(1, L, 4096, device=DEV)
    for stufe, turbo in (("speed", False), ("superspeed", True)):
        flash_gfx906.waehle("v7")
        flash_gfx906.TURBO, w8a8.AKTIV = turbo, True
        t = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for wdh in range(3):
                def s(name, t0=[None]):
                    torch.cuda.synchronize()
                    jetzt = time.perf_counter()
                    if t0[0] is not None and wdh > 0:
                        t[t0[0][0]] = t.get(t0[0][0], 0) + (jetzt - t0[0][1]) * 500
                    t0[0] = (name, jetzt) if name else None
                B, N, C = x.shape
                s("qkv GEMM")
                qkv = a.qkv(x)
                s("view/permute")
                q, k, v = qkv.view(B, N, 3, a.num_heads, a.head_dim).permute((2, 0, 3, 1, 4)).unbind(0)
                s("q/k RMSNorm")
                q, k = a.q_norm(q), a.k_norm(k)
                s("RoPE")
                q, k = a.rope_3d(q, k, (T, H, W), None, None)
                s("Aufteilen (contiguous)")
                nc = N // T
                qc, kc, vc = q[:, :, :nc].contiguous(), k[:, :, :nc].contiguous(), v[:, :, :nc].contiguous()
                qn = q[:, :, nc:].contiguous()
                s("Flash Bedingung")
                xc = a._process_attn(qc, kc, vc, (T, H, W))
                s("Flash Rauschen")
                xn = a._process_attn(qn, k, v, (T, H, W))
                s("cat/transpose")
                o = torch.cat([xc, xn], dim=2).contiguous().transpose(1, 2).reshape(B, N, C)
                s("proj GEMM")
                o = a.proj(o)
                s(None)
        ges = sum(t.values())
        print(f"\n=== {stufe}: Self-Attention {ges:.0f} ms ===")
        for n, v_ in t.items():
            print(f"{n:24s} {v_:7.1f} ms  {100 * v_ / ges:5.1f} %")
    flash_gfx906.TURBO, w8a8.AKTIV = False, False


if __name__ == "__main__" and "attn" in sys.argv[1:]:
    attn_teile()
    sys.exit(0)



def echt_gegen_zufall():
    """Block 0 mit echten Gewichten (aus base_model) gegen denselben Block mit Zufallsgewichten, gleiche Eingaben;
    je Teil (Self-Attn, Text-Cross, Audio-Cross, FFN) synchronisiert gemessen. superspeed."""
    import json
    from safetensors import safe_open
    flash_gfx906.pruefe_geraet(DEV)
    ordner = r"D:\models\longcat-avatar-16\base_model"
    with open(os.path.join(ordner, "diffusion_pytorch_model.safetensors.index.json"), encoding="utf-8") as f:
        karte = json.load(f)["weight_map"]
    L = T * H * W
    torch.manual_seed(0)
    x = torch.randn(1, L, 4096, device=DEV)
    y = torch.randn(1, 51, 4096, device=DEV)
    t = torch.randn(1, T, 512, device=DEV)
    aud = torch.randn(T, 32, 768, device=DEV)
    flash_gfx906.waehle("v7")
    flash_gfx906.TURBO, w8a8.AKTIV = True, True
    for art in ("zufall", "echt"):
        blk = LongCatAvatarSingleStreamBlock(4096, 32, 4, 512, enable_flashattn2=True, cp_split_hw=[1, 1],
                                             output_dim=768, audio_prenorm=False).to(DEV)
        with torch.no_grad():
            for n, p in blk.named_parameters():
                p.normal_(0, 0.02) if p.dim() > 1 else (p.fill_(1.0) if "norm" in n else p.zero_())
            if art == "echt":
                for k, teil in karte.items():
                    if k.startswith("blocks.0."):
                        with safe_open(os.path.join(ordner, teil), framework="pt", device="cpu") as f:
                            dict(blk.named_parameters())[k[len("blocks.0."):]].copy_(f.get_tensor(k).float())
        for name, m in list(blk.named_modules()):
            if la.INT8_SCHICHTEN.match("blocks.0." + name + ".weight"):
                la._int8_setzen(m, m.weight.data, DEV)
        la.speicher_sparen(blk)
        teile = {"attn": blk.attn, "cross": blk.cross_attn, "audio": blk.audio_cross_attn, "ffn": blk.ffn}
        z = {}

        def vor(n):
            def f(mod, inp, *a):
                torch.cuda.synchronize()
                z[n + "_t0"] = time.perf_counter()
            return f

        def nach(n):
            def f(mod, inp, out, *a):
                torch.cuda.synchronize()
                z[n] = z.get(n, 0) + time.perf_counter() - z[n + "_t0"]
            return f
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            blk(x, y, t, [51], (T, H, W), 1, audio_hidden_states=aud)
            hk = [m.register_forward_pre_hook(vor(n)) for n, m in teile.items()]
            hk += [m.register_forward_hook(nach(n)) for n, m in teile.items()]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(2):
                o = blk(x, y, t, [51], (T, H, W), 1, audio_hidden_states=aud)
            torch.cuda.synchronize()
            ganz = (time.perf_counter() - t0) / 2
            for h in hk:
                h.remove()
        print(f"{art:7s} Block {ganz * 1000:6.0f} ms | " + ", ".join(f"{n} {z[n] / 2 * 1000:.0f}" for n in teile)
              + f" ms | Ausgabe endlich {bool(torch.isfinite(o).all())}, |x| {o.abs().mean().item():.3g}", flush=True)
        del blk
        torch.cuda.empty_cache()
    flash_gfx906.TURBO, w8a8.AKTIV = False, False


if __name__ == "__main__" and "echt" in sys.argv[1:]:
    echt_gegen_zufall()
    sys.exit(0)


STUFEN_BLOCK = {  # Name -> (Flash, Turbo, W8A8), wie api\test_wan.py
    "Ausgangsstand": ("alt", False, False), "hd": ("v7", False, False),
    "speed": ("v7", False, True), "superspeed": ("v7", True, True)}
# Ziele der LoRAs von 1.6 je Block (Kopf von loraB\lora.safetensors) -> Anzahl lora_up-Bloecke (qkv getrennt, kv getrennt)
LORA_ZIELE = {"attn.qkv": 3, "attn.proj": 1, "cross_attn.q_linear": 1, "cross_attn.kv_linear": 2,
              "ffn.w1": 1, "ffn.w2": 1, "ffn.w3": 1}


def _block_zufall():
    torch.manual_seed(0)
    blk = LongCatAvatarSingleStreamBlock(4096, 32, 4, 512, enable_flashattn2=True, cp_split_hw=[1, 1], output_dim=768,
                                         audio_prenorm=False).to(DEV)
    with torch.no_grad():
        for n, p in blk.named_parameters():
            p.normal_(0, 0.02) if p.dim() > 1 else (p.fill_(1.0) if "norm" in n else p.zero_())
    return blk


def _lora_einbauen(blk, original):
    """Eine Rang-128-LoRA (alpha 64) je Ziel wie im Lauf (immer nur eine der beiden aktiv). original: Vorwaerts des
    Originals (Ausgabe dem Eingang folgend, nicht in-place), sonst longcat_avatar._lora_forward_fp16 wie im Lauf."""
    from longcat_video.modules.lora_utils import LoRAModule
    from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel as M
    alt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        for name, n in LORA_ZIELE.items():
            mod = blk.get_submodule(name)
            lora = LoRAModule("lora_" + name, mod, 1.0, 128, 64, n_seperate=n).to(DEV)
            with torch.no_grad():
                for p in lora.parameters():
                    p.normal_(0, 0.01)
            mod._lora = lora
            mod.org_forward = mod.forward
            mod.forward = (M._create_multi_lora_forward(None, mod, [lora]) if original
                           else la._lora_forward_fp16(None, mod, [lora]))
    finally:
        torch.set_default_dtype(alt)


def stufen_vergleich():
    """Block-Zeit je Stufe unter gleichen Bedingungen (480p-Bucket, L 37 536, Zufallsgewichte, LoRA wie im Lauf):
      Ausgangsstand  fp16-Gewichte, fp16-GEMMs ueber PyTorch, Flash "alt", Originalcode (keine Stueckelung, LoRA-Vorwaerts
                     des Originals), keine int8-Wege, keine Fusionen (LongCat hat ohnehin keine)
      hd             wie Ausgangsstand, Flash v7
      speed          wie im Lauf (api\test_avatar.py): Block-Linears int8 (W8A8), fp32-Ausgaenge, speicher_sparen,
                     LoRA fp16 in-place; Flash v7
      superspeed     wie speed, Turbo (int8-QK)
    Argumente: 'ballast' (Speicherlimit und 16 GB belegt wie im Lauf), 'nur=speed+superspeed'."""
    flash_gfx906.pruefe_geraet(DEV)
    frei, ges = torch.cuda.mem_get_info()
    if ges - frei > 3e9:
        sys.exit("Karte belegt - Abbruch")
    nur = next((a[4:].split("+") for a in sys.argv[1:] if a.startswith("nur=")), list(STUFEN_BLOCK))
    ballast = None
    if "ballast" in sys.argv[1:]:
        torch.cuda.set_per_process_memory_fraction((ges - 2.5 * 2**30) / ges, DEV)
        ballast = [torch.empty(2**30, dtype=torch.uint8, device=DEV) for _ in range(16)]
    L = T * H * W
    torch.manual_seed(1)
    x = torch.randn(1, L, 4096, device=DEV)
    y = torch.randn(1, 51, 4096, device=DEV)
    t = torch.randn(1, T, 512, device=DEV)
    aud = torch.randn(T, 32, 768, device=DEV)
    xm = torch.randn(1, L, 4096, device=DEV)
    print(f"L {L}, Ballast {len(ballast) if ballast else 0} GB, Stufen {', '.join(nur)}", flush=True)
    erg = {}
    for satz in ("fp16", "int8"):
        stufen = [s for s in nur if STUFEN_BLOCK[s][2] == (satz == "int8")]
        if not stufen:
            continue
        blk = _block_zufall()
        if satz == "fp16":
            for m in blk.modules():
                if isinstance(m, torch.nn.Linear):
                    m.half()
            _lora_einbauen(blk, original=True)
        else:
            for name, m in list(blk.named_modules()):
                if la.INT8_SCHICHTEN.match("blocks.0." + name + ".weight"):
                    la._int8_setzen(m, m.weight.data, DEV)
            for n, p in blk.named_parameters():
                if la.FP16_GEWICHTE.search(n):
                    p.data = p.data.half()
            print(f"fp32_ausgaenge {la.fp32_ausgaenge(blk)}, speicher_sparen {la.speicher_sparen(blk)}", flush=True)
            _lora_einbauen(blk, original=False)
        torch.cuda.empty_cache()
        print(f"Satz {satz}: Gewichte + LoRA {sum(p.numel() * p.element_size() for p in blk.parameters()) / 2**30:.2f}"
              f" GB (+ int8 {sum(m._w8.numel() for m in blk.modules() if hasattr(m, '_w8')) / 2**30:.2f} GB)",
              flush=True)
        for stufe in stufen:
            flash, turbo, an_w8 = STUFEN_BLOCK[stufe]
            flash_gfx906.waehle(flash)
            flash_gfx906.TURBO, w8a8.AKTIV = turbo, an_w8
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                torch.cuda.reset_peak_memory_stats()
                basis = torch.cuda.memory_allocated()
                o = blk(x, y, t, [51], (T, H, W), 1, audio_hidden_states=aud)
                endlich = bool(torch.isfinite(o).all())
                del o
                ganz = zeit(lambda: blk(x, y, t, [51], (T, H, W), 1, audio_hidden_states=aud), n=3)
                spitze = (torch.cuda.max_memory_allocated() - basis) / 2**30
                a = zeit(lambda: blk.attn(xm, shape=(T, H, W), num_cond_latents=1))
                c = zeit(lambda: blk.cross_attn(xm, y, [51], num_cond_latents=1, shape=(T, H, W)))
                au = zeit(lambda: blk.audio_cross_attn(xm, aud, shape=(T, H, W), num_cond_latents=1))
                f = zeit(lambda: blk.ffn(xm))
            erg[stufe] = ganz
            print(f"{stufe:13s} Block {ganz:7.0f} ms (x48 = {ganz * 48 / 1000:6.1f} s je Schritt, Hochrechnung), "
                  f"Spitze +{spitze:.1f} GB, endlich {endlich} | Self-Attn {a:.0f}, Text-Cross {c:.0f}, "
                  f"Audio-Cross {au:.0f}, FFN {f:.0f} ms", flush=True)
        flash_gfx906.TURBO, w8a8.AKTIV = False, False
        del blk
        torch.cuda.empty_cache()
    if "Ausgangsstand" in erg:
        print("Faktor gegen Ausgangsstand: " + ", ".join(f"{s} {erg['Ausgangsstand'] / v:.2f}x" for s, v in erg.items()),
              flush=True)


if __name__ == "__main__" and "stufen" in sys.argv[1:]:
    stufen_vergleich()
    sys.exit(0)


if __name__ == "__main__":
    main()
