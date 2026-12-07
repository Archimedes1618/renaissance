r"""Vorabtest Wan (07.12.2026): unsere gfx906-Bausteine in den Formen von Wan 2.2-TI2V-5B und Wan 2.1/2.2-14B, ohne Modell.
  attn  - Self-Attention (nicht kausal, D=128) mit Flash "alt" (Stand 24.11.), v7 und Turbo; Cross-Attention gegen 512
          Text-Token. Token je Durchlauf: 5B 720p (1280x704, VAE 16x16x4, Patch 2x2): 33 Frames -> 9x22x40 = 7920,
          121 Frames -> 31x22x40 = 27280; 14B 480p (832x480, VAE 8x8x4, Patch 2x2): 81 Frames -> 21x30x52 = 32760.
  gemm  - Linear mit Bias (Wan hat Bias ueberall): fp16 (torch F.linear -> rocBLAS) gegen W8A8 (scripts\w8a8.py).
  sdpa  - Vergleich ohne unsere Kernel: PyTorch-SDPA (Math) in Query-Bloecken.
  conv  - CausalConv3d 3x3x3 des Video-VAE-Decoders (Wan 2.2-VAE, dec_dim 256) unter ZLUDA (kein MIOpen):
          F.conv3d gegen Shift-Faltung (27 GEMMs auf Ausschnitten, wie vae_schnell fuer 2D).
Start: scripts\mi50_vllm_vorabtest.ps1 -Karte 1 -Skript wan_vorabtest.py [-Teile attn,gemm,conv]
Ergebnis: Ausgabe und docs\results\wan_vorabtest.json"""
import json
import os
import statistics
import sys
import time

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402

AUS = os.path.join(os.path.dirname(HIER), "docs", "results", "wan_vorabtest.json")
ERG = {"attn": [], "gemm": [], "conv": [], "sdpa": []}


def aus(s=""):
    print(s, flush=True)


def gpu_zeit(fn, ziel_ms=300.0, max_wdh=50):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    t1 = (time.perf_counter() - t0) * 1000
    wdh = int(max(2, min(max_wdh, ziel_ms / max(t1, 1e-3))))
    z = []
    for _ in range(3):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(wdh):
            fn()
        e1.record()
        torch.cuda.synchronize()
        z.append(e0.elapsed_time(e1) / wdh)
    return statistics.median(z)


# ------------------------------------------------------------------------------------------------- Attention
FAELLE_ATTN = [("5B 720p 33 Frames", 7920, 24), ("5B 720p 121 Frames", 27280, 24), ("14B 480p 81 Frames", 32760, 40)]


def attn_messen():
    import flash_turbo
    aus("\n=== Self-Attention nicht kausal, D 128 (FLOPs 4*L^2*D*H) ===")
    aus(f"{'Fall':22s} {'L':>6s} {'H':>3s} | {'alt ms':>8s} {'TF':>5s} | {'v7 ms':>8s} {'TF':>5s} | {'Turbo ms':>8s} {'TF':>5s}"
        f" | {'Cross v7 ms':>11s} | rel. Fehler v7/Turbo gegen alt")
    g = torch.Generator(device="cpu").manual_seed(7)
    for name, L, H in FAELLE_ATTN:
        q = (torch.randn(1, H, L, 128, generator=g) * 0.5).half().cuda()
        k = (torch.randn(1, H, L, 128, generator=g) * 0.5).half().cuda()
        v = torch.randn(1, H, L, 128, generator=g).half().cuda()
        fl = 4.0 * L * L * 128 * H
        z, o = {}, {}
        for var in ("alt", "v7"):
            flash_gfx906.waehle(var)
            flash_gfx906.TURBO = False
            z[var] = gpu_zeit(lambda: flash_gfx906.sdpa_fa(q, k, v), max_wdh=5)
            o[var] = flash_gfx906.sdpa_fa(q, k, v)
        flash_gfx906.TURBO = True
        z["turbo"] = gpu_zeit(lambda: flash_gfx906.sdpa_fa(q, k, v), max_wdh=5)
        o["turbo"] = flash_gfx906.sdpa_fa(q, k, v)
        flash_gfx906.TURBO = False
        ref = o["alt"].float()
        fe = [((o[x].float() - ref).norm() / ref.norm()).item() for x in ("v7", "turbo")]
        kc = (torch.randn(1, H, 512, 128, generator=g) * 0.5).half().cuda()
        vc = torch.randn(1, H, 512, 128, generator=g).half().cuda()
        zc = gpu_zeit(lambda: flash_gfx906.sdpa_fa(q, kc, vc), max_wdh=10)
        aus(f"{name:22s} {L:6d} {H:3d} | {z['alt']:8.1f} {fl / z['alt'] / 1e9:5.1f} | {z['v7']:8.1f} "
            f"{fl / z['v7'] / 1e9:5.1f} | {z['turbo']:8.1f} {fl / z['turbo'] / 1e9:5.1f} | {zc:11.2f} | "
            f"{fe[0]:.1e} / {fe[1]:.1e}")
        ERG["attn"].append(dict(fall=name, L=L, H=H, alt_ms=z["alt"], v7_ms=z["v7"], turbo_ms=z["turbo"],
                                cross_v7_ms=zc, fehler_v7=fe[0], fehler_turbo=fe[1], flops=fl))
        del q, k, v, o, ref, kc, vc
        torch.cuda.empty_cache()
    del flash_turbo


# ------------------------------------------------------------------------------------------------------ GEMM
# (Modell, M, Name, K, N, Anzahl je Block)
GEMMS = [("5B", 27280, "q/k/v/o self + q/o cross", 3072, 3072, 6), ("5B", 27280, "ffn hoch (GELU)", 3072, 14336, 1),
         ("5B", 27280, "ffn runter", 14336, 3072, 1),
         ("14B", 32760, "q/k/v/o self + q/o cross", 5120, 5120, 6), ("14B", 32760, "ffn hoch (GELU)", 5120, 13824, 1),
         ("14B", 32760, "ffn runter", 13824, 5120, 1)]


def gemm_messen():
    w8a8._init()
    aus("\n=== Linear mit Bias: fp16 (rocBLAS) gegen W8A8 (int8x4, Aktivierung je Token, inkl. Quantisierung) ===")
    aus(f"{'Modell':5s} {'Form':26s} {'M':>6s} {'K':>6s} {'N':>6s} | {'fp16 ms':>8s} {'TF':>5s} | {'W8A8 ms':>8s} "
        f"{'TOPS':>5s} | Faktor | rel. Fehler")
    g = torch.Generator(device="cpu").manual_seed(8)
    for mod, M, name, K, N, anz in GEMMS:
        x = torch.randn(M, K, generator=g).half().cuda()
        w = (torch.randn(N, K, generator=g) * K ** -0.5).half().cuda()
        b = (torch.randn(N, generator=g) * 0.1).half().cuda()
        w8, sw = w8a8.quant_gewicht(w)
        t16 = gpu_zeit(lambda: F.linear(x, w, b))
        t8 = gpu_zeit(lambda: w8a8.linear_int8(x, w8, sw, b))
        ref = F.linear(x.float(), w.float(), b.float())
        fe = ((w8a8.linear_int8(x, w8, sw, b).float() - ref).norm() / ref.norm()).item()
        fl = 2.0 * M * K * N
        aus(f"{mod:5s} {name:26s} {M:6d} {K:6d} {N:6d} | {t16:8.2f} {fl / t16 / 1e9:5.1f} | {t8:8.2f} "
            f"{fl / t8 / 1e9:5.1f} | {t16 / t8:5.2f}x | {fe:.1e}")
        ERG["gemm"].append(dict(modell=mod, form=name, M=M, K=K, N=N, anzahl=anz, fp16_ms=t16, w8a8_ms=t8, fehler=fe,
                                flops=fl))
        del x, w, b, w8, sw, ref
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ conv3d VAE
# Wan 2.2-VAE-Decoder (dec_dim 256 -> Stufen 1024/1024/512/256, Ausgabe 12 Kanaele = 3 x 2x2 Patch): Latent 720p
# 44x80; die letzte Stufe rechnet auf 352x640. CausalConv3d mit Cache: T_ein = T + 2 (T = 1 bzw. 4 Frames je Chunk).
CONVS = [("Stufe 0: 1024 ch, 44x80", 1024, 1024, 44, 80, 1), ("Stufe 1: 1024 ch, 88x160", 1024, 1024, 88, 160, 2),
         ("Stufe 2: 512 ch, 176x320", 512, 512, 176, 320, 4), ("Stufe 3: 256 ch, 352x640", 256, 256, 352, 640, 4)]


def conv_shift(x, w):
    """3x3x3-Faltung (stride 1, zeitlich ohne Padding = kausal vorgepolstert, raeumlich padding 1) als 27 GEMMs."""
    co, ci = w.shape[:2]
    b, _, t, h, wd = x.shape
    to = t - 2
    xp = F.pad(x, (1, 1, 1, 1))
    y = torch.zeros(co, to * h * wd, device=x.device, dtype=torch.float32)
    for dt in range(3):
        for dy in range(3):
            for dx in range(3):
                a = xp[0, :, dt:dt + to, dy:dy + h, dx:dx + wd].reshape(ci, -1)
                y += torch.mm(w[:, :, dt, dy, dx], a.contiguous()).float()
    return y.reshape(1, co, to, h, wd)


def conv_messen():
    aus("\n=== CausalConv3d 3x3x3 (VAE-Decoder Wan 2.2) unter ZLUDA ===")
    aus(f"{'Stufe':26s} {'T':>2s} | {'F.conv3d fp16 ms':>16s} {'TF':>5s} | {'F.conv3d fp32 ms':>16s} | "
        f"{'Shift fp16 ms':>13s} {'TF':>5s} | rel. Fehler Shift")
    g = torch.Generator(device="cpu").manual_seed(9)
    for name, ci, co, h, wd, t in CONVS:
        x = torch.randn(1, ci, t + 2, h, wd, generator=g).half().cuda()
        w = (torch.randn(co, ci, 3, 3, 3, generator=g) * (27 * ci) ** -0.5).half().cuda()
        fl = 2.0 * co * ci * 27 * t * h * wd
        erg = dict(stufe=name, ci=ci, co=co, h=h, w=wd, t=t, flops=fl)

        def versuch(fn, schluessel):
            try:
                ms = gpu_zeit(fn, ziel_ms=500, max_wdh=5)
                erg[schluessel] = ms
                return ms
            except Exception as e:  # noqa: BLE001
                erg[schluessel] = f"{type(e).__name__}: {str(e)[:80]}"
                torch.cuda.empty_cache()
                return None

        t16 = versuch(lambda: F.conv3d(x, w, padding=(0, 1, 1)), "conv3d_fp16_ms")
        x32, w32 = x.float(), w.float()
        t32 = versuch(lambda: F.conv3d(x32, w32, padding=(0, 1, 1)), "conv3d_fp32_ms")
        del x32, w32
        torch.cuda.empty_cache()
        ts = versuch(lambda: conv_shift(x, w), "shift_fp16_ms")
        fe = None
        if t16 is not None and ts is not None:
            r = F.conv3d(x, w, padding=(0, 1, 1)).float()
            fe = ((conv_shift(x, w) - r).norm() / r.norm()).item()
            erg["fehler_shift"] = fe
            del r
        f = lambda ms: f"{ms:16.1f}" if ms else f"{'Fehler':>16s}"  # noqa: E731
        aus(f"{name:26s} {t:2d} | {f(t16)} {fl / t16 / 1e9 if t16 else 0:5.1f} | {f(t32)} | "
            f"{ts if ts else -1:13.1f} {fl / ts / 1e9 if ts else 0:5.1f} | {fe if fe is not None else float('nan'):.1e}")
        ERG["conv"].append(erg)
        del x, w
        torch.cuda.empty_cache()


def sdpa_messen():
    """Was ohne unsere Kernel bleibt: PyTorch-SDPA (unter ZLUDA nur der Math-Weg) in Query-Bloecken, weil die volle
    Score-Matrix (H*L^2 fp16; 27280 Token: 36 GB) nicht passt. Blockgroesse so, dass die Scores ~2,7 GB belegen."""
    aus("\n=== Ohne unsere Kernel: PyTorch-SDPA (Math) in Query-Bloecken, fp16 ===")
    g = torch.Generator(device="cpu").manual_seed(7)
    for name, L, H in FAELLE_ATTN[:2]:
        q = (torch.randn(1, H, L, 128, generator=g) * 0.5).half().cuda()
        k = (torch.randn(1, H, L, 128, generator=g) * 0.5).half().cuda()
        v = torch.randn(1, H, L, 128, generator=g).half().cuda()
        blk = max(256, int(2.7e9 / (H * L * 2)) // 256 * 256)

        def lauf():
            return torch.cat([F.scaled_dot_product_attention(q[:, :, i:i + blk], k, v) for i in range(0, L, blk)], 2)

        ms = gpu_zeit(lauf, max_wdh=3)
        fl = 4.0 * L * L * 128 * H
        aus(f"{name:22s} L {L:6d} Block {blk:5d}: {ms:8.1f} ms, {fl / ms / 1e9:5.1f} TF")
        ERG.setdefault("sdpa", []).append(dict(fall=name, L=L, H=H, block=blk, ms=ms))
        del q, k, v
        torch.cuda.empty_cache()


def main():
    teile = []
    for a in sys.argv[1:]:
        teile += [t for t in a.split(",") if t]
    teile = teile or ["attn", "gemm", "conv"]
    torch.cuda.set_device(0)
    flash_gfx906.pruefe_geraet(torch.device("cuda:0"))
    aus(f"Geraet: {torch.cuda.get_device_name(0)}, Teile {teile}")
    for t in teile:
        {"attn": attn_messen, "gemm": gemm_messen, "conv": conv_messen, "sdpa": sdpa_messen}[t]()
    alt = {}
    if os.path.exists(AUS):
        with open(AUS, encoding="utf-8") as f:
            alt = json.load(f)
    for k_, v_ in ERG.items():
        if v_:
            alt[k_] = v_
    with open(AUS, "w", encoding="utf-8") as f:
        json.dump(alt, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
