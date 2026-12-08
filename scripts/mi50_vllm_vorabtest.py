"""Vorabtest (06.12.2026): Bringen unsere gfx906-Kernel aus dem Branch `performance` etwas fuer mi50-vllm
(github.com/bradgharrison/mi50-vllm, Qwen3.8-27B W8A8 GS128)? Nur Microbenchmarks auf EINER MI60 unter ZLUDA,
mit den Formen von Qwen3.8-27B je Karte bei Tensor-Parallel 2 (und 4). Kein Modell, keine Gewichte (Zufallsdaten).

Modell (config.json von curvedinf/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR, text_config):
  hidden 5120, intermediate 17408, 64 Schichten = 48 Gated-DeltaNet (linear) + 16 Full-Attention (jede 4.),
  Full-Attention: 24 Q-Koepfe, 4 KV-Koepfe, head_dim 256, attn_output_gate (q_proj liefert q und Gate je Kopf),
  q_norm/k_norm (RMSNorm mit (1 + w)), partielles RoPE (25 % = 64 von 256 Dim.), DeltaNet: 16 K-Koepfe x 128,
  48 V-Koepfe x 128. lm_head (248320 x 5120) bleibt fp16.

Teile:
  1. GEMM: fp16 (torch F.linear -> rocBLAS) gegen unseren W8A8-Pfad (scripts\\w8a8.py: Aktivierung je Token auf
     int8, rocBLAS int8x4-GEMM, Rueckskalierung nach fp16) und reines int8-GEMM, M = 1 ... 4096 Token.
  2. QK-Norm + RoPE: PyTorch eager (wie HF Qwen3-Next) gegen einen fusionierten Kernel nach dem Muster von
     scripts\\qk_rope.py, angepasst an head_dim 256 / partielles RoPE / GQA / q-Gate-Layout (neu geschrieben, nicht
     derselbe Kernel wie im FLUX-Pfad).
  3. Flash-Attention Prefill kausal (La-Ruota-Kernel mit GQA, D = 256) gegen PyTorch-SDPA (math) bei 1k/8k/32k.
GPU-Zeiten mit CUDA-Events; vor jeder Messreihe eine ~30-ms-Vorlast, damit die CPU die Aufrufe vorausstellen kann
(sonst misst man bei kleinen M die Python/ctypes-Startkosten). Die Host-Zeit je Aufruf steht getrennt daneben.

Start (Karte frei, Server aus oder auf der anderen Karte):
  powershell -File scripts\\auf_karte.ps1 -Karte 1 -Skript mi50_vllm_vorabtest.py
Ergebnis: docs\\results\\mi50_vllm_vorabtest.txt und .json
"""
import ctypes
import json
import math
import os
import statistics
import sys
import time

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
import torch  # noqa: E402

import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402

AUSDIR = os.path.join(os.path.dirname(HIER), "docs", "results")
ZEILEN = []
ERG = {"gemm": [], "qkrope": [], "flash": [], "info": {}}
vp = ctypes.c_void_p


def aus(s=""):
    print(s, flush=True)
    ZEILEN.append(s)


# ---------------------------------------------------------------- Zeitmessung
_VORLAST = {}


def vorlast():
    """~30 ms GPU-Arbeit, damit die folgenden Aufrufe in der Warteschlange liegen, bevor die GPU sie erreicht."""
    if "a" not in _VORLAST:
        _VORLAST["a"] = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    a = _VORLAST["a"]
    for _ in range(4):
        torch.mm(a, a)


def gpu_zeit(fn, ziel_ms=40.0, max_wdh=200):
    """(GPU-Zeit je Aufruf in ms, Host-Zeit je Aufruf in ms)."""
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    t1 = (time.perf_counter() - t0) * 1000
    wdh = int(max(3, min(max_wdh, ziel_ms / max(t1, 1e-3))))
    gpu, host = [], []
    for _ in range(3):
        vorlast()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        h0 = time.perf_counter()
        for _ in range(wdh):
            fn()
        h1 = time.perf_counter()
        e1.record()
        torch.cuda.synchronize()
        gpu.append(e0.elapsed_time(e1) / wdh)
        host.append((h1 - h0) * 1000 / wdh)
    return statistics.median(gpu), statistics.median(host)


# ---------------------------------------------------------------- Modellformen
HIDDEN, INTER, SCHICHTEN, N_FULL, N_LIN = 5120, 17408, 64, 16, 48
HQ, HKV, D, ROT = 24, 4, 256, 64
VOCAB = 248320
# (Name, K, N voll, geteilt entlang, Anzahl je Durchlauf)
LINEARE = [
    ("qkv Full-Attn (q+Gate, k, v)", HIDDEN, 2 * HQ * D + 2 * HKV * D, "N", N_FULL),
    ("o_proj Full-Attn", HQ * D, HIDDEN, "K", N_FULL),
    ("in_proj_qkvz DeltaNet", HIDDEN, 2 * 16 * 128 + 2 * 48 * 128, "N", N_LIN),
    ("out_proj DeltaNet", 48 * 128, HIDDEN, "K", N_LIN),
    ("gate_up MLP", HIDDEN, 2 * INTER, "N", SCHICHTEN),
    ("down MLP", INTER, HIDDEN, "K", SCHICHTEN),
]
M_LISTE = [1, 8, 64, 256, 512, 1024, 2048, 4096]


def form(k, n, teil, tp):
    return (k // tp, n) if teil == "K" else (k, n // tp)


def gemm_messen(tp):
    aus(f"\n=== GEMM je Karte bei TP{tp} (GPU-Zeit je Aufruf, ms; TF/TOPS = 2*M*K*N/Zeit) ===")
    aus(f"{'Schicht':30s} {'K':>6s} {'N':>6s} {'M':>5s} | {'fp16 ms':>8s} {'TF':>5s} | {'W8A8 ms':>8s} {'TOPS':>5s} | "
        f"{'int8-GEMM':>9s} {'TOPS':>5s} | {'Faktor':>6s} | {'GB/s fp16':>9s} {'GB/s i8':>8s} | Host ms fp16/W8A8")
    g = torch.Generator(device="cpu").manual_seed(11)
    w8a8._init()
    for name, k_voll, n_voll, teil, anz in LINEARE:
        k, n = form(k_voll, n_voll, teil, tp)
        w16 = (torch.randn(n, k, generator=g) * 0.02).half().cuda()
        w8, sw = w8a8.quant_gewicht(w16)
        for m in M_LISTE:
            x16 = torch.randn(m, k, generator=g).half().cuda()
            x8, sx = w8a8.quant_akt(x16)
            t16, h16 = gpu_zeit(lambda: torch.nn.functional.linear(x16, w16))
            t8, h8 = gpu_zeit(lambda: w8a8.linear_int8(x16, w8, sw))
            tg, _ = gpu_zeit(lambda: w8a8.gemm_i8(x8, w8))
            ops = 2.0 * m * k * n
            bw16 = (n * k * 2 + m * k * 2 + m * n * 2) / (t16 / 1000) / 1e9
            bw8 = (n * k + m * k * 2 + m * n * 2) / (t8 / 1000) / 1e9
            aus(f"{name:30s} {k:6d} {n:6d} {m:5d} | {t16:8.3f} {ops / t16 / 1e9:5.1f} | {t8:8.3f} {ops / t8 / 1e9:5.1f} | "
                f"{tg:9.3f} {ops / tg / 1e9:5.1f} | {t16 / t8:5.2f}x | {bw16:9.0f} {bw8:8.0f} | {h16:.3f}/{h8:.3f}")
            ERG["gemm"].append(dict(tp=tp, name=name, k=k, n=n, m=m, anzahl=anz, fp16_ms=t16, w8a8_ms=t8, gemm_i8_ms=tg,
                                    host_fp16_ms=h16, host_w8a8_ms=h8))
            del x16, x8, sx
        del w16, w8, sw
        torch.cuda.empty_cache()
    # lm_head (fp16, nicht quantisiert): nur fuer die TG-Hochrechnung (Prefill rechnet Logits nur fuer das letzte Token)
    n = VOCAB // tp
    w16 = (torch.randn(n, HIDDEN, generator=g) * 0.02).half().cuda()
    for m in (1, 8, 64, 128):
        x16 = torch.randn(m, HIDDEN, generator=g).half().cuda()
        t16, _ = gpu_zeit(lambda: torch.nn.functional.linear(x16, w16))
        aus(f"{'lm_head (fp16)':30s} {HIDDEN:6d} {n:6d} {m:5d} | {t16:8.3f}  ({n * HIDDEN * 2 / (t16 / 1000) / 1e9:.0f} GB/s)")
        ERG["gemm"].append(dict(tp=tp, name="lm_head", k=HIDDEN, n=n, m=m, anzahl=1, fp16_ms=t16))
    del w16
    torch.cuda.empty_cache()


def summen(tp):
    aus(f"\n--- Summe aller Linear-Schichten je Vorwaertsdurchlauf (64 Schichten, ohne lm_head), TP{tp}, je Karte ---")
    aus(f"{'M':>5s} | {'fp16 ms':>9s} | {'W8A8 ms':>9s} | {'int8-GEMM ms':>12s} | {'Faktor':>6s} | {'TOPS W8A8':>9s} | "
        f"{'ms/Token fp16':>13s} {'W8A8':>7s}")
    for m in M_LISTE:
        z = [e for e in ERG["gemm"] if e["tp"] == tp and e["m"] == m and e["name"] != "lm_head"]
        s16 = sum(e["fp16_ms"] * e["anzahl"] for e in z)
        s8 = sum(e["w8a8_ms"] * e["anzahl"] for e in z)
        sg = sum(e["gemm_i8_ms"] * e["anzahl"] for e in z)
        ops = sum(2.0 * m * e["k"] * e["n"] * e["anzahl"] for e in z)
        aus(f"{m:5d} | {s16:9.2f} | {s8:9.2f} | {sg:12.2f} | {s16 / s8:5.2f}x | {ops / s8 / 1e9:9.1f} | "
            f"{s16 / m:13.3f} {s8 / m:7.3f}")
        ERG.setdefault("summe", []).append(dict(tp=tp, m=m, fp16_ms=s16, w8a8_ms=s8, gemm_i8_ms=sg, ops=ops))


# ---------------------------------------------------------------- QK-Norm + RoPE (Qwen3-Next-Layout)
QUELLE_QK = r"""
typedef _Float16 f16;
typedef long long i64;

/* Ein Wavefront je (Token, Kopf); Kopf < H: q (aus dem q|Gate-Block, 512 Werte je Kopf), sonst k.
   RMSNorm ueber 256 Werte mit (1 + w) wie Qwen3-Next, Rundung einmal nach fp16; dann RoPE rotate_half auf den
   ersten 64 Dimensionen (Lane i < 64 haelt Element i, Partner i^32). Ausgabe tokenweise [L, H, 256] bzw. [L, G, 256]. */
extern "C" __global__ __launch_bounds__(256)
void qk_norm_rope_d256(const f16* __restrict__ SRC, i64 ld, int L, int H, int G,
                       const float* __restrict__ WQ, const float* __restrict__ WK, const float* __restrict__ CS,
                       f16* __restrict__ Q, f16* __restrict__ K) {
    const int lane = threadIdx.x & 63;
    const i64 vec = (i64)blockIdx.x * 4 + (threadIdx.x >> 6);
    const int HG = H + G;
    if (vec >= (i64)L * HG) return;                       /* ganze Wavefront gleich */
    const int l = (int)(vec / HG), h = (int)(vec - (i64)(vec / HG) * HG);
    const bool istq = h < H;
    const f16* s = SRC + (i64)l * ld + (istq ? h * 512 : H * 512 + (h - H) * 256);
    f16* d = istq ? Q + ((i64)l * H + h) * 256 : K + ((i64)l * G + (h - H)) * 256;
    const float* w = istq ? WQ : WK;
    float x[4], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { x[i] = (float)s[lane + 64 * i]; ss += x[i] * x[i]; }
    #pragma unroll
    for (int m = 32; m > 0; m >>= 1) ss += __shfl_xor(ss, m, 64);
    const float r = __builtin_amdgcn_rsqf(ss * (1.0f / 256.0f) + 1e-6f);
    float y[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = (float)(f16)(x[i] * r * (1.0f + w[lane + 64 * i]));
    const float p = __shfl_xor(y[0], 32, 64);
    const float c = CS[(i64)l * 128 + lane], sn = CS[(i64)l * 128 + 64 + lane];
    y[0] = lane < 32 ? y[0] * c - p * sn : y[0] * c + p * sn;
    #pragma unroll
    for (int i = 0; i < 4; ++i) d[lane + 64 * i] = (f16)y[i];
}
"""
_QK = {}


def qk_init():
    if _QK:
        return
    hip = ctypes.CDLL("amdhip64.dll")
    hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
    codice = flash_gfx906._fa.compila(QUELLE_QK, 128)
    mod = vp()
    assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
    f = vp()
    assert hip.hipModuleGetFunction(ctypes.byref(f), mod, b"qk_norm_rope_d256") == 0
    _QK.update(hip=hip, mod=mod, codice=codice, f=f)


def qk_fusioniert(qkv, H, G, wq, wk, cs, q, k):
    qk_init()
    L = qkv.shape[0]
    args = [vp(qkv.data_ptr()), ctypes.c_longlong(qkv.stride(0)), ctypes.c_int(L), ctypes.c_int(H), ctypes.c_int(G),
            vp(wq.data_ptr()), vp(wk.data_ptr()), vp(cs.data_ptr()), vp(q.data_ptr()), vp(k.data_ptr())]
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = _QK["hip"].hipModuleLaunchKernel(_QK["f"], (L * (H + G) + 3) // 4, 1, 1, 256, 1, 1, 0,
                                          vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"qk_norm_rope_d256: rc={rc}")


def rmsnorm_hf(x, w):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (xf * (1.0 + w.float())).to(x.dtype)


def rope_hf(x, cos, sin):
    xr, xp = x[..., :ROT], x[..., ROT:]
    x1, x2 = xr[..., :ROT // 2], xr[..., ROT // 2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return torch.cat((xr * cos + rot * sin, xp), dim=-1)


def qk_eager(qkv, H, G, wq, wk, cos, sin):
    m = qkv.shape[0]
    q = qkv[:, :H * 512].view(m, H, 512)[..., :D]
    k = qkv[:, H * 512:H * 512 + G * D].view(m, G, D)
    q, k = rmsnorm_hf(q, wq), rmsnorm_hf(k, wk)
    return rope_hf(q, cos, sin).contiguous(), rope_hf(k, cos, sin).contiguous()


def qk_kopie(qkv, H, G):
    """Ein Lese-/Schreibdurchgang ueber q und k (Untergrenze fuer jeden ungefusionierten Einzelschritt)."""
    m = qkv.shape[0]
    return qkv[:, :H * 512].view(m, H, 512)[..., :D].contiguous(), qkv[:, H * 512:H * 512 + G * D].contiguous()


def qkrope_messen(tp):
    H, G = HQ // tp, HKV // tp
    aus(f"\n=== QK-Norm + RoPE je Full-Attn-Schicht, TP{tp} ({H} q-Koepfe, {G} kv-Koepfe, D 256, RoPE 64 Dim.) ===")
    aus(f"{'M':>5s} | {'eager ms':>9s} | {'fusioniert ms':>13s} | {'1 Durchgang ms':>14s} | {'Faktor':>6s} | "
        f"{'x16 Schichten: eager':>20s} {'fus.':>7s} | Fehler fus. vs eager (max / rel L2)")
    g = torch.Generator(device="cpu").manual_seed(3)
    wq = (torch.randn(D, generator=g) * 0.1).cuda()
    wk = (torch.randn(D, generator=g) * 0.1).cuda()
    inv = 1.0 / (10_000_000.0 ** (torch.arange(0, ROT, 2).float() / ROT))
    for m in M_LISTE:
        breite = H * 512 + 2 * G * D
        qkv = (torch.randn(m, breite, generator=g) * 2).half().cuda()
        pos = torch.arange(m).float() + 1000.0
        fr = torch.outer(pos, inv)
        emb = torch.cat((fr, fr), dim=-1)
        cos32, sin32 = emb.cos(), emb.sin()
        cos, sin = cos32.half().cuda()[:, None, :], sin32.half().cuda()[:, None, :]
        cs = torch.cat((cos32, sin32), dim=-1).contiguous().cuda()
        q = torch.empty(m, H, D, device="cuda", dtype=torch.float16)
        k = torch.empty(m, G, D, device="cuda", dtype=torch.float16)
        qk_fusioniert(qkv, H, G, wq, wk, cs, q, k)
        qe, ke = qk_eager(qkv, H, G, wq, wk, cos, sin)
        torch.cuda.synchronize()
        dd = torch.cat(((q.float() - qe.float()).flatten(), (k.float() - ke.float()).flatten()))
        ref = torch.cat((qe.float().flatten(), ke.float().flatten()))
        fmax, frel = dd.abs().max().item(), (dd.norm() / ref.norm()).item()
        te, _ = gpu_zeit(lambda: qk_eager(qkv, H, G, wq, wk, cos, sin))
        tf, _ = gpu_zeit(lambda: qk_fusioniert(qkv, H, G, wq, wk, cs, q, k))
        tk, _ = gpu_zeit(lambda: qk_kopie(qkv, H, G))
        aus(f"{m:5d} | {te:9.4f} | {tf:13.4f} | {tk:14.4f} | {te / tf:5.1f}x | {te * N_FULL:20.3f} {tf * N_FULL:7.3f} | "
            f"{fmax:.2e} / {frel:.2e}")
        ERG["qkrope"].append(dict(tp=tp, m=m, eager_ms=te, fus_ms=tf, kopie_ms=tk, fehler_max=fmax, fehler_rel=frel))
        del qkv, q, k, qe, ke
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- Flash Prefill kausal
def flash_messen(tp):
    H, G = HQ // tp, HKV // tp
    aus(f"\n=== Flash-Attention Prefill kausal, TP{tp} ({H} q-Koepfe, {G} kv-Koepfe, D 256; FLOPs = 2*S^2*D*H) ===")
    aus(f"{'S':>6s} | {'La Ruota ms':>11s} {'TF':>5s} | {'SDPA math ms':>12s} {'TF':>5s} | {'Faktor':>6s} | "
        f"{'x16 Schichten fus.':>18s} | Fehler vs SDPA (max / rel L2)")
    g = torch.Generator(device="cpu").manual_seed(4)
    for s in (1024, 8192, 32768):
        q = torch.randn(1, H, s, D, generator=g).half().cuda()
        k = torch.randn(1, G, s, D, generator=g).half().cuda()
        v = torch.randn(1, G, s, D, generator=g).half().cuda()
        fl = 2.0 * s * s * D * H
        try:
            tf, _ = gpu_zeit(lambda: flash_gfx906._fa.avanti(q, k, v, True), ziel_ms=200, max_wdh=20)
            o, _ = flash_gfx906._fa.avanti(q, k, v, True)
        except Exception as e:  # noqa: BLE001
            aus(f"{s:6d} | La Ruota FEHLER: {e}")
            continue
        ts, fmax, frel = None, None, None
        if s <= 8192:
            kr, vr = k.repeat_interleave(H // G, dim=1), v.repeat_interleave(H // G, dim=1)
            sd = lambda: torch.nn.functional.scaled_dot_product_attention(q, kr, vr, is_causal=True)
            try:
                ts, _ = gpu_zeit(sd, ziel_ms=200, max_wdh=10)
                orf = sd()
                d_ = (o.float() - orf.float())
                fmax, frel = d_.abs().max().item(), (d_.norm() / orf.float().norm()).item()
                del orf
            except Exception as e:  # noqa: BLE001
                aus(f"         SDPA bei {s}: {type(e).__name__}")
            del kr, vr
        sdt = f"{ts:12.2f} {fl / ts / 1e9:5.1f}" if ts else f"{'–':>12s} {'':5s}"
        fak = f"{ts / tf:5.2f}x" if ts else "   – "
        fe = f"{fmax:.2e} / {frel:.2e}" if fmax is not None else "–"
        aus(f"{s:6d} | {tf:11.2f} {fl / tf / 1e9:5.1f} | {sdt} | {fak} | {tf * N_FULL:18.1f} | {fe}")
        ERG["flash"].append(dict(tp=tp, s=s, fa_ms=tf, sdpa_ms=ts, fehler_max=fmax, fehler_rel=frel))
        del q, k, v, o
        torch.cuda.empty_cache()


def chunk_messen(tp):
    """Chunked Prefill wie in vLLM (max-num-batched-tokens 4095): ein Chunk mit 4096 Queries gegen den schon
    vorhandenen KV-Kontext. Der Hauptteil ist nicht kausal (alle Queries gegen alle frueheren Keys); der kausale
    Rest (Chunk gegen sich selbst) ist bei langen Prompts klein. Gemessen wird der nicht-kausale Teil mit
    Sk = vorhandener Kontext; FLOPs = 4 * Sq * Sk * D * H."""
    H, G = HQ // tp, HKV // tp
    sq = 4096
    aus(f"\n=== Chunk-Prefill: {sq} Queries gegen Sk Keys, nicht kausal, TP{tp} ({H} q-/{G} kv-Koepfe, D 256) ===")
    aus(f"{'Sk':>7s} | {'La Ruota ms':>11s} {'TF':>5s}")
    g = torch.Generator(device="cpu").manual_seed(5)
    q = torch.randn(1, H, sq, D, generator=g).half().cuda()
    for sk in (6144, 25600, 51200, 105472):
        k = torch.randn(1, G, sk, D, generator=g).half().cuda()
        v = torch.randn(1, G, sk, D, generator=g).half().cuda()
        fl = 4.0 * sq * sk * D * H
        t, _ = gpu_zeit(lambda: flash_gfx906._fa.avanti(q, k, v, False), ziel_ms=200, max_wdh=20)
        aus(f"{sk:7d} | {t:11.2f} {fl / t / 1e9:5.1f}")
        ERG.setdefault("chunk", []).append(dict(tp=tp, sq=sq, sk=sk, ms=t, tflops=fl / t / 1e9))
        del k, v
        torch.cuda.empty_cache()
    del q
    torch.cuda.empty_cache()


def bandbreite():
    x = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    t, _ = gpu_zeit(lambda: y.copy_(x), ziel_ms=100, max_wdh=20)
    bw = 2 * x.numel() / (t / 1000) / 1e9
    aus(f"Kopierbandbreite (512 MiB lesen + schreiben): {bw:.0f} GB/s")
    ERG["info"]["kopie_gbs"] = bw
    del x, y
    torch.cuda.empty_cache()


def main():
    torch.cuda.set_device(0)
    flash_gfx906.pruefe_geraet(torch.device("cuda:0"))
    aus(f"mi50-vllm-Vorabtest, {torch.cuda.get_device_name(0)}, torch {torch.__version__}, "
        f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')}, {time.strftime('%Y-%m-%d %H:%M')}")
    ERG["info"].update(geraet=torch.cuda.get_device_name(0), torch=torch.__version__, zeit=time.strftime("%Y-%m-%d %H:%M"))
    teile = [t for a in sys.argv[1:] for t in a.split(",") if t] or ["bw", "gemm", "qk", "flash", "chunk"]
    if "bw" in teile:
        bandbreite()
    for tp in (2, 4):
        if "gemm" in teile:
            gemm_messen(tp)
            summen(tp)
    for tp in (2, 4):
        if "qk" in teile:
            qkrope_messen(tp)
    if "flash" in teile:
        flash_messen(2)
    for tp in (2, 4):
        if "chunk" in teile:
            chunk_messen(tp)
    os.makedirs(AUSDIR, exist_ok=True)
    name = "mi50_vllm_vorabtest" + ("" if teile == ["bw", "gemm", "qk", "flash", "chunk"] else "_" + "_".join(teile))
    with open(os.path.join(AUSDIR, name + ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(ZEILEN) + "\n")
    with open(os.path.join(AUSDIR, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(ERG, fh, indent=1)


if __name__ == "__main__":
    main()
