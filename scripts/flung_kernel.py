r"""Fusionierte Kernel fuer FLUNG 8B (black-forest-labs/flung-8b) auf gfx906, 09.12.2026.

qk_norm_rope: wie scripts\qk_rope.py (FLUX.2), aber mit head_dim als Parameter (FLUNG: 56 Koepfe x 64). Liest q/k/v
direkt aus der qkv-Ausgabe [L, 3*H*HD] (Reihenfolge 3, H, HD wie FLUNGs view(b, n, 3, H, D)), RMSNorm je Kopf
(fp32, Skala je Dimension), RoPE in Paaren (2i, 2i+1) mit pe [L, HD/2, 2, 2] (FLUX-EmbedND), schreibt q, k und v nach
[H, L, HD] fp16. Ersetzt im Referenzcode RMSNorm (zwei fp32-Kopien) + apply_rope (fp32, reshapes) + permute:
gemessen 20,5 ms je Forward (34 Bloecke, 128 Token).

Rundungspunkte wie im Referenzcode: fp16(x * rrms), dann * Skala (dort fp16 * fp16, hier fp32 und einmal gerundet),
RoPE in fp32 ohne FMA, Ergebnis fp16. Ein Wavefront (64 Lanes) je (Token, Kopf); bei HD 64 rechnen 32 Lanes.
"""
import ctypes
import os
import sys
import threading

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402  (hipRTC 5.7 ueber La Ruotas compila)
import w8a8  # noqa: E402
import wan_fusion  # noqa: E402  (res_i8: Dequant + Gate + Residual, elementweise, passt fuer jede Breite)

_fa = flash_gfx906._fa
vp = ctypes.c_void_p

QUELLE = r"""
#pragma clang fp contract(off)
typedef _Float16 f16;
typedef long long i64;
#define HD HEAD_DIM

extern "C" __global__ __launch_bounds__(256)
void qk_norm_rope(const f16* __restrict__ SRC, i64 ld, int L, int H,
                  const float* __restrict__ SQ, const float* __restrict__ SK, const float* __restrict__ PE,
                  f16* __restrict__ Q, f16* __restrict__ K, f16* __restrict__ V) {
    const int lane = threadIdx.x & 63;
    const i64 vec = (i64)blockIdx.x * 4 + (threadIdx.x >> 6);
    if (vec >= (i64)L * H) return;                       /* ganze Wavefront gleich */
    const int l = (int)(vec / H), h = (int)(vec - (i64)(vec / H) * H);
    const bool aktiv = lane < HD / 2;
    const f16* s = SRC + (i64)l * ld + h * HD + 2 * lane;
    const i64 o = ((i64)h * L + l) * HD + 2 * lane;
    if (aktiv) *(unsigned int*)(V + o) = *(const unsigned int*)(s + 2 * H * HD);
    float f00 = 0.f, f01 = 0.f, f10 = 0.f, f11 = 0.f;
    if (aktiv) {
        const float* pe = PE + ((i64)l * (HD / 2) + lane) * 4;   /* [L][HD/2][2][2]: F[i][r][c] */
        f00 = pe[0]; f01 = pe[1]; f10 = pe[2]; f11 = pe[3];
    }
    #pragma unroll
    for (int qk = 0; qk < 2; ++qk) {
        float x0 = 0.f, x1 = 0.f;
        if (aktiv) {
            const unsigned int u = *(const unsigned int*)(s + qk * H * HD);
            x0 = (float)__builtin_bit_cast(f16, (unsigned short)(u & 0xFFFFu));
            x1 = (float)__builtin_bit_cast(f16, (unsigned short)(u >> 16));
        }
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int m = 32; m > 0; m >>= 1) ss += __shfl_xor(ss, m, 64);
        if (!aktiv) continue;
        const float r = __builtin_amdgcn_rsqf(ss * (1.0f / HD) + 1e-6f);
        const float* sc = qk ? SK : SQ;
        const f16 y0 = (f16)(x0 * r), y1 = (f16)(x1 * r);
        const f16 z0 = (f16)((float)y0 * sc[2 * lane]), z1 = (f16)((float)y1 * sc[2 * lane + 1]);
        const float a = (float)z0, b = (float)z1;
        const float p0 = f00 * a, p1 = f01 * b, p2 = f10 * a, p3 = f11 * b;
        const f16 o0 = (f16)(p0 + p1), o1 = (f16)(p2 + p3);
        const unsigned int w = (unsigned int)__builtin_bit_cast(unsigned short, o0)
                             | ((unsigned int)__builtin_bit_cast(unsigned short, o1) << 16);
        *(unsigned int*)((qk ? K : Q) + o) = w;
    }
}
"""

_lock = threading.Lock()
_k = {}


def _init(hd):
    with _lock:
        if hd in _k:
            return _k[hd]
        hip = ctypes.CDLL("amdhip64.dll")
        hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
        codice = _fa.compila(QUELLE, hd)
        mod = vp()
        assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
        f = vp()
        assert hip.hipModuleGetFunction(ctypes.byref(f), mod, b"qk_norm_rope") == 0
        _k[hd] = dict(hip=hip, mod=mod, codice=codice, f=f)
        return _k[hd]


def qk_norm_rope(qkv2d, H, hd, sq, sk, pe):
    """qkv2d [L, 3*H*hd] fp16 (letzte Dim. dicht), sq/sk Skalen [hd] fp32, pe [L, hd/2, 2, 2] fp32 dicht
    -> q, k, v je [1, H, L, hd] fp16 dicht."""
    k_ = _init(hd)
    L = qkv2d.shape[0]
    assert qkv2d.dtype == torch.float16 and qkv2d.stride(1) == 1 and qkv2d.shape[1] == 3 * H * hd
    assert pe.dtype == torch.float32 and pe.is_contiguous() and pe.shape[0] == L and hd <= 128
    q, k, v = (torch.empty(1, H, L, hd, device=qkv2d.device, dtype=torch.float16) for _ in range(3))
    args = [vp(qkv2d.data_ptr()), ctypes.c_longlong(qkv2d.stride(0)), ctypes.c_int(L), ctypes.c_int(H),
            vp(sq.data_ptr()), vp(sk.data_ptr()), vp(pe.data_ptr()), vp(q.data_ptr()), vp(k.data_ptr()),
            vp(v.data_ptr())]
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = k_["hip"].hipModuleLaunchKernel(k_["f"], (L * H + 3) // 4, 1, 1, 256, 1, 1, 0,
                                         vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"qk_norm_rope: rc={rc}")
    return q, k, v


# --- Block-Fusion (LayerNorm + Modulation + int8, SwiGLU + int8) ------------------------------------------------
QUELLE_BLOCK = r"""
#pragma clang fp contract(off)
typedef _Float16 f16;
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef long long i64;

__device__ inline unsigned int pack4(float a, float b, float c, float d, float inv) {
    int q0 = (int)__builtin_rintf(a * inv), q1 = (int)__builtin_rintf(b * inv);
    int q2 = (int)__builtin_rintf(c * inv), q3 = (int)__builtin_rintf(d * inv);
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    return ((unsigned int)q0 & 0xFFu) | (((unsigned int)q1 & 0xFFu) << 8) | (((unsigned int)q2 & 0xFFu) << 16)
         | (((unsigned int)q3 & 0xFFu) << 24);
}
__device__ inline float blocksum(float s, float* red) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    const int t = threadIdx.x;
    __syncthreads();
    if ((t & 63) == 0) red[t >> 6] = s;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}
__device__ inline float blockmax(float m, float* red) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    const int t = threadIdx.x;
    __syncthreads();
    if ((t & 63) == 0) red[t >> 6] = m;
    __syncthreads();
    return fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}

/* Walsh-Hadamard-Transformation ueber 128 Werte, normiert (1/sqrt(128)), wie w8a8.had_rot (Sylvester, natuerliche
   Reihenfolge): 32 Lanes x 4 Werte, Lane l haelt die Indizes 4l..4l+3 der Gruppe. Stufen 1 und 2 im Register,
   4..64 per __shfl_xor ueber die 32 Lanes der Gruppe. Alle Lanes der Wavefront muessen aufrufen. */
__device__ inline void fwht128(float v[4]) {
    const int lane = threadIdx.x & 31;
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[2] = a0 - a2; v[1] = a1 + a3; v[3] = a1 - a3;
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool oben = (lane & m) != 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float p = __shfl_xor(v[e], m, 64);
            v[e] = oben ? (p - v[e]) : (v[e] + p);
        }
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) v[e] *= 0.08838834764831845f;
}

/* LayerNorm (fp32, ohne Affine) * A + B -> int8 X8 + Zeilenskala SX; C Vielfaches von 4, hoechstens 12288
   (wie wan_fusion ln_ab, aber ohne die Bedingung C % 1024). FLUNG: A = 1 + scale, B = shift. */
extern "C" __global__ __launch_bounds__(256)
void ln_mod_i8(const float* __restrict__ X, int C, float eps, const float* __restrict__ A,
               const float* __restrict__ B, unsigned int* __restrict__ X8, float* __restrict__ SX, int had) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const float* x = X + row * C;
    f4 w[12];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int k = 4 * threadIdx.x + j * 1024;
        if (k < C) { w[j] = *(const f4*)(x + k); s += (w[j].x + w[j].y) + (w[j].z + w[j].w); }
    }
    const float mean = blocksum(s, red) / (float)C;
    float q = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int k = 4 * threadIdx.x + j * 1024;
        if (k < C) {
            const float a = w[j].x - mean, b = w[j].y - mean, c = w[j].z - mean, d = w[j].w - mean;
            q += (a * a + b * b) + (c * c + d * d);
        }
    }
    const float rstd = __builtin_amdgcn_rsqf(blocksum(q, red) / (float)C + eps);
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        if (j * 1024 >= C) break;  /* fuer den ganzen Block gleich */
        const int k = 4 * threadIdx.x + j * 1024;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (k < C) {
            v[0] = w[j].x; v[1] = w[j].y; v[2] = w[j].z; v[3] = w[j].w;
            #pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = (v[e] - mean) * rstd * A[k + e] + B[k + e];
        }
        if (had) fwht128(v);  /* C Vielfaches von 128: jede 32er-Gruppe ganz aktiv oder ganz leer */
        if (k < C) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) m = fmaxf(m, fabsf(v[e]));
            w[j].x = v[0]; w[j].y = v[1]; w[j].z = v[2]; w[j].w = v[3];
        }
    }
    m = blockmax(m, red);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned int* d = X8 + row * (C / 4);
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int k = 4 * threadIdx.x + j * 1024;
        if (k < C) d[k / 4] = pack4(w[j].x, w[j].y, w[j].z, w[j].w, inv);
    }
    if (threadIdx.x == 0) SX[row] = m / 127.0f;
}

/* Zeile: a = fp16(Y32[k] * SX * SW[k]), b = fp16(Y32[K + k] * SX * SW[K + k]) (ohne Bias),
   fp16(fp16(silu(a)) * b) -> int8 X8 + SXo. K Vielfaches von 4, hoechstens 16384 (FLUNG: 9600). */
extern "C" __global__ __launch_bounds__(256)
void swiglu_i8(const int* __restrict__ Y32, const float* __restrict__ SX, const float* __restrict__ SW, int K,
               unsigned int* __restrict__ X8, float* __restrict__ SXo, int had) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const float sx = SX[row];
    const int* y = Y32 + row * (i64)(2 * K);
    f4 w[16];
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (j * 1024 >= K) break;  /* fuer den ganzen Block gleich */
        const int k = 4 * threadIdx.x + j * 1024;
        float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (k < K) {
            const i4 u = *(const i4*)(y + k), g = *(const i4*)(y + K + k);
            float ua[4] = {(float)u.x, (float)u.y, (float)u.z, (float)u.w};
            float ga[4] = {(float)g.x, (float)g.y, (float)g.z, (float)g.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float a = (float)(f16)(ua[e] * sx * SW[k + e]);
                const float b = (float)(f16)(ga[e] * sx * SW[K + k + e]);
                const float si = (float)(f16)(a / (1.0f + __expf(-a)));
                r[e] = (float)(f16)(si * b);
            }
        }
        if (had) fwht128(r);  /* K Vielfaches von 128 */
        if (k < K) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) m = fmaxf(m, fabsf(r[e]));
            w[j].x = r[0]; w[j].y = r[1]; w[j].z = r[2]; w[j].w = r[3];
        }
    }
    m = blockmax(m, red);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned int* d = X8 + row * (K / 4);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int k = 4 * threadIdx.x + j * 1024;
        if (k < K) d[k / 4] = pack4(w[j].x, w[j].y, w[j].z, w[j].w, inv);
    }
    if (threadIdx.x == 0) SXo[row] = m / 127.0f;
}

/* wie swiglu_i8, aber fp16-Ausgang O [N, K] (mlp2 bleibt fp16: Ausreisser-Kanaele der SwiGLU-Ausgabe) */
extern "C" __global__ __launch_bounds__(256)
void swiglu_f16(const int* __restrict__ Y32, const float* __restrict__ SX, const float* __restrict__ SW, int K,
                f16* __restrict__ O) {
    const i64 row = blockIdx.x;
    const float sx = SX[row];
    const int* y = Y32 + row * (i64)(2 * K);
    for (int k = 4 * threadIdx.x; k < K; k += 1024) {
        const i4 u = *(const i4*)(y + k), g = *(const i4*)(y + K + k);
        float ua[4] = {(float)u.x, (float)u.y, (float)u.z, (float)u.w};
        float ga[4] = {(float)g.x, (float)g.y, (float)g.z, (float)g.w};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float a = (float)(f16)(ua[e] * sx * SW[k + e]);
            const float b = (float)(f16)(ga[e] * sx * SW[K + k + e]);
            const float si = (float)(f16)(a / (1.0f + __expf(-a)));
            O[row * K + k + e] = (f16)(si * b);
        }
    }
}
"""

_kb = {}


def _init_block():
    with _lock:
        if _kb:
            return
        hip = ctypes.CDLL("amdhip64.dll")
        hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
        codice = _fa.compila(QUELLE_BLOCK, 128)
        mod = vp()
        assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
        for n in ("ln_mod_i8", "swiglu_i8", "swiglu_f16"):
            f = vp()
            assert hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) == 0
            _kb[n] = f
        _kb.update(hip=hip, mod=mod, codice=codice)


def _starte(name, bloecke, args):
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = _kb["hip"].hipModuleLaunchKernel(_kb[name], bloecke, 1, 1, 256, 1, 1, 0,
                                          vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"{name}: rc={rc}")


def _p(t):
    return vp(t.data_ptr() if t is not None else 0)


def ln_mod_i8(x2, eps, a, b, had=False):
    """x2 [N, C] fp32 dicht, a/b [C] fp32 -> (x8 [N, C] int8, sx [N] fp32); had: vor der Quantisierung je 128 Werte
    Hadamard-rotiert (C Vielfaches von 128, passend zu w8a8.hadamard_einbauen)."""
    _init_block()
    n, C = x2.shape
    assert x2.dtype == torch.float32 and x2.is_contiguous() and C % 4 == 0 and C <= 12288
    x8 = torch.empty(n, C, device=x2.device, dtype=torch.int8)
    sx = torch.empty(n, device=x2.device, dtype=torch.float32)
    assert not had or C % 128 == 0
    _starte("ln_mod_i8", n, [_p(x2), ctypes.c_int(C), ctypes.c_float(eps), _p(a), _p(b), _p(x8), _p(sx),
                             ctypes.c_int(1 if had else 0)])
    return x8, sx


def swiglu_i8(y32, sx, sw, had=False):
    """y32 [N, 2K] int32 (GEMM von mlp[0]), sx [N], sw [2K] -> (x8 [N, K] int8, sxo [N]); had wie bei ln_mod_i8."""
    _init_block()
    n, K2 = y32.shape
    K = K2 // 2
    assert y32.dtype == torch.int32 and y32.is_contiguous() and K % 4 == 0 and K <= 16384
    x8 = torch.empty(n, K, device=y32.device, dtype=torch.int8)
    sxo = torch.empty(n, device=y32.device, dtype=torch.float32)
    assert not had or K % 128 == 0
    _starte("swiglu_i8", n, [_p(y32), _p(sx), _p(sw), ctypes.c_int(K), _p(x8), _p(sxo), ctypes.c_int(1 if had else 0)])
    return x8, sxo


def swiglu_f16(y32, sx, sw):
    """y32 [N, 2K] int32, sx [N], sw [2K] -> fp16 [N, K] (Eingang einer fp16-mlp2)."""
    _init_block()
    n, K2 = y32.shape
    K = K2 // 2
    o = torch.empty(n, K, device=y32.device, dtype=torch.float16)
    _starte("swiglu_f16", n, [_p(y32), _p(sx), _p(sw), ctypes.c_int(K), _p(o)])
    return o


def _vec(t, C):
    return t.detach().float().reshape(C).contiguous()


# Modulationsvektoren je (sigma, t_ref) und Block: Die Zeitbedingung haengt nur vom Schritt ab, und das Zeitraster des
# Samplers ist fest (64 Stufen + t = 0 fuer saubere Token). Statt je Block und Schritt zwei Modulations-Linears und
# sechs kleine Umrechnungen (~14 Kernelstarts) einmal rechnen und behalten (34 Bloecke x 6 x C fp32 = 2,9 MB je Paar).
ZEIT = [None]   # Schluessel des laufenden Forwards, gesetzt von setze_zeit (None: kein Cache)
_MOD = {}


def setze_zeit(t, t_ref):
    ZEIT[0] = (round(float(t.reshape(-1)[0]), 7), None if t_ref is None else round(float(t_ref.reshape(-1)[0]), 7))


GEFALTET = [False]


def bekannt(key):
    return (key, 0) in _MOD


def modulation_falten(modell, gen_mod, schritte=(64, 32)):
    """Modulation fuer alle Zeitpaare des Samplers vorab rechnen (64 und 32 Schritte, dazu t = 0 fuer saubere Token)
    und die Gewichte von mod1/mod2 und den Zeit-MLPs von der Karte nehmen (FLUNG 8B: 2,62 Mrd. Parameter, fp16
    5,2 GB). Die Paare entstehen wie in generation_flung.sample_block (Zeitraster, SDE-Rueckschritt in Python-floats,
    float32-Tensoren). Ein anderes Paar (andere Schrittzahl) holt die Gewichte zurueck (entfalten)."""
    device = next(modell.blocks[0].attn.qkv.parameters()).device
    C = modell.d_model
    paare = [(torch.zeros(1, 1, device=device), None)]
    for n in schritte:
        ts = gen_mod.time_grid(n, device)
        for i in range(n):
            t, t_next = ts[i], ts[i + 1]
            if float(t) > gen_mod.EPS_MIN:
                a = min(1.0, max(0.0, 1.0 - gen_mod.SDE_GAMMA * max(0.0, float(t) - float(t_next))))
                t = t.new_tensor(1.0 - a * (1.0 - float(t)))
            sigma = torch.full((1, 1), float(t), device=device, dtype=torch.float32)
            paare.append((sigma, torch.full_like(sigma, float(t_next))))
    orig = getattr(modell._time_cond, "__orig__", modell._time_cond)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for sigma, t_ref in paare:
            setze_zeit(sigma, t_ref)
            if bekannt(ZEIT[0]):
                continue
            c = orig(sigma, t_ref)
            for blk in modell.blocks:
                _modulation(blk, c, C)
    ZEIT[0] = None
    modell._gefaltete_module = [m for blk in modell.blocks for m in (blk.mod1, blk.mod2)] +         [modell.time_embed, modell.ref_time_embed]
    for m in modell._gefaltete_module:
        for lin in m.modules():
            for attr in ("_w8", "_sw", "_w8s", "_sws", "_glatt"):
                lin.__dict__.pop(attr, None)
        m.to("cpu")
    GEFALTET[0] = True
    torch.cuda.empty_cache()
    return len({k for k, _i in _MOD})


def entfalten(modell):
    """Gewichte der Modulation zurueck auf die Karte (unbekanntes Zeitpaar, z. B. andere Schrittzahl)."""
    device = next(modell.blocks[0].attn.qkv.parameters()).device
    for m in getattr(modell, "_gefaltete_module", []):
        m.to(device)
    GEFALTET[0] = False


def _modulation(blk, c, C):
    key = ZEIT[0]
    idx = getattr(blk, "_idx", None)
    if key is not None and idx is not None and (key, idx) in _MOD:
        return _MOD[(key, idx)]
    shift1, scale1, gate1 = blk.mod1(c)
    shift2, scale2, gate2 = blk.mod2(c)
    v = (_vec(1.0 + scale1.float(), C), _vec(shift1, C), _vec(gate1, C),
         _vec(1.0 + scale2.float(), C), _vec(shift2, C), _vec(gate2, C))
    if key is not None and idx is not None:
        if len(_MOD) > 34 * 600:
            _MOD.clear()
        _MOD[(key, idx)] = v
    return v


def block_fusioniert(blk, mod, x, c, pe, attn_mask=None, past_kv=None, return_kv=False):
    """FLUNG-Block mit fp32-Residual, alle Linear int8 und fusionierten Kerneln. mod = Modul des Referenzcodes
    (modeling_flung). None = nicht anwendbar (dann der PyTorch-Weg)."""
    qkv_l, proj_l, l0, l2 = blk.attn.qkv, blk.attn.proj, blk.mlp[0], blk.mlp[2]
    had = getattr(qkv_l, "_had", False)  # Hadamard-rotierte Gewichte (w8a8.hadamard_einbauen): Aktivierungen ebenso
    if any(getattr(m, "_had", False) != had for m in (proj_l, l0) + ((l2,) if hasattr(l2, "_w8") else ())):
        return None
    if not (w8a8.AKTIV and x.shape[0] == 1 and all(hasattr(m, "_w8") and m.bias is None
                                                    for m in (qkv_l, proj_l, l0)) and l2.bias is None
            and torch.is_autocast_enabled() and not torch.is_grad_enabled()
            and (c.dim() == 2 or c.shape[-2] == 1)):  # Zeitbedingung je Block (probe: zeit_einmal)
        return None
    n, C = x.shape[1], x.shape[2]
    x2 = x.float().reshape(n, C).contiguous()
    a1, b1, g1, a2, b2, g2 = _modulation(blk, c, C)
    h8, hs = ln_mod_i8(x2, mod.LN_EPS, a1, b1, had)
    qkv = wan_fusion._dequant(w8a8.gemm_i8(h8, qkv_l._w8), hs, qkv_l._sw, None)  # [n, 3C] fp16
    if not hasattr(blk, "_s_qk"):
        blk._s_qk = (blk.attn.norm.query_norm.scale.detach().float().contiguous(),
                     blk.attn.norm.key_norm.scale.detach().float().contiguous())
    q, k, v = qk_norm_rope(qkv, blk.num_heads, blk.head_dim, *blk._s_qk, pe[0, 0].contiguous())
    cur_kv = (k, v)
    if past_kv is not None:
        k = torch.cat([past_kv[0], k], dim=2)
        v = torch.cat([past_kv[1], v], dim=2)
    o = mod._sdpa(q, k, v, attn_mask).reshape(n, C)
    o = o if o.is_contiguous() else o.contiguous()
    y32, sx = w8a8.gemm_int8(w8a8.had_rot(o) if had else o.half(), proj_l._w8)
    wan_fusion._init()
    wan_fusion.res_i8(x2, y32, sx, proj_l._sw, None, g1)
    h8, hs = ln_mod_i8(x2, mod.LN_EPS, a2, b2, had)
    y0 = w8a8.gemm_i8(h8, l0._w8)
    if hasattr(l2, "_w8"):
        g8, gs = swiglu_i8(y0, hs, l0._sw, had)
        wan_fusion.res_i8(x2, w8a8.gemm_i8(g8, l2._w8), gs, l2._sw, None, g2)
    else:  # mlp2 in fp16 (Option m2fp16)
        y = l2(swiglu_f16(y0, hs, l0._sw))
        wan_fusion.res_f16(x2, y if y.is_contiguous() else y.contiguous(), g2)
    x = x2.view(1, n, C)
    return (x, cur_kv) if return_kv else x
