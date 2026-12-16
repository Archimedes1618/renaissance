r"""Eigene Decode-Kernel fuer die Qwen3-Schichten von Qwen3-TTS (Talker: Breite 2048, 28 Schichten; Code-Predictor:
Breite 1024, 5 Schichten; beide GQA 16/8 Koepfe x 128, SwiGLU), 16.12.2026.

Warum: je Sprach-Frame laufen 1 Talker-Schritt und 15 Code-Predictor-Schritte. Mit PyTorch waren das ~5000 kleine
Kernel und ~420 GEMVs ueber rocBLAS, das bei M = 1 90-260 us je Aufruf braucht (MESSWERTE 4.15, ZAYA); die Karte
wartete fast nur. Hier 10 Kernel je Schicht, eigene GEMVs (Muster aus scripts\zaya_schnell.py: Wavefront je Zeile,
fp16-Gewichte, dot2), direkt ueber hipModuleLaunchKernel mit fest gebauten Argumenten gestartet (auf dem aktuellen
PyTorch-Stream, damit sie auch in einen CUDA-Graphen aufgezeichnet werden koennen).

Rechenweg je Schicht wie Qwen3: x += o_proj(attn(rope(qnorm(q)), rope(knorm(k)), v)) mit RMSNorm davor,
x += down(silu(gate) * up) mit RMSNorm davor. Residual, Normen, Softmax und RoPE in fp32; Gewichte und die Eingaben
der GEMVs fp16; K/V-Cache fp16.
"""
import ctypes
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402  (hipRTC 5.7 ueber La Ruotas compila)

vp = ctypes.c_void_p

QUELLE = r"""
typedef _Float16 f16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef long long i64;
#define INFINITY __builtin_inff()

__device__ __forceinline__ float dot8(h8 a, h8 b, float s) {
    s = __builtin_amdgcn_fdot2(__builtin_shufflevector(a, a, 0, 1), __builtin_shufflevector(b, b, 0, 1), s, false);
    s = __builtin_amdgcn_fdot2(__builtin_shufflevector(a, a, 2, 3), __builtin_shufflevector(b, b, 2, 3), s, false);
    s = __builtin_amdgcn_fdot2(__builtin_shufflevector(a, a, 4, 5), __builtin_shufflevector(b, b, 4, 5), s, false);
    s = __builtin_amdgcn_fdot2(__builtin_shufflevector(a, a, 6, 7), __builtin_shufflevector(b, b, 6, 7), s, false);
    return s;
}
__device__ __forceinline__ float wsum(float s) {
    #pragma unroll
    for (int m = 32; m > 0; m >>= 1) s += __shfl_xor(s, m, 64);
    return s;
}
__device__ __forceinline__ float wmax(float s) {
    #pragma unroll
    for (int m = 32; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor(s, m, 64));
    return s;
}
__device__ __forceinline__ float bsum(float s, float* red) {
    s = wsum(s);
    __syncthreads();
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = s;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}

/* RMSNorm (ein Block, 256 Threads, D = NV*256): X16 = fp16(w * x * rrms), optional Y32 = fp32 davon */
template <int NV>
__device__ void rmsnorm_t(const float* __restrict__ R, const float* __restrict__ NW, f16* __restrict__ X,
                          float* __restrict__ Y, float eps) {
    __shared__ float red[4];
    float v[NV], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < NV; ++j) { v[j] = R[threadIdx.x + j * 256]; ss += v[j] * v[j]; }
    const float r = rsqrtf(bsum(ss, red) / (float)(NV * 256) + eps);
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int i = threadIdx.x + j * 256;
        const float y = NW[i] * (v[j] * r);
        X[i] = (f16)y;
        if (Y) Y[i] = y;
    }
}
extern "C" __global__ __launch_bounds__(256) void rmsnorm1024(const float* R, const float* NW, f16* X, float* Y,
                                                              float eps) { rmsnorm_t<4>(R, NW, X, Y, eps); }
extern "C" __global__ __launch_bounds__(256) void rmsnorm2048(const float* R, const float* NW, f16* X, float* Y,
                                                              float eps) { rmsnorm_t<8>(R, NW, X, Y, eps); }

/* GEMV: Wavefront je Zeile, K = KV*512, x je Lane in Registern */
template <int KV>
__device__ __forceinline__ float zeile(const f16* __restrict__ W, i64 n, const h8* xr) {
    const h8* w = (const h8*)(W + n * (KV * 512));
    const int lane = threadIdx.x & 63;
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < KV; ++i) s = dot8(__builtin_nontemporal_load(w + i * 64 + lane), xr[i], s);
    return wsum(s);
}
/* modus 0: Y[n] = W x (+B);  modus 1: Y[n] += W x (Residual, fp32) */
template <int KV>
__device__ void gemv_t(const f16* __restrict__ W, const f16* __restrict__ X, float* __restrict__ Y,
                       const float* __restrict__ B, int N, int rpw, int modus) {
    h8 xr[KV];
    const int lane = threadIdx.x & 63;
    #pragma unroll
    for (int i = 0; i < KV; ++i) xr[i] = ((const h8*)X)[i * 64 + lane];
    const int n0 = (blockIdx.x * 4 + (threadIdx.x >> 6)) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const int n = n0 + r;
        if (n >= N) return;
        const float s = zeile<KV>(W, n, xr) + (B ? B[n] : 0.f);
        if (lane == 0) Y[n] = modus ? Y[n] + s : s;
    }
}
#define GEMV(NAME, KV) extern "C" __global__ __launch_bounds__(256) void NAME(const f16* W, const f16* X, float* Y, \
    const float* B, int N, int rpw, int modus) { gemv_t<KV>(W, X, Y, B, N, rpw, modus); }
GEMV(gemv_k1024, 2)
GEMV(gemv_k2048, 4)
GEMV(gemv_k3072, 6)
GEMV(gemv_k6144, 12)

/* QK-RMSNorm je Kopf (fp32) + RoPE (rotate_half, Tabellen COS/SIN [maxl,128]) fuer HQ q- und HKV k-Koepfe,
   v kopieren; Q fp16, K/V in den Cache an Position POS. Wavefront w: 0..HQ-1 q, HQ.. k, HQ+HKV.. v. */
extern "C" __global__ __launch_bounds__(256) void qk_rope(const float* __restrict__ QKV, const float* __restrict__ QN,
        const float* __restrict__ KN, const float* __restrict__ COS, const float* __restrict__ SIN,
        const int* __restrict__ POS, f16* __restrict__ Q, f16* __restrict__ KC, f16* __restrict__ VC,
        int maxl, int HQ, int HKV, float eps) {
    const int lane = threadIdx.x & 63;
    const int w = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int pos = POS[0];
    if (w >= HQ + 2 * HKV) return;
    if (w >= HQ + HKV) {
        const int g = w - HQ - HKV;
        const float* src = QKV + (HQ + HKV) * 128 + g * 128;
        f16* v = VC + ((i64)g * maxl + pos) * 128;
        v[lane] = (f16)src[lane];
        v[lane + 64] = (f16)src[lane + 64];
        return;
    }
    const bool ist_k = w >= HQ;
    const float* src = QKV + w * 128;
    const float* nw = ist_k ? KN : QN;
    float a = src[lane], b = src[lane + 64];
    const float r = rsqrtf(wsum(a * a + b * b) / 128.f + eps);
    a = nw[lane] * (a * r);
    b = nw[lane + 64] * (b * r);
    const float c = COS[(i64)pos * 128 + lane], s = SIN[(i64)pos * 128 + lane];
    const float a2 = a * c - b * s, b2 = b * c + a * s;
    if (!ist_k) {
        Q[w * 128 + lane] = (f16)a2;
        Q[w * 128 + lane + 64] = (f16)b2;
    } else {
        f16* k = KC + ((i64)(w - HQ) * maxl + pos) * 128;
        k[lane] = (f16)a2;
        k[lane + 64] = (f16)b2;
    }
}

/* Flash-Decoding: Block (q-Kopf h, Abschnitt s mit CH Keys), eine Wavefront; GQA: KV-Kopf h / RG */
#define CH 64
extern "C" __global__ __launch_bounds__(64) void attn_teil(const f16* __restrict__ Q, const f16* __restrict__ KC,
        const f16* __restrict__ VC, const int* __restrict__ POS, int maxl, int smax, int RG, float* __restrict__ PM,
        float* __restrict__ PL, float* __restrict__ PA) {
    __shared__ float qs[128];
    __shared__ float p[CH];
    const int h = blockIdx.x, s = blockIdx.y, t = threadIdx.x, g = h / RG;
    const int L = POS[0] + 1, k0 = s * CH;
    if (k0 >= L) return;
    const int k1 = min(L, k0 + CH);
    qs[t] = (float)Q[h * 128 + t];
    qs[t + 64] = (float)Q[h * 128 + t + 64];
    __syncthreads();
    float sc = -INFINITY;
    const int key = k0 + t;
    if (key < k1) {
        const h8* kr = (const h8*)(KC + ((i64)g * maxl + key) * 128);
        float d = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const h8 kv = kr[i];
            #pragma unroll
            for (int e = 0; e < 8; ++e) d += qs[i * 8 + e] * (float)kv[e];
        }
        sc = d * 0.08838834764831845f;
    }
    const float m = wmax(sc);
    const float e = key < k1 ? __expf(sc - m) : 0.f;
    p[t] = e;
    const float l = wsum(e);
    __syncthreads();
    const int d = t * 2;
    float a0 = 0.f, a1 = 0.f;
    const f16* vb = VC + ((i64)g * maxl + k0) * 128 + d;
    for (int j = 0; j < k1 - k0; ++j) {
        const h2 v = *(const h2*)(vb + j * 128);
        a0 += p[j] * (float)v[0];
        a1 += p[j] * (float)v[1];
    }
    float* pa = PA + ((i64)h * smax + s) * 128;
    pa[d] = a0; pa[d + 1] = a1;
    if (t == 0) { PM[h * smax + s] = m; PL[h * smax + s] = l; }
}
extern "C" __global__ __launch_bounds__(128) void attn_summe(const float* __restrict__ PM, const float* __restrict__ PL,
        const float* __restrict__ PA, const int* __restrict__ POS, int smax, f16* __restrict__ O) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int S = (POS[0] + 1 + CH - 1) / CH;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, PM[h * smax + s]);
    float l = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const float e = __expf(PM[h * smax + s] - M);
        l += PL[h * smax + s] * e;
        a += PA[((i64)h * smax + s) * 128 + d] * e;
    }
    O[h * 128 + d] = (f16)(a / l);
}

/* SwiGLU: A = fp16(silu(gate) * up), GU fp32 [2F] (gate | up) */
extern "C" __global__ __launch_bounds__(256) void swiglu(const float* __restrict__ GU, f16* __restrict__ A, int F) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= F) return;
    const float g = GU[i], u = GU[F + i];
    A[i] = (f16)(g / (1.f + __expf(-g)) * u);
}

extern "C" __global__ void pos_setzen(int* POS, int v) { if (threadIdx.x == 0) POS[0] = v; }
extern "C" __global__ void pos_weiter(int* POS) { if (threadIdx.x == 0) POS[0] += 1; }
"""

NAMEN = ("rmsnorm1024", "rmsnorm2048", "gemv_k1024", "gemv_k2048", "gemv_k3072", "gemv_k6144", "qk_rope", "attn_teil",
         "attn_summe", "swiglu", "pos_setzen", "pos_weiter")
_MODUL = {}


def modul():
    if "m" not in _MODUL:
        hip = ctypes.CDLL("amdhip64.dll")
        hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
        codice = flash_gfx906._fa.compila(QUELLE, 0, extra=("-std=c++17",))
        mod = vp()
        assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
        fs = {}
        for name in NAMEN:
            f = vp()
            assert hip.hipModuleGetFunction(ctypes.byref(f), mod, name.encode()) == 0, name
            fs[name] = f
        _MODUL["m"] = (hip, mod, codice, fs)
    return _MODUL["m"]


class Kern:
    """Ein Kernel mit fest gebauten Argumenten (Zeiger, int, float); Start auf dem aktuellen PyTorch-Stream."""

    def __init__(self, name, grid, block, args):
        self.hip, _, _, fs = modul()
        self.f, self.grid, self.block = fs[name], grid, block
        self._werte = []
        for a in args:
            if isinstance(a, torch.Tensor):
                self._werte.append(vp(a.data_ptr()))
            elif a is None:
                self._werte.append(vp(0))
            elif isinstance(a, float):
                self._werte.append(ctypes.c_float(a))
            else:
                self._werte.append(ctypes.c_int(int(a)))
        self._arr = (vp * len(self._werte))(*[ctypes.cast(ctypes.byref(w), vp) for w in self._werte])

    def __call__(self, strom):
        rc = self.hip.hipModuleLaunchKernel(self.f, self.grid[0], self.grid[1], 1, self.block, 1, 1, 0, strom,
                                            self._arr, None)
        if rc != 0:
            raise RuntimeError(f"Kernelstart rc={rc}")


GEMV_KV = {1024: "gemv_k1024", 2048: "gemv_k2048", 3072: "gemv_k3072", 6144: "gemv_k6144"}


def _gemv(W, X, Y, B=None, residual=False, rpw=1):
    N, K = W.shape
    return Kern(GEMV_KV[K], ((N + 4 * rpw - 1) // (4 * rpw), 1), 256, [W, X, Y, B, N, rpw, 1 if residual else 0])


class Decoder:
    """Qwen3-Decoder-Stapel fuer schrittweises Dekodieren (Batch 1) mit eigenen Kerneln. Eingabe: self.R (fp32 [D])
    setzen, schritt() rechnet alle Schichten an Position self.POS, die Schluss-Norm nach self.XN (fp16) und self.HN
    (fp32) und zaehlt POS weiter. Kopf-GEMVs (kopf(W) -> Kern) schreiben nach self.LOGITS."""

    def __init__(self, schichten, norm, cfg, device, max_len):
        D, F = cfg.hidden_size, cfg.intermediate_size
        self.hq, self.hkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        assert hd == 128 and D in (1024, 2048) and self.hq % self.hkv == 0
        eps = float(cfg.rms_norm_eps)
        self.D, self.F, self.maxl, self.dev = D, F, max_len, device
        self.smax = (max_len + 63) // 64
        nl = len(schichten)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=device, dtype=dt)  # noqa: E731
        f16 = torch.float16
        self.R, self.X, self.XN, self.HN = z(D), z(D, dt=f16), z(D, dt=f16), z(D)
        nqkv = (self.hq + 2 * self.hkv) * 128
        self.QKV, self.Q, self.O = z(nqkv), z(self.hq * 128, dt=f16), z(self.hq * 128, dt=f16)
        self.GU, self.A = z(2 * F), z(F, dt=f16)
        self.KC, self.VC = z(nl, self.hkv, max_len, 128, dt=f16), z(nl, self.hkv, max_len, 128, dt=f16)
        self.PM, self.PL, self.PA = z(self.hq, self.smax), z(self.hq, self.smax), z(self.hq, self.smax, 128)
        self.POS = torch.zeros(1, device=device, dtype=torch.int32)
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, 128, 2, dtype=torch.int64).float() / 128))
        w = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
        e = torch.cat([w, w], -1)
        self.COS, self.SIN = e.cos().to(device).contiguous(), e.sin().to(device).contiguous()
        self._halten = []
        H = lambda t: self._halten.append(t) or t  # noqa: E731
        rms = "rmsnorm1024" if D == 1024 else "rmsnorm2048"
        self.kerne = []
        for i, s in enumerate(schichten):
            a, m = s.self_attn, s.mlp
            wqkv = H(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).detach().to(f16).contiguous())
            wo = H(a.o_proj.weight.detach().to(f16).contiguous())
            wgu = H(torch.cat([m.gate_proj.weight, m.up_proj.weight]).detach().to(f16).contiguous())
            wd = H(m.down_proj.weight.detach().to(f16).contiguous())
            ln1 = H(s.input_layernorm.weight.detach().float().contiguous())
            ln2 = H(s.post_attention_layernorm.weight.detach().float().contiguous())
            qn = H(a.q_norm.weight.detach().float().contiguous())
            kn = H(a.k_norm.weight.detach().float().contiguous())
            kc, vc = self.KC[i], self.VC[i]
            self.kerne += [
                Kern(rms, (1, 1), 256, [self.R, ln1, self.X, None, eps]),
                _gemv(wqkv, self.X, self.QKV),
                Kern("qk_rope", ((self.hq + 2 * self.hkv + 3) // 4, 1), 256,
                     [self.QKV, qn, kn, self.COS, self.SIN, self.POS, self.Q, kc, vc, max_len, self.hq, self.hkv, eps]),
                Kern("attn_teil", (self.hq, self.smax), 64,
                     [self.Q, kc, vc, self.POS, max_len, self.smax, self.hq // self.hkv, self.PM, self.PL, self.PA]),
                Kern("attn_summe", (self.hq, 1), 128, [self.PM, self.PL, self.PA, self.POS, self.smax, self.O]),
                _gemv(wo, self.O, self.R, residual=True),
                Kern(rms, (1, 1), 256, [self.R, ln2, self.X, None, eps]),
                _gemv(wgu, self.X, self.GU, rpw=2),
                Kern("swiglu", ((F + 255) // 256, 1), 256, [self.GU, self.A, F]),
                _gemv(wd, self.A, self.R, residual=True),
            ]
        nw = H(norm.weight.detach().float().contiguous())
        self.k_norm = Kern(rms, (1, 1), 256, [self.R, nw, self.XN, self.HN, eps])
        self.k_weiter = Kern("pos_weiter", (1, 1), 64, [self.POS])

    def pos_setzen(self, v):
        self.POS.fill_(int(v))

    @torch.no_grad()
    def cache_uebernehmen(self, k, v, n):
        """K/V aus einem PyTorch-Prefill (qwen_tts.Stapel: k, v [Schichten, Hkv, maxl, 128] fp32, nach RoPE) fuer die
        Positionen 0..n-1 uebernehmen; POS = n."""
        self.KC[:, :, :n].copy_(k[:, :, :n])
        self.VC[:, :, :n].copy_(v[:, :, :n])
        self.POS.fill_(int(n))

    def kopf(self, W, Y, B=None, rpw=2, eingabe=None):
        """Kern fuer Y = W @ XN (+B), W fp16 [N, D] (muss am Leben gehalten werden)."""
        self._halten.append(W)
        return _gemv(W, self.XN if eingabe is None else eingabe, Y, B, rpw=rpw)

    def schritt(self, strom=None):
        """Alle Schichten an Position POS auf R, dann Schluss-Norm (XN, HN), POS += 1. Keine Synchronisation."""
        st = vp(torch.cuda.current_stream().cuda_stream) if strom is None else strom
        for k in self.kerne:
            k(st)
        self.k_norm(st)
        self.k_weiter(st)
