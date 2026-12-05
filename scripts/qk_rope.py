"""QK-Norm + RoPE als ein Kernel (05.12.2026, docs\\plan_flux2_optimierung.md Ansatz 7, Schichtfusion).

Im FLUX.2-DiT folgen auf das qkv-GEMM jedes Blocks: rearrange, RMSNorm von q und k (fp32, je Kopf ueber 128 Werte,
Skala je Dimension), Rueckwandlung nach fp16, RoPE in fp32 und wieder fp16; im Doppelblock dazu torch.cat von Text-
und Bild-q/k/v. Das sind rund 15 Kernel je Block mit fp32-Zwischentensoren; gemessen ~150 ms je Durchlauf bei
1024 px (api\\test_rest_profil.py, ~10 % in superspeed).

Dieser Kernel liest q/k/v direkt aus der qkv-Ausgabe (Zeilenabstand beliebig, z. B. das qkv-Stueck von linear1)
und schreibt q und k normiert und gedreht nach [H, L_ges, 128] fp16 ab Zeile l0, v auf Wunsch als Kopie dorthin
(Doppelblock: ersetzt die drei torch.cat). Die Rundungspunkte sind dieselben wie in PyTorch (musubi QKNorm/RMSNorm
und apply_rope): fp16(x * rrms), fp16(fp32 * scale), fp16(F00*a + F01*b) ohne FMA; nur die Summe fuer rrms hat eine
andere Reihenfolge. Ein Wavefront (64 Lanes) je (Token, Kopf), Lane i rechnet das RoPE-Paar (2i, 2i+1).

    import qk_rope
    qk_rope.anwenden(qkv2d, H, qknorm, pe, q, k, v=None, l0=0)
"""
import ctypes
import os
import sys
import threading

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402  (hipRTC 5.7 ueber La Ruotas compila)

_fa = flash_gfx906._fa
vp = ctypes.c_void_p

QUELLE = r"""
#pragma clang fp contract(off)
typedef _Float16 f16;
typedef long long i64;

extern "C" __global__ __launch_bounds__(256)
void qk_norm_rope(const f16* __restrict__ SRC, i64 ld, int L, int H,
                  const float* __restrict__ SQ, const float* __restrict__ SK, const float* __restrict__ PE,
                  f16* __restrict__ Q, f16* __restrict__ K, f16* __restrict__ V, int Lg, int l0) {
    const int lane = threadIdx.x & 63;
    const i64 vec = (i64)blockIdx.x * 4 + (threadIdx.x >> 6);
    if (vec >= (i64)L * H) return;                       /* ganze Wavefront gleich */
    const int l = (int)(vec / H), h = (int)(vec - (i64)(vec / H) * H);
    const f16* s = SRC + (i64)l * ld + h * 128 + 2 * lane;
    const i64 o = ((i64)h * Lg + (l0 + l)) * 128 + 2 * lane;
    if (V) *(unsigned int*)(V + o) = *(const unsigned int*)(s + 2 * H * 128);
    const float* pe = PE + ((i64)l * 64 + lane) * 4;    /* [L][64][2][2]: F[i][r][c] */
    const float f00 = pe[0], f01 = pe[1], f10 = pe[2], f11 = pe[3];
    #pragma unroll
    for (int qk = 0; qk < 2; ++qk) {
        const unsigned int u = *(const unsigned int*)(s + qk * H * 128);
        const f16 h0 = __builtin_bit_cast(f16, (unsigned short)(u & 0xFFFFu));
        const f16 h1 = __builtin_bit_cast(f16, (unsigned short)(u >> 16));
        const float x0 = (float)h0, x1 = (float)h1;
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int m = 32; m > 0; m >>= 1) ss += __shfl_xor(ss, m, 64);
        const float r = __builtin_amdgcn_rsqf(ss * (1.0f / 128.0f) + 1e-6f);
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


def _init():
    with _lock:
        if _k:
            return
        hip = ctypes.CDLL("amdhip64.dll")
        hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
        codice = _fa.compila(QUELLE, 128)
        mod = vp()
        assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
        f = vp()
        assert hip.hipModuleGetFunction(ctypes.byref(f), mod, b"qk_norm_rope") == 0
        _k.update(hip=hip, mod=mod, codice=codice, f=f)


def anwenden(qkv2d, H, qknorm, pe, q, k, v=None, l0=0):
    """qkv2d [L, 3*H*128] fp16 (letzte Dim. dicht, Zeilenabstand beliebig), qknorm = musubi QKNorm (Skalen fp32),
    pe [L, 64, 2, 2] fp32 dicht, q/k (und v) [H, Lg, 128] fp16 dicht: schreibt Zeilen l0 .. l0+L."""
    _init()
    L = qkv2d.shape[0]
    assert qkv2d.dtype == torch.float16 and qkv2d.stride(1) == 1 and qkv2d.shape[1] == 3 * H * 128
    assert pe.dtype == torch.float32 and pe.is_contiguous() and pe.shape[0] == L
    for t in (q, k) + ((v,) if v is not None else ()):
        assert t.dtype == torch.float16 and t.is_contiguous() and t.shape[0] == H and t.shape[2] == 128
    sq = qknorm.query_norm.scale.detach().float().contiguous()
    sk = qknorm.key_norm.scale.detach().float().contiguous()
    args = [vp(qkv2d.data_ptr()), ctypes.c_longlong(qkv2d.stride(0)), ctypes.c_int(L), ctypes.c_int(H),
            vp(sq.data_ptr()), vp(sk.data_ptr()), vp(pe.data_ptr()), vp(q.data_ptr()), vp(k.data_ptr()),
            vp(v.data_ptr() if v is not None else 0), ctypes.c_int(q.shape[1]), ctypes.c_int(l0)]
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = _k["hip"].hipModuleLaunchKernel(_k["f"], (L * H + 3) // 4, 1, 1, 256, 1, 1, 0,
                                         vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"qk_norm_rope: rc={rc}")
