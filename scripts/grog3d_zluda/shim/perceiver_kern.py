r"""Cross-Attention des Grog3D-Punkt-Perceivers als ein gfx906-Kernel (12.12.2026).

Eine Abfrage je Voxel gegen die gepackten Punkte dieses Voxels: q [n, 16, 64], k, v [P, 16, 64] (fp16), je Voxel die
Zeilen cu[i]..cu[i+1] von k/v. Ausgabe [n, 16, 64] = softmax(q k^T * scale) v je Voxel und Kopf.

Der bisherige Ersatz (flash_attn._aufgefuellt) fuellt jede Folge auf die groesste Laenge (bis 1024) auf und rechnet
maskierte SDPA: bei ~1,2 Mio. Punkten in 32768 Voxeln sind das 28-mal so viele Zeilen wie noetig, ~13 s je Block und
die Speicherspitze des ganzen Laufs. Hier liest ein Kernel k/v direkt ueber die Offsets:
  - eine Arbeitsgruppe (eine Welle, 64 Lanes) je Voxel; Lane = (Kopf, Viertel der Kopfbreite), haelt 16 der 64 Werte
  - je Punkt: 16 Produkte q*k je Lane, ueber die 4 Lanes des Kopfs summiert -> Score; Online-Softmax (laufendes
    Maximum, Summe und gewichtete Summe von v werden umskaliert), ein Durchgang, kein Zwischenpuffer
  - gerechnet in fp32, Ausgabe fp16
Speichergebunden (k und v je einmal lesen); die Punkte eines Voxels liegen hintereinander.

    import perceiver_kern
    out = perceiver_kern.attn(q, k, v, cu_k, scale)          # None, wenn die Form nicht passt
    perceiver_kern.block_einbauen()      # dazu: Norm und k/v-Projektion der Punkte stueckweise (spart ~7 GB Spitze)

Selbsttest und Zeiten (echte SS-Daten, falls D:\models\grog3d\aus\kern_daten\perceiver_761.pt noch liegt; der
Vergleich im echten Lauf steht in scripts\grog3d_zluda\pruefen.py):
    $env:FT_GROG_SKRIPT="shim\perceiver_kern.py"; scripts\grog3d_zluda\lauf.ps1 -Karte 0
"""
import ctypes
import os
import sys
import threading

import torch

vp = ctypes.c_void_p
KOEPFE, BREITE = 16, 64

QUELLE = r"""
typedef _Float16 f16;
typedef long long i64;
typedef float f8 __attribute__((ext_vector_type(8)));
typedef _Float16 h8 __attribute__((ext_vector_type(8), aligned(2)));
#define ZEILE 1024          /* Koepfe * Kopfbreite = 16 * 64 */

__device__ inline f8 lade8(const f16* p) { const h8 a = *(const h8*)p; return __builtin_convertvector(a, f8); }
__device__ inline float summe8(f8 t) {
    return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
}

/* Gitter n (eine Welle je Voxel). Lane = Kopf * 4 + Viertel; jede Lane haelt 16 Werte ihres Kopfs. */
extern "C" __global__ __launch_bounds__(64)
void perceiver_attn(const f16* __restrict__ Q, const f16* __restrict__ K, const f16* __restrict__ V,
                    const int* __restrict__ cu, f16* __restrict__ O, float scale) {
    const i64 seq = blockIdx.x;
    const int off = threadIdx.x * 16;
    const f16* q = Q + seq * ZEILE + off;
    const f8 q0 = lade8(q) * scale, q1 = lade8(q + 8) * scale;
    const int a = cu[seq], b = cu[seq + 1];
    f8 acc0 = (f8)(0.0f), acc1 = (f8)(0.0f);
    float m = -1.0e30f, l = 0.0f;
    for (int p = a; p < b; ++p) {
        const f16* k = K + (i64)p * ZEILE + off;
        const f16* v = V + (i64)p * ZEILE + off;
        const f8 k0 = lade8(k), k1 = lade8(k + 8);
        const f8 v0 = lade8(v), v1 = lade8(v + 8);
        float s = summe8(q0 * k0) + summe8(q1 * k1);
        s += __shfl_xor(s, 1, 64);          /* die vier Lanes eines Kopfs */
        s += __shfl_xor(s, 2, 64);
        const float mn = fmaxf(m, s);
        const float ea = expf(m - mn), eb = expf(s - mn);
        l = l * ea + eb;
        acc0 = acc0 * ea + v0 * eb;
        acc1 = acc1 * ea + v1 * eb;
        m = mn;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    f16* o = O + seq * ZEILE + off;
    *(h8*)o = __builtin_convertvector(acc0 * inv, h8);
    *(h8*)(o + 8) = __builtin_convertvector(acc1 * inv, h8);
}
"""

_lock = threading.Lock()
_k = {}
STATISTIK = {"aufrufe": 0, "punkte": 0}


def _lade():
    with _lock:
        if not _k:
            sys.path.insert(0, os.environ.get("FT_SCRIPTS", r"C:\flux-train\scripts"))
            import flash_gfx906

            hip = ctypes.CDLL("amdhip64.dll")
            hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
            code = flash_gfx906._fa.compila(QUELLE, 128)
            mod, f = vp(), vp()
            assert hip.hipModuleLoadData(ctypes.byref(mod), code) == 0
            assert hip.hipModuleGetFunction(ctypes.byref(f), mod, b"perceiver_attn") == 0
            _k.update(hip=hip, mod=mod, code=code, f=f)
        return _k


def passt(q, k, v, cu_k):
    return (q.is_cuda and q.dtype == k.dtype == v.dtype == torch.float16 and q.dim() == 3 and k.dim() == 3
            and tuple(q.shape[1:]) == tuple(k.shape[1:]) == tuple(v.shape[1:]) == (KOEPFE, BREITE)
            and k.shape[0] == v.shape[0] and cu_k.numel() == q.shape[0] + 1 and cu_k.dtype == torch.int32)


def attn(q, k, v, cu_k, scale=None):
    """q [n, 16, 64], k, v [P, 16, 64] fp16, cu_k [n + 1] int32 (aufsteigend, cu_k[-1] <= P) -> [n, 16, 64] fp16.
    None, wenn Form oder Typ nicht passen (Aufrufer nimmt dann den bisherigen Weg)."""
    if not passt(q, k, v, cu_k):
        return None
    q, k, v, cu = q.contiguous(), k.contiguous(), v.contiguous(), cu_k.contiguous()
    n = q.shape[0]
    # Der Kernel liest k/v ohne Randpruefung ueber die Offsets: vorher pruefen (auf der CPU, n + 1 Zahlen), sonst
    # liest er bei kaputten Offsets weit ausserhalb der Puffer.
    c = cu.cpu()
    if n and (int(c[0]) < 0 or int(c[-1]) > k.shape[0] or bool((c[1:] < c[:-1]).any())):
        raise ValueError(f"perceiver_kern: cu_seqlens_k ungueltig (erste {c[:4].tolist()}, letzte {int(c[-1])}, "
                         f"P = {k.shape[0]})")
    kern = _lade()
    out = torch.empty_like(q)
    if n == 0:
        return out
    args = [vp(q.data_ptr()), vp(k.data_ptr()), vp(v.data_ptr()), vp(cu.data_ptr()), vp(out.data_ptr()),
            ctypes.c_float(float(scale) if scale is not None else BREITE ** -0.5)]
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(z), vp) for z in args])
    rc = kern["hip"].hipModuleLaunchKernel(kern["f"], n, 1, 1, 64, 1, 1, 0,
                                           vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"perceiver_attn: rc={rc}")
    STATISTIK["aufrufe"] += 1
    STATISTIK["punkte"] += int(k.shape[0])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Stueckweiser Cross-Attention-Block
# ---------------------------------------------------------------------------------------------------------------------
BLOCK_STUECK = 131072   # Punkte je Abschnitt


def block_einbauen(pc=None):
    """CrossAttnBlock.forward (grog3d.models.point_conditioning) durch eine Fassung ersetzen, die Norm und k/v-
    Projektion der Punkte in Abschnitten rechnet und direkt in k/v schreibt. Der Meta-Code legt je Block die Norm
    aller Punkte in fp32 an (bei 1,2 Mio. Punkten zweimal 5 GB, dazu 2,5 GB in fp16); zusammen mit den Modellen
    reicht das an den Rand des Grafikspeichers. Gleiche Rechnung je Zeile, nur ohne die grossen Zwischentensoren.
    Greift nur, wenn der Kernel passt (eine Abfrage je Folge, 16 x 64, fp16 auf der Karte), sonst der Meta-Weg."""
    import torch.nn.functional as F

    if pc is None:
        from grog3d.models import point_conditioning as pc
    if getattr(pc.CrossAttnBlock, "_stueckweise", False):
        return
    orig = pc.CrossAttnBlock.forward

    def forward(self, q, ctx, lengths):
        heads, head_dim = self.attn.num_heads, self.attn.head_dim
        if not (q.dim() == 3 and q.shape[1] == 1 and heads == KOEPFE and head_dim == BREITE and ctx.is_cuda
                and lengths.numel() == q.shape[0] and torch.is_autocast_enabled()
                and torch.get_autocast_dtype("cuda") == torch.float16):
            return orig(self, q, ctx, lengths)
        w, b = self.attn.in_proj_weight, self.attn.in_proj_bias
        dim = heads * head_dim
        query = F.linear(self.norm_q(q), w[:dim], b[:dim]).reshape(-1, heads, head_dim)
        if query.dtype != torch.float16:
            return orig(self, q, ctx, lengths)
        P = ctx.shape[0]
        key = torch.empty(P, heads, head_dim, dtype=torch.float16, device=ctx.device)
        value = torch.empty(P, heads, head_dim, dtype=torch.float16, device=ctx.device)
        for a in range(0, P, BLOCK_STUECK):
            kv = F.linear(self.norm_kv(ctx[a:a + BLOCK_STUECK]), w[dim:], b[dim:])   # [m, 2 * dim], k | v
            key[a:a + BLOCK_STUECK] = kv[:, :dim].reshape(-1, heads, head_dim)
            value[a:a + BLOCK_STUECK] = kv[:, dim:].reshape(-1, heads, head_dim)
            del kv
        cu_k = F.pad(torch.cumsum(lengths, dim=0, dtype=torch.int32), (1, 0))
        attended = attn(query, key, value, cu_k)
        del key, value
        if attended is None:
            return orig(self, q, ctx, lengths)
        q = q + self.attn.out_proj(attended.reshape_as(q))
        return q + self.mlp(self.norm_mlp(q))

    pc.CrossAttnBlock.forward = forward
    pc.CrossAttnBlock._stueckweise = True


# ---------------------------------------------------------------------------------------------------------------------
# Selbsttest und Messung
# ---------------------------------------------------------------------------------------------------------------------
def referenz(q, k, v, cu, scale=None, dtype=torch.float64, stueck=65536):
    """softmax(q k^T * scale) v je Folge, ohne Auffuellen: Scores je Punkt, Segment-Softmax, gewichtete Summe."""
    n, P = q.shape[0], k.shape[0]
    scale = BREITE ** -0.5 if scale is None else scale
    cuc = cu.cpu().long()
    seg = torch.repeat_interleave(torch.arange(n), cuc[1:] - cuc[:-1]).to(q.device)
    qd = q.to(dtype)
    s = torch.empty(P, KOEPFE, dtype=dtype, device=q.device)
    for a in range(0, P, stueck):
        s[a:a + stueck] = (k[a:a + stueck].to(dtype) * qd[seg[a:a + stueck]]).sum(-1) * scale
    m = torch.full((n, KOEPFE), -1e30, dtype=dtype, device=q.device)
    m.scatter_reduce_(0, seg[:, None].expand(-1, KOEPFE), s, "amax")
    w = torch.exp(s - m[seg])
    l = torch.zeros(n, KOEPFE, dtype=dtype, device=q.device).index_add_(0, seg, w)
    w = w / l[seg]
    out = torch.zeros(n, KOEPFE, BREITE, dtype=dtype, device=q.device)
    for a in range(0, P, stueck):
        out.index_add_(0, seg[a:a + stueck], w[a:a + stueck, :, None] * v[a:a + stueck].to(dtype))
    return out


def main():
    import glob
    import statistics
    import time

    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    f, t = torch.cuda.mem_get_info(0)
    print(f"Perceiver-Kernel, {torch.cuda.get_device_name(0)}, frei {f / 2 ** 30:.1f} von {t / 2 ** 30:.1f} GB", flush=True)
    if f < 20 * 2 ** 30:
        raise SystemExit("Karte belegt - Abbruch")
    ok = True
    g = torch.Generator(device="cpu").manual_seed(1)
    # kuenstlich: Laengen 1..1024 gemischt, auch grosse Scores und eine leere Folge
    for n, lmax, staerke in ((1, 1, 1.0), (7, 5, 1.0), (300, 1024, 1.0), (4096, 60, 3.0), (64, 1024, 6.0)):
        laengen = torch.randint(1, lmax + 1, (n,), generator=g)
        if n > 4:
            laengen[3] = 0
        cu = torch.cat([torch.zeros(1, dtype=torch.long), laengen.cumsum(0)]).int().to(dev)
        P = int(cu[-1])
        q = (torch.randn(n, KOEPFE, BREITE, generator=g) * staerke).to(dev).half()
        k = (torch.randn(P, KOEPFE, BREITE, generator=g) * staerke).to(dev).half()
        v = torch.randn(P, KOEPFE, BREITE, generator=g).to(dev).half()
        ist = attn(q, k, v, cu).double()
        soll = referenz(q, k, v, cu)
        fehler = (ist - soll).abs().max().item()
        gut = fehler < 2e-3 and bool(torch.isfinite(ist).all())
        ok &= gut
        print(f"  kuenstlich n={n:5d} P={P:7d} Laenge bis {lmax:4d} Staerke {staerke}: max. Abweichung zur fp64-Referenz "
              f"{fehler:.1e} {'ok' if gut else 'FEHLER'}", flush=True)
    print(f"Selbsttest: {'bestanden' if ok else 'FEHLER'}", flush=True)
    ordner = os.environ.get("FT_GROG_DATEN", r"D:\models\grog3d\aus\kern_daten")
    for pfad in sorted(glob.glob(os.path.join(ordner, "perceiver_*.pt"))):
        d = torch.load(pfad)
        q, k, v, cu = (d[x].to(dev) for x in ("q", "k", "v", "cu_k"))
        n, P = q.shape[0], k.shape[0]
        lz = (cu[1:] - cu[:-1])
        ist = attn(q, k, v, cu)
        torch.cuda.synchronize()
        z = []
        for _ in range(7):
            t0 = time.perf_counter()
            attn(q, k, v, cu)
            torch.cuda.synchronize()
            z.append(time.perf_counter() - t0)
        soll = referenz(q, k, v, cu)
        alt = d["out"].to(dev).double()
        f_neu = (ist.double() - soll).abs().max().item()
        f_alt = (alt - soll).abs().max().item()
        gleich = (ist == d["out"].to(dev)).float().mean().item()
        ms = statistics.median(z) * 1e3
        print(f"{os.path.basename(pfad)}: n={n}, P={P}, Laenge {int(lz.min())}..{int(lz.max())} (Mittel "
              f"{P / n:.1f}); bisher {d['s']:.2f} s, Kernel {ms:.1f} ms ({d['s'] * 1e3 / ms:.0f}x), "
              f"{(k.numel() + v.numel()) * 2 / 2 ** 30 / (ms / 1e3):.0f} GB/s", flush=True)
        print(f"    max. Abweichung zur fp64-Referenz: Kernel {f_neu:.1e}, bisheriger Ersatz {f_alt:.1e}; "
              f"{gleich * 100:.2f} % der Werte bitgleich zum bisherigen Ersatz; Betrag bis {soll.abs().max().item():.2f}",
              flush=True)
        del d, q, k, v, ist, soll, alt
        torch.cuda.empty_cache()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
