r"""Submanifold-Sparse-Faltung 3x3x3 fuer Grog3D auf gfx906: Gather-Kernel + GEMM (12.12.2026).

out[i, co] = sum_v sum_ci W[co, v, ci] * feats[karte[i, v], ci]  (karte[i, v] = -1: kein Nachbar), + bias.

Der bisherige Ersatz (flex_gemm.ops.spconv) rechnet je Kernel-Versatz einzeln: Gather feats[idx], fp16-GEMM mit
K = Ci, Wandlung nach fp32 und index_add - 27-mal vier Durchgaenge ueber Zwischentensoren, bei kleinen K schlecht
ausgelastete GEMMs. Shape-Decoder: 40 Aufrufe, 8,0 s.

Hier:
  - sp_gather: ein Kernel schreibt fuer einen Zeilenabschnitt und eine Gruppe von G Versaetzen den im2col-Puffer
    X [Zeilen, G * Ci] (fp16) direkt aus der Nachbarkarte (int32), fehlende Nachbarn als Nullen
  - ein fp16-GEMM je Gruppe mit K = G * Ci ueber rocBLAS (torch.matmul), 15-18 TF bei grossen K
  - sp_acc: die Gruppenergebnisse in fp32 aufsummieren (ein Kernel, out32 += float(y)); bei G = 27 entfaellt das
Zeilenabschnitte halten den Puffer unter STUECK_BYTES. Die Gruppengroesse G bestimmt die Rundung: innerhalb eines
GEMM summiert rocBLAS in fp16, die Gruppen werden in fp32 addiert (G = 1 entspricht der Rundung des bisherigen
Ersatzes).

    import spconv_kern
    out = spconv_kern.conv(feats, neighbor_cache, weight, bias)     # None, wenn Form oder Typ nicht passen

Stand nach der Messung im echten Lauf (scripts\grog3d_zluda\pruefen.py, Beispiel room): ueber alle 40 Faltungen des
Shape-Decoders kein Gewinn (3,12 s gegen 3,11 s des bisherigen Wegs), darum in flex_gemm.ops.spconv in der
Voreinstellung aus. Der bisherige Weg rechnet nur vorhandene Nachbarn; hier stehen fehlende als Nullen im Puffer.

Selbsttest auf kuenstlichen Daten (der Vergleich im echten Lauf steht in scripts\grog3d_zluda\pruefen.py):
    $env:FT_GROG_SKRIPT="shim\spconv_kern.py"; scripts\grog3d_zluda\lauf.ps1 -Karte 0
"""
import ctypes
import os
import sys
import threading

import torch

vp = ctypes.c_void_p
GRUPPE = int(os.environ.get("FT_GROG_SPCONV_GRUPPE", "27"))
STUECK_BYTES = 2 ** 30

QUELLE = r"""
typedef _Float16 f16;
typedef long long i64;
typedef float f8 __attribute__((ext_vector_type(8)));
typedef _Float16 h8 __attribute__((ext_vector_type(8), aligned(2)));

/* X[r, g * Ci + c] = F[karte[(r0 + r) * V + v0 + g], c] oder 0. 8 Werte je Thread, total8 = Zeilen * G * Ci / 8. */
extern "C" __global__ __launch_bounds__(256)
void sp_gather(const f16* __restrict__ F, const int* __restrict__ karte, f16* __restrict__ X, int Ci, int V, int v0,
               int G, i64 r0, i64 total8) {
    const i64 e = (i64)blockIdx.x * 256 + threadIdx.x;
    if (e >= total8) return;
    const int c8 = Ci / 8, je = G * c8;
    const i64 r = e / je;
    const int rest = (int)(e - r * je), g = rest / c8, c = (rest - g * c8) * 8;
    const int idx = karte[(r0 + r) * V + v0 + g];
    h8 w = (h8)((f16)0.0f);
    if (idx >= 0) w = *(const h8*)(F + (i64)idx * Ci + c);
    *(h8*)(X + e * 8) = w;
}

/* O[i] += (float)Y[i], 8 Werte je Thread */
extern "C" __global__ __launch_bounds__(256)
void sp_acc(const f16* __restrict__ Y, float* __restrict__ O, i64 total8) {
    const i64 e = (i64)blockIdx.x * 256 + threadIdx.x;
    if (e >= total8) return;
    const h8 y = *(const h8*)(Y + e * 8);
    f8* o = (f8*)(O + e * 8);
    *o = *o + __builtin_convertvector(y, f8);
}

/* Y[i] = (f16)(O[i] + B[i % Co]), 8 Werte je Thread; Co Vielfaches von 8 */
extern "C" __global__ __launch_bounds__(256)
void sp_aus(const float* __restrict__ O, const float* __restrict__ B, f16* __restrict__ Y, int Co, i64 total8) {
    const i64 e = (i64)blockIdx.x * 256 + threadIdx.x;
    if (e >= total8) return;
    f8 o = *(const f8*)(O + e * 8);
    if (B) o = o + *(const f8*)(B + (int)((e * 8) % Co));
    *(h8*)(Y + e * 8) = __builtin_convertvector(o, h8);
}
"""

_lock = threading.Lock()
_k = {}
_gewichte = {}
STATISTIK = {"aufrufe": 0, "gather_s": 0.0, "gemm_s": 0.0}


def _lade():
    with _lock:
        if not _k:
            sys.path.insert(0, os.environ.get("FT_SCRIPTS", r"C:\flux-train\scripts"))
            import flash_gfx906

            hip = ctypes.CDLL("amdhip64.dll")
            hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
            code = flash_gfx906._fa.compila(QUELLE, 128)
            mod = vp()
            assert hip.hipModuleLoadData(ctypes.byref(mod), code) == 0
            for n in ("sp_gather", "sp_acc", "sp_aus"):
                f = vp()
                assert hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) == 0
                _k[n] = f
            _k.update(hip=hip, mod=mod, code=code)
        return _k


def _starte(name, total8, args):
    k = _lade()
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(z), vp) for z in args])
    rc = k["hip"].hipModuleLaunchKernel(k[name], int((total8 + 255) // 256), 1, 1, 256, 1, 1, 0,
                                        vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"{name}: rc={rc}")


def karte32(cache):
    """Nachbarkarte als int32 [N, V] (dicht), einmal je Karte gewandelt und dort abgelegt."""
    k = cache.get("karte32") if isinstance(cache, dict) else None
    if k is None:
        nm = cache["neighbor_map"]
        # der Gather-Kernel liest ohne Randpruefung: Indizes einmal je Karte pruefen
        if nm.numel() and (int(nm.max()) >= nm.shape[0] or int(nm.min()) < -1):
            raise ValueError(f"spconv_kern: Nachbarkarte ungueltig (min {int(nm.min())}, max {int(nm.max())}, "
                             f"N = {nm.shape[0]})")
        k = nm.to(torch.int32).contiguous()
        if isinstance(cache, dict):
            cache["karte32"] = k
    return k


def _gewicht(weight, G):
    """Gewicht [Co, Kw, Kh, Kd, Ci] -> Liste der Gruppen [Co, G * Ci] fp16 (einmal je Gewicht und Gruppengroesse)."""
    key = (weight.data_ptr(), tuple(weight.shape), G)
    w = _gewichte.get(key)
    if w is None:
        Co, V, Ci = weight.shape[0], weight.shape[1] * weight.shape[2] * weight.shape[3], weight.shape[4]
        W = weight.detach().reshape(Co, V, Ci).to(torch.float16)
        w = [W[:, v0:v0 + G].reshape(Co, -1).contiguous() for v0 in range(0, V, G)]
        _gewichte[key] = w
    return w


def passt(feats, weight):
    return (feats.is_cuda and feats.dtype == torch.float16 and feats.dim() == 2 and weight.dim() == 5
            and feats.shape[1] == weight.shape[4] and feats.shape[1] % 8 == 0 and weight.shape[0] % 8 == 0
            and feats.shape[0] > 0)


def conv(feats, cache, weight, bias=None, gruppe=None, stueck_bytes=None):
    """feats [N, Ci] fp16, cache mit 'neighbor_map' [N, V], weight [Co, Kw, Kh, Kd, Ci] -> [N, Co] fp16.
    None, wenn Form oder Typ nicht passen (Aufrufer nimmt dann den bisherigen Weg)."""
    if not passt(feats, weight):
        return None
    G = GRUPPE if gruppe is None else gruppe
    feats = feats.contiguous()
    N, Ci = feats.shape
    Co = weight.shape[0]
    V = weight.shape[1] * weight.shape[2] * weight.shape[3]
    G = max(1, min(G, V))
    karte = karte32(cache)
    if karte.shape[0] != N or karte.shape[1] != V:
        raise ValueError(f"spconv_kern: Nachbarkarte {tuple(karte.shape)} passt nicht zu N = {N}, V = {V}")
    wg = _gewicht(weight, G)
    zeilen = min(N, max(1, (stueck_bytes or STUECK_BYTES) // (G * Ci * 2)))
    out = torch.empty(N, Co, dtype=torch.float16, device=feats.device)
    b16 = None if bias is None else bias.detach().to(torch.float16)
    b32 = None if bias is None else bias.detach().float().contiguous()
    einzeln = len(wg) == 1
    # Puffer je Aufruf einmal anlegen und fuer alle Abschnitte und Gruppen wiederverwenden: wechselnde Groessen
    # blieben sonst im Zwischenspeicher von PyTorch liegen, und ZLUDA weicht bei vollem Grafikspeicher ohne
    # Fehlermeldung in den Hauptspeicher aus.
    x = torch.empty(zeilen, G * Ci, dtype=torch.float16, device=feats.device)
    y = acc = None
    if not einzeln:
        y = torch.empty(zeilen, Co, dtype=torch.float16, device=feats.device)
        acc = torch.empty(zeilen, Co, dtype=torch.float32, device=feats.device)
    for r0 in range(0, N, zeilen):
        r1 = min(N, r0 + zeilen)
        m = r1 - r0
        if not einzeln:
            acc[:m].zero_()
        for i, w in enumerate(wg):
            g = w.shape[1] // Ci
            xs = x.view(-1)[:m * g * Ci].view(m, g * Ci)
            _starte("sp_gather", m * g * Ci // 8,
                    [vp(feats.data_ptr()), vp(karte.data_ptr()), vp(xs.data_ptr()), ctypes.c_int(Ci), ctypes.c_int(V),
                     ctypes.c_int(i * G), ctypes.c_int(g), ctypes.c_longlong(r0), ctypes.c_longlong(m * g * Ci // 8)])
            if einzeln:
                torch.matmul(xs, w.t(), out=out[r0:r1])
                if b16 is not None:
                    out[r0:r1].add_(b16)   # beide Summanden fp16: eine Rundung, wie (float + float) -> fp16
            else:
                torch.matmul(xs, w.t(), out=y[:m])
                _starte("sp_acc", m * Co // 8, [vp(y.data_ptr()), vp(acc.data_ptr()), ctypes.c_longlong(m * Co // 8)])
        if not einzeln:
            ziel = out[r0:r1]
            _starte("sp_aus", m * Co // 8, [vp(acc.data_ptr()), vp(b32.data_ptr() if b32 is not None else 0),
                                           vp(ziel.data_ptr()), ctypes.c_int(Co), ctypes.c_longlong(m * Co // 8)])
    del x, y, acc
    STATISTIK["aufrufe"] += 1
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Selbsttest und Messung
# ---------------------------------------------------------------------------------------------------------------------
def referenz(feats, karte, weight, bias, dtype=torch.float32, stueck=262144):
    """Dieselbe Summe je Versatz in fp32 (bzw. fp64)."""
    Co, V, Ci = weight.shape[0], weight.shape[1] * weight.shape[2] * weight.shape[3], weight.shape[4]
    W = weight.reshape(Co, V, Ci).to(dtype)
    N = feats.shape[0]
    out = torch.zeros(N, Co, dtype=dtype, device=feats.device)
    fpad = torch.cat([feats.to(dtype), torch.zeros(1, Ci, dtype=dtype, device=feats.device)])
    for r0 in range(0, N, stueck):
        idx = karte[r0:r0 + stueck].long()
        idx = torch.where(idx < 0, torch.full_like(idx, N), idx)
        for v in range(V):
            out[r0:r0 + stueck] += fpad[idx[:, v]] @ W[:, v].t()
    if bias is not None:
        out += bias.to(dtype)
    return out


def main():
    import glob
    import statistics
    import time

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from flex_gemm.ops import spconv

    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    f, t = torch.cuda.mem_get_info(0)
    print(f"Sparse-Faltung, {torch.cuda.get_device_name(0)}, frei {f / 2 ** 30:.1f} von {t / 2 ** 30:.1f} GB", flush=True)
    if f < 20 * 2 ** 30:
        raise SystemExit("Karte belegt - Abbruch")
    spconv.KERN = False   # 'bisher' = der Weg ohne diesen Kernel
    ok = True
    g = torch.Generator(device="cpu").manual_seed(2)
    for res, anteil, Ci, Co in ((12, 0.3, 64, 64), (20, 0.1, 128, 32), (9, 1.0, 8, 16), (24, 0.05, 256, 256)):
        occ = torch.rand(res, res, res, generator=g) < anteil
        c = torch.argwhere(occ)
        coords = torch.cat([torch.zeros_like(c[:, :1]), c], 1).int().to(dev)
        N = coords.shape[0]
        feats = torch.randn(N, Ci, generator=g).to(dev).half()
        weight = (torch.randn(Co, 3, 3, 3, Ci, generator=g) / (27 * Ci) ** 0.5).to(dev).half()
        bias = torch.randn(Co, generator=g).to(dev).half()
        shape = torch.Size([1, Ci, res, res, res])
        alt, cache = spconv.sparse_submanifold_conv3d(feats, coords, shape, weight, bias)
        soll = referenz(feats, cache["neighbor_map"], weight, bias, torch.float64)
        zeile = f"  kuenstlich N={N:6d} Ci={Ci:3d} Co={Co:3d}: bisher {(alt.double() - soll).abs().max().item():.1e}"
        for G in (1, 3, 9, 27):
            ist = conv(feats, cache, weight, bias, gruppe=G, stueck_bytes=2 ** 20)
            fehler = (ist.double() - soll).abs().max().item()
            gut = fehler < 0.02 * soll.abs().max().item() + 1e-3 and bool(torch.isfinite(ist).all())
            ok &= gut
            zeile += f" | G={G}: {fehler:.1e}{'' if gut else ' FEHLER'}"
        print(zeile + f"  (Betrag bis {soll.abs().max().item():.2f})", flush=True)
    print(f"Selbsttest: {'bestanden' if ok else 'FEHLER'}", flush=True)
    ordner = os.environ.get("FT_GROG_DATEN", r"D:\models\grog3d\aus\kern_daten")
    for pfad in sorted(glob.glob(os.path.join(ordner, "spconv_*.pt"))):
        d = torch.load(pfad)
        feats, coords, weight = d["feats"].to(dev), d["coords"].to(dev), d["weight"].to(dev)
        bias = None if d["bias"] is None else d["bias"].to(dev)
        shape = torch.Size(d["shape"])
        N, Ci, Co = feats.shape[0], feats.shape[1], weight.shape[0]
        alt, cache = spconv.sparse_submanifold_conv3d(feats, coords, shape, weight, bias)

        def zeit(fn, n=3):
            fn()
            torch.cuda.synchronize()
            z = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                z.append(time.perf_counter() - t0)
            return statistics.median(z)
        t_alt = zeit(lambda: spconv.sparse_submanifold_conv3d(feats, coords, shape, weight, bias, cache))
        soll = referenz(feats, cache["neighbor_map"], weight, bias)
        skala = soll.abs().max().item()
        rms = soll.float().pow(2).mean().sqrt().item()
        tf = 2.0 * N * 27 * Ci * Co / 1e12
        zeile = (f"{os.path.basename(pfad)}: N={N}, Ci={Ci}, Co={Co}, {tf:.2f} TFLOP; bisher {t_alt * 1e3:7.1f} ms, "
                 f"Fehler-RMS {((alt.float() - soll).pow(2).mean().sqrt().item() / rms):.1e}")
        for G in (1, 3, 9, 27):
            t_neu = zeit(lambda: conv(feats, cache, weight, bias, gruppe=G))
            ist = conv(feats, cache, weight, bias, gruppe=G)
            zeile += (f" | G={G}: {t_neu * 1e3:7.1f} ms ({tf / t_neu:4.1f} TF), "
                      f"RMS {((ist.float() - soll).pow(2).mean().sqrt().item() / rms):.1e}, "
                      f"max {((ist.float() - soll).abs().max().item() / skala):.1e}")
            del ist
        print(zeile, flush=True)
        del d, feats, coords, weight, alt, soll, cache
        _gewichte.clear()
        torch.cuda.empty_cache()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
