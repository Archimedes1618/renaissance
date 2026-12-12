"""W8A8-Prototyp (29.11.2026): Linear-Schichten des FLUX.2-DiT mit int8-Gewichten und int8-Aktivierungen ueber
rocBLAS (rocblas_gemm_ex i8 x i8 -> i32, gepacktes int8x4-Format; ~39,6 TOPS statt ~18 TFLOPS fp16 auf gfx906,
siehe scripts\\rocblas_int8_probe.py). ZLUDA selbst lehnt int8 ab (cuBLASLt); rocBLAS wird direkt aufgerufen, auf
ZLUDAs Grafikspeicher und Stream.

  - Gewichte: je Ausgangskanal symmetrisch auf int8 (Skala max|w|/127), einmal beim ersten Gebrauch, zusaetzlich zu
    den fp32-Gewichten (~1 Byte je Parameter, ~3,9 GB fuer den DiT).
  - Aktivierungen: je Token (Zeile) dynamisch symmetrisch auf int8 (Kernel w8_quant), bei jedem Aufruf.
  - Ergebnis: int32 * s_x[Token] * s_w[Kanal] (+ Bias) -> fp16 (Kernel w8_dequant), wie autocast-fp16.
Nur ohne Gradienten und unter autocast fp16 (Praezision "mixed"); sonst laeuft die normale Linear-Schicht. LoRAs
(Forward-Hooks des API-Workers) bleiben fp16 und werden wie bisher auf das Ergebnis addiert.

    import w8a8
    w8a8.einbauen(modell)      # Linear-Schichten der Doppel-/Einzelbloecke umstellbar machen
    w8a8.AKTIV = True          # je Auftrag ein-/ausschalten

SmoothQuant (seit 02.12.2026, gemessen in api\\test_w8a8_varianten.py, MESSWERTE.md 4.5): je Eingangskanal j
s_j = max|X_j|^a / max|W_j|^(1-a) (a = 0,5, max|X_j| aus einem Kalibrierlauf); gerechnet wird (X/s) @ (W*s)^T mit
eigenem int8-Satz der geglaetteten Gewichte (_w8s, ~3,4 GB zusaetzlich). Ausreisser-Kanaele der Aktivierungen
verlieren so weniger Aufloesung (+1 bis +2 dB zu Gold).

    w8a8.glaetten_laden(modell, "kalibrierung.pt")   # nach einbauen(); Satz wird sofort quantisiert
    w8a8.GLATT = True          # je Auftrag: geglaetteten Satz statt des normalen verwenden

Eigener GEMM (seit 12.12.2026, scripts\\w8a8_gemm.py, Messwerte output\\w8a8_gemm.txt): Schichten, deren int8-Satz als
Paneele vorliegt (paneele_einbauen), rechnen ueber den eigenen Kernel statt rocBLAS; Rueckskalierung (fp16/fp32,
Bias) und in den Fusionskerneln auch Gate + Residual laufen im Epilog des GEMM, ohne int32-Zwischenbild. Bitgleich
zum rocBLAS-Weg, 3-7 % je Durchlauf. Die Paneele ersetzen das Zeilenlayout (gleicher Speicher). Nur fuer die
Bild-/Video-DiTs (viele Zeilen je GEMM); unter 256 Zeilen ist rocBLAS schneller, Sprachmodelle bleiben dabei.
FT_W8_PANEELE=0 schaltet ab (dann rechnet alles wie zuvor).

    w8a8.paneele_einbauen(modell)   # nach einbauen() und nach dem Verketten von Gewichten; liefert die Anzahl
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
AKTIV = False
GLATT = False  # SmoothQuant-Satz verwenden (nur wo glaetten_laden ihn angelegt hat)
GLATT_SCHICHTEN = 0  # Anzahl Schichten mit SmoothQuant-Satz (letzter Aufruf von glaetten_laden)
ALPHA = 0.5

# Walsh-Hadamard-Transformation ueber 128 Werte (normiert, Sylvester, natuerliche Reihenfolge wie had_rot) fuer
# Kernel, deren Threads je 4 aufeinanderfolgende Werte halten: 32 Lanes = ein 128er-Block (Lane = threadIdx.x & 31).
# Alle 32 Lanes einer Gruppe muessen aktiv sein. Braucht typedef f4 (float x4). Auch in ln_mod.py und gate_res.py.
FWHT128 = r"""
__device__ inline f4 fwht128(f4 v) {
    const int lane = threadIdx.x & 31;
    const float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v.x = a0 + a2; v.z = a0 - a2; v.y = a1 + a3; v.w = a1 - a3;
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool oben = (lane & m) != 0;
        const float px = __shfl_xor(v.x, m, 64), py = __shfl_xor(v.y, m, 64);
        const float pz = __shfl_xor(v.z, m, 64), pw = __shfl_xor(v.w, m, 64);
        v.x = oben ? px - v.x : v.x + px; v.y = oben ? py - v.y : v.y + py;
        v.z = oben ? pz - v.z : v.z + pz; v.w = oben ? pw - v.w : v.w + pw;
    }
    return v * 0.08838834764831845f;
}
"""

QUELLE = r"""
typedef _Float16 f16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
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

__device__ inline float blockmax(float m, float* red) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    const int t = threadIdx.x;
    if ((t & 63) == 0) red[t >> 6] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    return m;
}

__device__ inline f4 lade32(const float* p) { return *(const f4*)p; }
__device__ inline f4 lade16(const f16* p) {
    const unsigned int* u = (const unsigned int*)p;
    const h2 a = __builtin_bit_cast(h2, u[0]), b = __builtin_bit_cast(h2, u[1]);
    f4 r = {(float)a.x, (float)a.y, (float)b.x, (float)b.y}; return r;
}
__device__ inline f4 lade(const float* p) { return lade32(p); }
__device__ inline f4 lade(const f16* p) { return lade16(p); }
/*FWHT128*/
/* eine Zeile je Workgroup (256 Threads): X[row, 0..K) -> X8 (K/4 dword, Zeilenabstand ldq dword), SX[row]. had:
   jede 128er-Gruppe vor der Quantisierung Hadamard-rotiert (K Vielfaches von 128; ohne had genuegt K Vielfaches
   von 4). */
template <typename T>
__device__ inline void quant_zeile(const T* __restrict__ X, int K, i64 ldx, unsigned int* __restrict__ X8,
                                   float* __restrict__ SX, int had, int ldq) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const T* x = X + row * ldx;
    const f4 null = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int k = k0 + 4 * threadIdx.x;
        f4 v = k < K ? lade(x + k) : null;
        if (had) v = fwht128(v);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    m = blockmax(m, red);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned int* d = X8 + row * (i64)ldq;
    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int k = k0 + 4 * threadIdx.x;
        f4 v = k < K ? lade(x + k) : null;
        if (had) v = fwht128(v);
        if (k < K) d[k / 4] = pack4(v.x, v.y, v.z, v.w, inv);
    }
    if (threadIdx.x == 0) SX[row] = m / 127.0f;
}
extern "C" __global__ __launch_bounds__(256)
void w8_quant_f32(const float* X, int K, i64 ldx, unsigned int* X8, float* SX, int had) {
    quant_zeile(X, K, ldx, X8, SX, had, K / 4);
}
extern "C" __global__ __launch_bounds__(256)
void w8_quant_f16(const f16* X, int K, i64 ldx, unsigned int* X8, float* SX, int had) {
    quant_zeile(X, K, ldx, X8, SX, had, K / 4);
}
/* dasselbe mit eigenem Zeilenabstand des int8-Bilds (eigener GEMM: K Vielfaches von 4096 braucht K/4 + 16) */
extern "C" __global__ __launch_bounds__(256)
void w8_quant_f32_ld(const float* X, int K, i64 ldx, unsigned int* X8, float* SX, int had, int ldq) {
    quant_zeile(X, K, ldx, X8, SX, had, ldq);
}
extern "C" __global__ __launch_bounds__(256)
void w8_quant_f16_ld(const f16* X, int K, i64 ldx, unsigned int* X8, float* SX, int had, int ldq) {
    quant_zeile(X, K, ldx, X8, SX, had, ldq);
}

/* Y[i] = Y32[i] * SX[row] * SW[col] (+ B[col]) als fp16, 4 Elemente je Thread; M (Spalten) Vielfaches von 4 */
extern "C" __global__ __launch_bounds__(256)
void w8_dequant(const int* __restrict__ Y32, const float* __restrict__ SX, const float* __restrict__ SW,
                const float* __restrict__ B, int M, i64 n, f16* __restrict__ Y) {
    const i64 i = ((i64)blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= n) return;
    const i64 row = i / M;
    const int col = (int)(i - row * M);
    const i4 v = *(const i4*)(Y32 + i);
    const float sx = SX[row];
    float a = (float)v.x * sx * SW[col], b = (float)v.y * sx * SW[col + 1];
    float c = (float)v.z * sx * SW[col + 2], d = (float)v.w * sx * SW[col + 3];
    if (B) { a += B[col]; b += B[col + 1]; c += B[col + 2]; d += B[col + 3]; }
    const h2 lo = {(f16)a, (f16)b}, hi = {(f16)c, (f16)d};
    unsigned int* y = (unsigned int*)(Y + i);
    y[0] = __builtin_bit_cast(unsigned int, lo); y[1] = __builtin_bit_cast(unsigned int, hi);
}
""".replace("/*FWHT128*/", FWHT128)

ROCBLAS = os.path.join(os.environ.get("HIP_PATH") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                  "hip57", "Program Files 64", "AMD", "ROCm", "5.7"),
                       "bin", "rocblas.dll")
OP_N, OP_T, I8, I32, PACK_INT8X4 = 111, 112, 160, 162, 1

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
        for n in ("w8_quant_f32", "w8_quant_f16", "w8_quant_f32_ld", "w8_quant_f16_ld", "w8_dequant"):
            f = vp()
            assert hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) == 0
            _k[n] = f
        rb = ctypes.CDLL(ROCBLAS)
        rb.rocblas_gemm_ex.restype = ctypes.c_int
        rb.rocblas_gemm_ex.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, vp,
                                       vp, ctypes.c_int, ctypes.c_int, vp, ctypes.c_int, ctypes.c_int, vp,
                                       vp, ctypes.c_int, ctypes.c_int, vp, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int32, ctypes.c_uint32]
        h = vp()
        assert rb.rocblas_create_handle(ctypes.byref(h)) == 0
        _k.update(hip=hip, mod=mod, codice=codice, rb=rb, handle=h)


def _lancia(nome, bloecke, args):
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = _k["hip"].hipModuleLaunchKernel(_k[nome], bloecke, 1, 1, 256, 1, 1, 0,
                                         vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"{nome}: rc={rc}")


def quant_akt(x2d, had=False, abstand=0):
    """x2d [N, K] fp32/fp16, Zeilen dicht -> (int8 [N, K], Skalen [N] fp32). had: vorher je 128 Werte
    Hadamard-rotiert (wie had_rot, im selben Kernel; K Vielfaches von 128).
    abstand (Bytes, Vielfaches von 16): das int8-Bild liegt mit Zeilenabstand K + abstand im Speicher, zurueck kommt
    die Sicht [:, :K] - nur fuer den eigenen GEMM (paneel_abstand), rocBLAS braucht dichte Zeilen. Der Speicher der
    Skalen reicht bis zum naechsten Vielfachen von 256 Zeilen (der eigene GEMM liest dort ohne Randpruefung)."""
    if had and x2d.shape[1] % HAD_N:
        raise ValueError(f"quant_akt: Hadamard braucht K Vielfaches von {HAD_N} (K={x2d.shape[1]})")
    _init()
    n, k = x2d.shape
    x8 = torch.empty(n, k + abstand, device=x2d.device, dtype=torch.int8)
    sx = torch.empty(-(-n // 256) * 256, device=x2d.device, dtype=torch.float32)[:n]
    nome = "w8_quant_f32" if x2d.dtype == torch.float32 else "w8_quant_f16"
    args = [vp(x2d.data_ptr()), ctypes.c_int(k), ctypes.c_longlong(x2d.stride(0)), vp(x8.data_ptr()),
            vp(sx.data_ptr()), ctypes.c_int(1 if had else 0)]
    if abstand:
        _lancia(nome + "_ld", n, args + [ctypes.c_int((k + abstand) // 4)])
        return x8[:, :k], sx
    _lancia(nome, n, args)
    return x8, sx


# --- Hadamard-Rotation vor der int8-Quantisierung (09.12.2026, Prinzip QuaRot/SpinQuant) ---------------------------
# y = x W^T = (x H)(W H)^T fuer orthonormales, symmetrisches H = blockdiag(H_128 / sqrt(128)). Die Rotation verteilt
# einzelne Ausreisser-Kanaele ueber 128 Werte; die int8-Quantisierung je Token (Aktivierung) und je Kanal (Gewicht)
# wird dadurch genauer. Der GEMM (rocBLAS) bleibt unveraendert: Gewichte einmal rotiert, Aktivierungen vor der
# Quantisierung. Nur Schichten mit _had (hadamard_einbauen); alle anderen rechnen wie bisher.
HAD_N = 128
_H = {}


def _hadamard(n, device):
    if (n, device) not in _H:
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[(n, device)] = (h / n ** 0.5).float().to(device)
    return _H[(n, device)]


def had_rot(x2d, n=HAD_N):
    """x2d [N, K] -> fp32 [N, K], jede Zeile je n Werte mit H_n / sqrt(n) gedreht (K Vielfaches von n)."""
    N, K = x2d.shape
    with torch.autocast("cuda", enabled=False):
        return (x2d.float().reshape(N, K // n, n) @ _hadamard(n, x2d.device)).reshape(N, K)


def hadamard_einbauen(modell, praefixe):
    """Eingebaute int8-Schichten (einbauen) mit in_features % 128 == 0 auf rotierte Gewichte umstellen. Die
    fp16-Gewichte bleiben unrotiert (Rueckfallweg ohne int8 rechnet wie zuvor). Liefert die Anzahl."""
    n = 0
    with torch.no_grad():
        for name, m in modell.named_modules():
            if (getattr(m, "_w8_eingebaut", False) and name.startswith(tuple(praefixe))
                    and m.in_features % HAD_N == 0 and not getattr(m, "_had", False)):
                m._w8, m._sw = quant_gewicht(had_rot(m.weight.detach().float()))
                m._had = True
                n += 1
    torch.cuda.empty_cache()
    return n


def _glatt(modul):
    """SmoothQuant-Satz verwenden? Nicht bei rotierten Schichten (die Rotation ersetzt die Glaettung)."""
    return GLATT and hasattr(modul, "_w8s") and not getattr(modul, "_had", False)


# --- Eigener int8-GEMM (12.12.2026, scripts\w8a8_gemm.py) ------------------------------------------------------------
# Gewichte im Paneel-Layout (je 16 Zeilen K-weise verschraenkt) statt zeilenweise: gemm_i8, linear_vorquant,
# linear_int8, linear_fp32 und residual nehmen dann den eigenen Kernel. Ein Objekt der Klasse Paneele steht an der
# Stelle des int8-Tensors (modul._w8) und kennt dessen Form; alles, was nur weiterreicht, bleibt unveraendert.
PANEELE_AN = os.environ.get("FT_W8_PANEELE", "1") == "1"


class Paneele:
    """int8-Gewicht [N, K] im Layout des eigenen GEMM. pan: int32 [(ceil(N/16) * K/4 + 4), 16] (w8a8_gemm.paneele)."""

    def __init__(self, pan, n, k):
        self.pan, self.shape, self.device, self.dtype = pan, (n, k), pan.device, torch.int8

    @staticmethod
    def passt(n, k):
        return k % 64 == 0 and n % 16 == 0

    @staticmethod
    def aus_zeilen(w8):
        import w8a8_gemm
        return Paneele(w8a8_gemm.paneele(w8), w8.shape[0], w8.shape[1])

    @staticmethod
    def verketten(teile):
        """Mehrere Paneel-Saetze gleicher Breite untereinander (jedes N Vielfaches von 16)."""
        import w8a8_gemm
        k = teile[0].shape[1]
        if any(t.shape[1] != k or t.shape[0] % 16 for t in teile):
            raise ValueError("Paneele.verketten: Breiten verschieden oder N kein Vielfaches von 16")
        koerper = [t.pan[:t.shape[0] // 16 * (k // 4)] for t in teile]
        polster = torch.zeros(w8a8_gemm.POLSTER, 16, dtype=torch.int32, device=teile[0].pan.device)
        return Paneele(torch.cat(koerper + [polster]).contiguous(), sum(t.shape[0] for t in teile), k)

    def zeilen(self):
        """Zurueck ins Zeilenlayout: int8 [N, K] (exakt)."""
        n, k = self.shape
        npan, kd = -(-n // 16), k // 4
        z = self.pan[:npan * kd].view(npan, kd, 16).permute(0, 2, 1).reshape(npan * 16, kd)[:n]
        return z.contiguous().view(torch.int8)

    def numel(self):
        return self.shape[0] * self.shape[1]

    def __getitem__(self, s):
        """Zeilenbereich als Sicht (Anfang Vielfaches von 16, Ende Vielfaches von 16 oder das Ende des Satzes)."""
        import w8a8_gemm
        n, k = self.shape
        if not isinstance(s, slice) or s.step not in (None, 1):
            raise TypeError("Paneele: nur Zeilenbereiche [a:b]")
        a, b, _ = s.indices(n)
        if a % 16 or (b % 16 and b != n) or b <= a:
            raise ValueError(f"Paneele: Zeilenbereich [{a}:{b}] liegt nicht auf Paneelgrenzen")
        kd = k // 4
        return Paneele(self.pan[a // 16 * kd: -(-b // 16) * kd + w8a8_gemm.POLSTER], b - a, k)


def paneel_abstand(w8, k):
    """Zusaetzlicher Zeilenabstand (Bytes) fuer das int8-Bild der Aktivierungen vor dem eigenen GEMM: bei K
    Vielfaches von 4096 fallen sonst alle Zeilen einer Kachel auf dieselben Cache-Saetze (28-37 statt 39-41 TOPS)."""
    return 64 if isinstance(w8, Paneele) and k % 4096 == 0 else 0


def paneele_einbauen(modell):
    """int8-Saetze (modul._w8) ins Paneel-Layout umstellen, wo die Form passt (K Vielfaches von 64, N Vielfaches
    von 16); das Zeilenlayout wird dabei frei (gleicher Speicher). Sichten auf einen gemeinsamen Tensor (verkettete
    Gewichte) bleiben Sichten. Nach einbauen(), hadamard_einbauen() und nach dem Verketten aufrufen; SmoothQuant-
    Saetze (_w8s) bleiben zeilenweise. Liefert die Anzahl umgestellter Module (0 mit FT_W8_PANEELE=0)."""
    if not PANEELE_AN:
        return 0
    gruppen = {}
    for m in modell.modules():
        w8 = getattr(m, "_w8", None)
        if isinstance(w8, torch.Tensor) and w8.dtype == torch.int8 and w8.dim() == 2 and w8.is_cuda:
            gruppen.setdefault(w8.untyped_storage().data_ptr(), []).append(m)
    n = 0
    with torch.no_grad():
        for mods in gruppen.values():
            mods.sort(key=lambda m: -m._w8.numel())
            basis = mods[0]._w8
            nb, k = basis.shape
            a0 = basis.storage_offset() // k
            bereiche = []
            for m in mods:
                w8 = m._w8
                a = w8.storage_offset() // k - a0
                if (not Paneele.passt(nb, k) or basis.storage_offset() % k or not basis.is_contiguous()
                        or w8.shape[1] != k or not w8.is_contiguous() or w8.storage_offset() % k or a < 0 or a % 16
                        or a + w8.shape[0] > nb or (w8.shape[0] % 16 and a + w8.shape[0] != nb)):
                    bereiche = None
                    break
                bereiche.append((m, a, w8.shape[0]))
            if bereiche is None:  # keine Sichten auf einen gemeinsamen, passenden Satz: jedes Modul fuer sich
                del basis, w8
                for m in mods:
                    if Paneele.passt(*m._w8.shape):
                        m._w8 = Paneele.aus_zeilen(m._w8.contiguous())
                        n += 1
                continue
            pan = Paneele.aus_zeilen(basis)
            del basis, w8
            for m, a, zeilen in bereiche:
                m._w8 = pan if (a == 0 and zeilen == nb) else pan[a:a + zeilen]
                n += 1
    torch.cuda.empty_cache()
    return n


def paneele_ausbauen(modell):
    """Gegenstueck zu paneele_einbauen (Tests, Vergleich mit dem rocBLAS-Weg): zurueck ins Zeilenlayout."""
    gruppen = {}
    for m in modell.modules():
        w8 = getattr(m, "_w8", None)
        if isinstance(w8, Paneele):
            gruppen.setdefault(w8.pan.untyped_storage().data_ptr(), []).append(m)
    n = 0
    for mods in gruppen.values():
        mods.sort(key=lambda m: -m._w8.numel())
        basis = mods[0]._w8
        nb, k = basis.shape
        o0 = basis.pan.storage_offset()
        lage = [(m, (m._w8.pan.storage_offset() - o0) // (k // 4 * 16) * 16) for m in mods]
        if all(m._w8.shape[1] == k and 0 <= a and a + m._w8.shape[0] <= nb for m, a in lage):
            zeilen = basis.zeilen()
            for m, a in lage:
                m._w8 = zeilen if (a == 0 and m._w8.shape[0] == nb) else zeilen[a:a + m._w8.shape[0]]
        else:  # Sichten ohne gemeinsamen Satz, der alle umfasst: jedes Modul fuer sich
            for m, _ in lage:
                m._w8 = m._w8.zeilen()
        n += len(lage)
        del basis, lage
    torch.cuda.empty_cache()
    return n


def quant_gewicht(w):
    """w [out, in] -> (int8 [out, in], Skalen [out] fp32), je Ausgangskanal."""
    wf = w.detach().float()
    sw = wf.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    w8 = torch.round(wf / sw[:, None]).clamp_(-127, 127).to(torch.int8).contiguous()
    return w8, sw.contiguous()


def gemm_int8(x2d, w8, had=False):
    """(y32 [N, out] int32 = (int8 x2d) @ w8^T, Skalen sx [N]) - Quantisierung und GEMM ohne Rueckskalierung
    (fuer fusionierte Epiloge, scripts\\gate_res.py)."""
    _init()
    x8, sx = quant_akt(x2d, had, paneel_abstand(w8, x2d.shape[1]))
    return gemm_i8(x8, w8), sx


def gemm_i8(x8, w8):
    """y32 [N, out] int32 = x8 [N, K] int8 @ w8^T (rocBLAS, gepacktes int8x4; Paneele: eigener Kernel, auch
    exakt)."""
    if isinstance(w8, Paneele):
        import w8a8_gemm
        return w8a8_gemm.gemm(x8, w8.pan, w8.shape[0])
    _init()
    n, k = x8.shape
    out = w8.shape[0]
    y32 = torch.empty(n, out, device=x8.device, dtype=torch.int32)
    rb, h = _k["rb"], _k["handle"]
    assert rb.rocblas_set_stream(h, vp(torch.cuda.current_stream().cuda_stream)) == 0
    eins, null = ctypes.c_int32(1), ctypes.c_int32(0)
    st = rb.rocblas_gemm_ex(h, OP_T, OP_N, out, n, k, ctypes.byref(eins), vp(w8.data_ptr()), I8, k,
                            vp(x8.data_ptr()), I8, k, ctypes.byref(null), vp(y32.data_ptr()), I32, out,
                            vp(y32.data_ptr()), I32, out, I32, 0, 0, PACK_INT8X4)
    if st != 0:
        raise RuntimeError(f"rocblas_gemm_ex Status {st}")
    return y32


def int8_gewichte(modul, k):
    """(w8, sw), wenn die Schicht jetzt in int8 rechnen wuerde, ohne SmoothQuant-Satz und ohne Bias; sonst None."""
    if not (AKTIV and hasattr(modul, "_w8") and modul.bias is None and not torch.is_grad_enabled()
            and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.float16
            and k % 4 == 0 and modul.out_features % 4 == 0 and not _glatt(modul)):
        return None
    return modul._w8, modul._sw


def int8_eingang(modul, x):
    """Wie _neues_forward: (x2d, w8, sw, had), wenn die Schicht jetzt in int8 rechnen wuerde (nur ohne Bias), sonst
    None. had: x2d vor der Quantisierung rotieren (gemm_int8(..., had))."""
    if not (AKTIV and hasattr(modul, "_w8") and modul.bias is None and x.is_cuda and not torch.is_grad_enabled()
            and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.float16
            and x.shape[-1] % 4 == 0 and modul.out_features % 4 == 0):
        return None
    x2d = x.reshape(-1, x.shape[-1])
    if _glatt(modul):
        return (x2d.float() / modul._glatt[None, :]).contiguous(), modul._w8s, modul._sws, False
    if x2d.dtype not in (torch.float32, torch.float16):
        x2d = x2d.float()
    if x2d.stride(-1) != 1 or x2d.stride(0) % 4 or x2d.data_ptr() % 16:
        x2d = x2d.contiguous()
    return x2d, modul._w8, modul._sw, getattr(modul, "_had", False)


def linear_int8(x2d, w8, sw, bias=None, had=False):
    """y [N, out] fp16 = (int8 x2d) @ w8^T, zurueckskaliert (had: x2d vor der Quantisierung rotiert, w8 rotiert)."""
    _init()
    n, k = x2d.shape
    out = w8.shape[0]
    if isinstance(w8, Paneele):  # eigener GEMM: fp16 (+ Bias) im Epilog, kein int32-Zwischenbild
        import w8a8_gemm
        x8, sx = quant_akt(x2d, had, paneel_abstand(w8, k))
        return w8a8_gemm.gemm_fp16(x8, w8.pan, out, sx, sw, bias=None if bias is None else bias.detach().float())
    x8, sx = quant_akt(x2d, had)
    y32 = torch.empty(n, out, device=x2d.device, dtype=torch.int32)
    rb, h = _k["rb"], _k["handle"]
    assert rb.rocblas_set_stream(h, vp(torch.cuda.current_stream().cuda_stream)) == 0
    eins, null = ctypes.c_int32(1), ctypes.c_int32(0)
    st = rb.rocblas_gemm_ex(h, OP_T, OP_N, out, n, k, ctypes.byref(eins), vp(w8.data_ptr()), I8, k,
                            vp(x8.data_ptr()), I8, k, ctypes.byref(null), vp(y32.data_ptr()), I32, out,
                            vp(y32.data_ptr()), I32, out, I32, 0, 0, PACK_INT8X4)
    if st != 0:
        raise RuntimeError(f"rocblas_gemm_ex Status {st}")
    y = torch.empty(n, out, device=x2d.device, dtype=torch.float16)
    b = bias.detach().float().contiguous() if bias is not None else None
    _lancia("w8_dequant", (n * out // 4 + 255) // 256,
            [vp(y32.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()), vp(b.data_ptr()) if b is not None else vp(0),
             ctypes.c_int(out), ctypes.c_longlong(n * out), vp(y.data_ptr())])
    return y


def linear_vorquant(x8, sx, w8, sw, bias=None):
    """Wie linear_int8, Eingang schon quantisiert (x8 [N, K] int8, sx [N]): y [N, out] fp16 = fp16(acc * sx * sw
    (+ bias)). bias fp32 [out] dicht oder None. Paneele: im Epilog des eigenen GEMM."""
    n, out = x8.shape[0], w8.shape[0]
    if isinstance(w8, Paneele):
        import w8a8_gemm
        return w8a8_gemm.gemm_fp16(x8, w8.pan, out, sx, sw, bias=bias)
    y32 = gemm_i8(x8, w8)
    y = torch.empty(n, out, device=x8.device, dtype=torch.float16)
    _lancia("w8_dequant", (n * out // 4 + 255) // 256,
            [vp(y32.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()), vp(bias.data_ptr() if bias is not None else 0),
             ctypes.c_int(out), ctypes.c_longlong(n * out), vp(y.data_ptr())])
    return y


def linear_fp32(x2d, w8, sw, bias=None, had=False):
    """y [N, out] fp32 = (int8 x2d) @ w8^T * sx * sw (+ bias), ohne fp16-Zwischenschritt (Ausgaben, die den
    fp16-Bereich sprengen koennen). Paneele: im Epilog des eigenen GEMM; sonst int32 ueber rocBLAS und drei
    PyTorch-Schritte. Gleiche Rechnung und Reihenfolge in beiden Wegen."""
    b = None if bias is None else bias.detach().float()
    if isinstance(w8, Paneele):
        import w8a8_gemm
        x8, sx = quant_akt(x2d, had, paneel_abstand(w8, x2d.shape[1]))
        return w8a8_gemm.gemm_fp16(x8, w8.pan, w8.shape[0], sx, sw, bias=b, dtype=torch.float32)
    y32, sx = gemm_int8(x2d, w8, had)
    y = torch.mul(y32, sx[:, None])
    y.mul_(sw[None, :])
    if b is not None:
        y.add_(b[None, :])
    return y


def residual(x8, sx, w8, sw, x2, bias=None, gate=None):
    """x2 [N, out] fp32 += (gate *) fp32(fp16(acc * sx * sw (+ bias))) im Epilog des eigenen GEMM (Dequant + Bias +
    Gate + Residual, kein int32-Zwischenbild). Nur fuer Paneele; bias/gate [out] oder None (gate fp16 oder fp32)."""
    import w8a8_gemm
    if gate is not None and gate.dtype != torch.float32:
        gate = gate.float()
    return w8a8_gemm.gemm_res(x8, w8.pan, w8.shape[0], sx, sw, x2, bias=bias, gate=gate)


def _neues_forward(modul):
    orig = modul.forward

    def forward(x):
        if (AKTIV and x.is_cuda and not torch.is_grad_enabled() and torch.is_autocast_enabled()
                and torch.get_autocast_dtype("cuda") == torch.float16 and x.shape[-1] % 4 == 0
                and modul.out_features % 4 == 0):
            if not hasattr(modul, "_w8"):
                modul._w8, modul._sw = quant_gewicht(modul.weight)
            x2d = x.reshape(-1, x.shape[-1])
            if _glatt(modul):
                # wie api\test_w8a8_varianten.py (Variante "smooth"): X in fp32 durch s, dann int8
                xs = (x2d.float() / modul._glatt[None, :]).contiguous()
                return linear_int8(xs, modul._w8s, modul._sws, modul.bias).reshape(*x.shape[:-1], modul.out_features)
            if x2d.dtype not in (torch.float32, torch.float16):
                x2d = x2d.float()
            if x2d.stride(-1) != 1 or x2d.stride(0) % 4 or x2d.data_ptr() % 16:
                x2d = x2d.contiguous()
            # rotierte Gewichte (einbauen had / hadamard_einbauen): Aktivierung im Quant-Kernel ebenso
            y = linear_int8(x2d, modul._w8, modul._sw, modul.bias, getattr(modul, "_had", False))
            return y.reshape(*x.shape[:-1], modul.out_features)
        return orig(x)

    return forward


def gewichte_fp16(modell):
    """Linear-Gewichte der Doppel-/Einzelbloecke in fp16 ablegen (spart ~7,7 GB). Nur fuer Praezision "mixed":
    autocast fp16 wandelt sie dort ohnehin bei jedem Aufruf nach fp16 - Bilder pixelgleich (geprueft 29.11.2026,
    api\\test_w8a8.py). Die int8-Gewichte muessen VORHER aus den fp32-Gewichten entstehen (einbauen)."""
    n = 0
    for name, m in modell.named_modules():
        if isinstance(m, torch.nn.Linear) and (name.startswith("double_blocks.") or name.startswith("single_blocks.")):
            if m.weight.dtype == torch.float32:
                m.weight.data = m.weight.data.half()
                n += 1
    torch.cuda.empty_cache()
    return n


def einbauen(modell, vorab_quantisieren=True, danach_fp16=False, praefixe=("double_blocks.", "single_blocks."),
             had=False):
    """Alle nn.Linear der Doppel- und Einzelbloecke umstellbar machen (Schicht fuer Schicht quantisieren und, mit
    danach_fp16, gleich auf fp16 umstellen - so bleibt die Speicherspitze klein). Liefert die Anzahl der Schichten.
    praefixe: Modulnamen der Bloecke (FLUX 3 Klein, scripts\\flux3_klein.py: zusaetzlich die Modus-Stapel).
    had: int8-Gewichte der Schichten mit in_features % 128 == 0 Hadamard-rotiert (aus den fp32-Gewichten, _had)."""
    n = 0
    for name, m in modell.named_modules():
        if isinstance(m, torch.nn.Linear) and name.startswith(tuple(praefixe)):
            if not getattr(m, "_w8_eingebaut", False):
                m.forward = _neues_forward(m)
                m._w8_eingebaut = True
                if vorab_quantisieren:
                    with torch.no_grad():
                        if had and m.in_features % HAD_N == 0:
                            m._w8, m._sw = quant_gewicht(had_rot(m.weight.detach().float()))
                            m._had = True
                        else:
                            m._w8, m._sw = quant_gewicht(m.weight)
                if danach_fp16 and m.weight.dtype == torch.float32:
                    m.weight.data = m.weight.data.half()
                n += 1
    torch.cuda.empty_cache()
    return n


def glaetten_laden(modell, pfad, alpha=None):
    """SmoothQuant-Satz fuer alle eingebauten Schichten anlegen, die in der Kalibrierdatei stehen (Name ->
    {"amax": Kanal-Maxima [K]}, aus api\\test_w8a8_varianten.py). Rechnung wie dort glaetten_vorbereiten: s aus den
    aktuellen Gewichten (im Server fp16, wie im Test), W*s je Ausgangskanal neu auf int8. Liefert die Anzahl."""
    alpha = ALPHA if alpha is None else alpha
    kal = torch.load(pfad, map_location="cpu")
    n = 0
    with torch.no_grad():
        for name, m in modell.named_modules():
            if not getattr(m, "_w8_eingebaut", False) or getattr(m, "_had", False) or name not in kal:
                continue
            ax = kal[name]["amax"].to(m.weight.device).float().clamp(min=1e-5)
            if ax.shape[0] != m.in_features:
                continue
            aw = m.weight.float().abs().amax(dim=0).clamp(min=1e-5)
            s = (ax.pow(alpha) / aw.pow(1 - alpha)).clamp(min=1e-3, max=1e3)
            m._glatt = s.contiguous()
            m._w8s, m._sws = quant_gewicht(m.weight.float() * s[None, :])
            n += 1
    torch.cuda.empty_cache()
    global GLATT_SCHICHTEN
    GLATT_SCHICHTEN = n
    return n


def glaetten_frei(modell):
    """SmoothQuant-Satz wieder freigeben (glaetten_laden legt ihn bei Bedarf neu und gleich an)."""
    for m in modell.modules():
        for a in ("_glatt", "_w8s", "_sws"):
            if hasattr(m, a):
                delattr(m, a)
    global GLATT_SCHICHTEN
    GLATT_SCHICHTEN = 0
    torch.cuda.empty_cache()


def _selbsttest():
    import statistics
    import time

    torch.cuda.set_device(0)
    flash_gfx906.pruefe_geraet(torch.device("cuda:0"))
    g = torch.Generator(device="cpu").manual_seed(7)
    print("W8A8-Selbsttest (Zufallsdaten, Ausreisser in 1 % der Eingangskanaele x8):")
    for n, k, o in ((8704, 3072, 27648), (8704, 12288, 3072), (512, 3072, 9216)):
        x = torch.randn(n, k, generator=g).cuda()
        x[:, ::100] *= 8.0  # Ausreisser-Kanaele wie in Transformer-Aktivierungen
        w = (torch.randn(o, k, generator=g) * 0.02).cuda()
        ref = x @ w.T
        with torch.autocast("cuda", dtype=torch.float16):
            y16 = torch.nn.functional.linear(x, w).float()
        w8, sw = quant_gewicht(w)
        y8 = linear_int8(x, w8, sw).float()
        cos = lambda a: torch.nn.functional.cosine_similarity(a.flatten(), ref.flatten(), dim=0).item()
        rel = lambda a: ((a - ref).norm() / ref.norm()).item()
        t = {}
        for name, fn in (("fp16", lambda: torch.nn.functional.linear(x.half(), w.half())),
                         ("int8", lambda: linear_int8(x, w8, sw))):
            fn()
            torch.cuda.synchronize()
            z = []
            for _ in range(10):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                z.append(time.perf_counter() - t0)
            t[name] = statistics.median(z) * 1000
        print(f"  {n}x{k} -> {o}: rel. Fehler fp16 {rel(y16):.2e} / int8 {rel(y8):.2e}, Kosinus int8 {cos(y8):.6f}; "
              f"Zeit fp16 {t['fp16']:.1f} ms (inkl. Umwandlung), int8 {t['int8']:.1f} ms (inkl. Quant./Rueckrechnung)")


if __name__ == "__main__":
    _selbsttest()
