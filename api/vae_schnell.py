r"""Schneller VAE fuer den Worker (seit 01.12.2026; Messungen in api\test_vae_dtype.py, api\test_vae_streifen.py).

Unter ZLUDA gibt es kein cuDNN. PyTorch faltet dann mit slow_conv2d: erst im2col (Cin*9*H*W Werte am Stueck), dann
GEMM. Bei 1024 px sind das fuer die 3x3-Faltungen mit 256 Kanaelen bei voller Aufloesung 9 GiB in fp32, bei 2048 px
36 GiB - und der HIP-Treiber erlaubt unter Windows hoechstens 16 GiB je Allokation (api\test_alloc_probe.py). Daher
musste 2048 px bisher in Kacheln dekodiert werden.

Hier:
  - Shift-Faltung: eine grosse 3x3-Faltung (stride 1, padding 1) als 9 GEMMs (eine je Kernelposition) direkt auf
    der einmal gepolsterten Eingabe, ohne im2col. Gleiche Summe, nur andere Reihenfolge (fp32: 131 dB zum Original).
  - Attention im Mittelblock in Query-Bloecken zu 4096 (jede Zeile hat ihren eigenen Softmax -> gleiche Rechnung).
  - Decoder wahlweise in fp16 (Kopie der fp32-Gewichte, ~170 MB).

Gemessen (MI60, 1024 px): fp32 bisher 2,27 s / 11,5 GB Spitze; fp32 Shift 1,51 s / 4,0 GB (gleiches Bild);
fp16 Shift 0,96 s / 2,0 GB (~72-75 dB zu fp32). 2048 px am Stueck: fp16 5,4 s / 8 GB statt 22 s in 9 Kacheln.

Modi je Auftrag ("vae"):
  "fp16" (Standard)  Decoder fp16 + Shift + Bloecke; bei NaN/Inf einmal in fp32 nachdekodiert
  "fp32"             Decoder fp32 + Shift + Bloecke (rechnerisch wie bisher, aber ohne Kacheln bis 2048 px)
  "alt"              Verhalten bis 30.11.2026: fp32, PyTorch-Faltung, ab ~1536 px Kacheln (fuer Vorher/Nachher)
"""
import copy
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from musubi_tuner.flux_2 import flux2_models

MODI = ("fp16", "fp32", "alt")
STANDARD = "fp16"
SCHWELLE = 256 * 2 ** 20  # ab so viel im2col-Bedarf (Bytes) rechnet die Faltung per Shift (darunter PyTorch)
BLOCK = 4096  # Queries je Block in der Mittelblock-Attention

_an = True  # False = Originalwege (Modus "alt")


def setze(modus):
    """Shift-Faltung und Attention-Bloecke fuer den naechsten Auftrag an ("fp16"/"fp32") oder aus ("alt")."""
    global _an
    if modus not in MODI:
        raise ValueError(f"VAE-Modus {modus!r} unbekannt (erlaubt: {', '.join(MODI)})")
    _an = modus != "alt"


def conv_shift(x, w, b):
    """3x3-Faltung, stride 1, padding 1, Batch 1: Summe ueber die 9 Kernelpositionen als GEMM auf Ausschnitten der
    flach gelegten, gepolsterten Eingabe. Gerechnet wird auf dem gepolsterten Raster (Breite B+2); die zwei
    ueberzaehligen Spalten je Zeile fallen am Ende weg."""
    _, c, h, breite = x.shape
    bp = breite + 2
    xf = F.pad(F.pad(x, (1, 1, 1, 1)).reshape(c, -1), (0, 2))  # +2: letzte Verschiebung bleibt im Puffer
    n = h * bp
    wt = w.permute(2, 3, 0, 1).contiguous()  # [3, 3, Cout, Cin]
    if b is not None:
        y = b[:, None].expand(-1, n).contiguous()
    else:
        y = torch.zeros(w.shape[0], n, dtype=x.dtype, device=x.device)
    for dy in range(3):
        for dx in range(3):
            off = dy * bp + dx
            y.addmm_(wt[dy, dx], xf[:, off:off + n])
    return y.view(1, w.shape[0], h, bp)[:, :, :, :breite]


def _conv_forward(self, x, w, b):
    if (_an and self.kernel_size == (3, 3) and self.stride == (1, 1) and self.padding == (1, 1)
            and self.dilation == (1, 1) and self.groups == 1 and self.padding_mode == "zeros" and x.shape[0] == 1
            and x.shape[1] * 9 * x.shape[2] * x.shape[3] * x.element_size() > SCHWELLE):
        return conv_shift(x, w, b)
    return nn.Conv2d._conv_forward(self, x, w, b)


def _attention(self, h_):
    if not _an:
        return flux2_models.AttnBlock.attention(self, h_)
    h_ = self.norm(h_)
    q, k, v = self.q(h_), self.k(h_), self.v(h_)
    b, c, h, w = q.shape
    q, k, v = (t.reshape(b, 1, c, h * w).transpose(2, 3).contiguous() for t in (q, k, v))
    o = torch.empty_like(q)
    for s in range(0, q.shape[2], BLOCK):
        o[:, :, s:s + BLOCK] = F.scaled_dot_product_attention(q[:, :, s:s + BLOCK], k, v)
    return o.transpose(2, 3).reshape(b, c, h, w)


def _einbauen(ae):
    """Nur an den Modulen dieses VAE (andere Modelle bleiben unberuehrt)."""
    for m in ae.modules():
        if isinstance(m, nn.Conv2d):
            m._conv_forward = types.MethodType(_conv_forward, m)
        elif isinstance(m, flux2_models.AttnBlock):
            m.attention = types.MethodType(_attention, m)
    return ae


class Vae:
    """fp32-VAE (Kodieren, Modi "fp32"/"alt", Rueckfall) und fp16-Kopie des Decoders (Modus "fp16")."""

    def __init__(self, ae32):
        self.ae16 = copy.deepcopy(ae32)  # vor _einbauen kopieren (gebundene Methoden nicht mitkopieren)
        self.ae16.encoder = None  # wird nur zum Dekodieren gebraucht
        self.ae16.half().eval()
        self.ae32 = _einbauen(ae32)
        _einbauen(self.ae16)

    def fuer(self, modus):
        return self.ae16 if modus == "fp16" else self.ae32
