r"""Probe 03.12.2026, Teil 2: Tausch (wie test_smoothquant_tausch.py) PLUS geglaettete Schichten zeilenweise in Stuecken.
Bisher: xs = x2d.float() / s  -> zwei fp32-Kopien der ganzen Aktivierung (bei 2048 px bis ~0,8 GB je Kopie) und ein
int32-Ergebnis fuer alle Zeilen. Jetzt je Stueck von STUECK Zeilen: xs = x2d[i:j] / s (fp32 durch Typ-Hochstufung, bitgleich
zu .float()/s), linear_int8, Ergebnis in den fp16-Ausgang. Die Aktivierung wird je Zeile quantisiert und int8-GEMMs
summieren exakt in int32 -> Bilder muessen pixelgleich zu den Server-Bildern bleiben.
Start: scripts\profil_schritt.ps1 -Karte 1 -Skript ..\api\test_smoothquant_stueck.py
Ergebnisse: test_output\smoothquant_stueck\ergebnis.txt"""
import os
import sys

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import test_smoothquant_tausch as tt  # noqa: E402
import torch  # noqa: E402

w8a8 = tt.w8a8
STUECK = 2048
_orig_neues_forward = w8a8._neues_forward


def _neues_forward(modul):
    normal = _orig_neues_forward(modul)

    def forward(x):
        if (w8a8.GLATT and hasattr(modul, "_w8s") and w8a8.AKTIV and x.is_cuda and not torch.is_grad_enabled()
                and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.float16
                and x.shape[-1] % 4 == 0 and modul.out_features % 4 == 0):
            x2d = x.reshape(-1, x.shape[-1])
            n = x2d.shape[0]
            s = modul._glatt[None, :]
            y = torch.empty(n, modul.out_features, device=x.device, dtype=torch.float16)
            for i in range(0, n, STUECK):
                xs = (x2d[i:i + STUECK] / s).contiguous()
                y[i:i + STUECK] = w8a8.linear_int8(xs, modul._w8s, modul._sws, modul.bias)
                del xs
            return y.reshape(*x.shape[:-1], modul.out_features)
        return normal(x)

    return forward


w8a8._neues_forward = _neues_forward
tt.AUS = os.path.join(API, "test_output", "smoothquant_stueck")
tt.FALL = [("superspeed", "superspeed", "superspeed"), ("speed", "speed", "speed")]

if __name__ == "__main__":
    tt.main()
