r"""03.12.2026: test_referenz.py mit SmoothQuant "Tausch + Stuecke" (erprobt in test_smoothquant_tausch.py und
test_smoothquant_stueck.py, im Worker noch nicht eingebaut). Bilder erhalten die Endung _tausch_stueck, das Protokoll
das Feld "variante". Saetze ueber FT_SAETZE (Standard reihe2048,speicher2048), Stufen ueber FT_STUFEN.
Start: scripts\profil_schritt.ps1 -Karte 1 -Skript ..\api\test_referenz_tausch.py"""
import os
import sys

os.environ.setdefault("FT_VARIANTE", "tausch_stueck")
os.environ.setdefault("FT_SAETZE", "reihe2048,speicher2048")
API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import test_smoothquant_stueck  # noqa: E402,F401  (ersetzt w8a8._neues_forward vor einbauen)
import test_smoothquant_tausch as tt  # noqa: E402

tt.w8a8.glaetten_laden, tt.w8a8.glaetten_frei = tt.tausch_laden, tt.tausch_frei

if __name__ == "__main__":
    tt.tr.main()
