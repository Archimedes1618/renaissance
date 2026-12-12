r"""Grog3D-Geometrie-Lauf wie lauf.py, mit den Kernel-Zusaetzen, die ausserhalb der Ersatzmodule sitzen (12.12.2026):

  1. Obergrenze fuer den Grafikspeicher (FT_GROG_VRAM_GB, Voreinstellung 30): PyTorch reserviert hoechstens so viel
     und gibt vorher seinen Zwischenspeicher frei bzw. bricht mit einem Speicherfehler ab. Ohne Grenze schlaegt
     unter ZLUDA keine Anforderung fehl: der Prozess ueberzieht den Grafikspeicher, Windows lagert ihn auf einen
     Schlag in den Hauptspeicher aus, und der Rechner steht (so geschehen am 12.12. beim Geo-Perceiver).
  2. Stueckweiser Cross-Attention-Block des Punkt-Perceivers (shim\perceiver_kern.block_einbauen): Norm und
     k/v-Projektion der Punkte in Abschnitten, ohne die 5-GB-Zwischentensoren.
Alles andere (Argumente, Ausgabe, lauf.json) macht lauf.main().

    $env:FT_GROG_SKRIPT="lauf_kern.py"; scripts\grog3d_zluda\lauf.ps1 -Karte 0 -Aus D:\models\grog3d\aus\kern_final
"""
import os
import sys

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
import lauf  # noqa: E402  (setzt die Suchpfade, laedt torch)

import torch  # noqa: E402

import perceiver_kern  # noqa: E402

if __name__ == "__main__":
    grenze = float(os.environ.get("FT_GROG_VRAM_GB", "30"))
    gesamt = torch.cuda.mem_get_info(0)[1]
    torch.cuda.set_per_process_memory_fraction(min(1.0, grenze * 2 ** 30 / gesamt), 0)
    lauf.log(f"Grenze fuer reservierten Grafikspeicher: {grenze:.1f} GB von {gesamt / 2 ** 30:.1f} GB")
    if os.environ.get("FT_GROG_PERCEIVER_STUECK", "1") == "1":
        perceiver_kern.block_einbauen()
    lauf.main()
