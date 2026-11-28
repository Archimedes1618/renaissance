"""Startet ein musubi-tuner-Skript mit ZLUDA-tauglichen PyTorch-Einstellungen.
Aufruf: zl python zl_run.py <skript.py> [argumente...]
"""
import runpy
import sys

import torch

torch.backends.cudnn.enabled = False  # kein MIOpen unter HIP 5.7/Windows
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
