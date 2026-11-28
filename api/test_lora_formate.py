"""Prueft die LoRA-Zuordnung aller Adapter gegen die Modulformen von FLUX.2-klein-4B (ohne GPU, ohne Gewichte).
Aufruf: python test_lora_formate.py [ordner ...]"""
import os
import sys

sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from musubi_tuner.flux_2 import flux2_models, flux2_utils
import lora_formate

with init_empty_weights():
    m = flux2_models.Flux2(flux2_utils.FLUX2_MODEL_INFO["klein-base-4b"].params, "torch", False)
formen = {n: (x.out_features, x.in_features) for n, x in m.named_modules() if isinstance(x, torch.nn.Linear)}
print(len(formen), "Linear-Module im Modell")

ordner = sys.argv[1:] or [r"C:\adaptercheckpoint", r"C:\flux-train\output"]
for o in ordner:
    for wurzel, _, dateien in os.walk(o):
        for d in sorted(dateien):
            if not d.endswith(".safetensors"):
                continue
            p = os.path.join(wurzel, d)
            info = lora_formate.beschreibe(p)
            if info is None:
                print(f"--  {p}: kein LoRA")
                continue
            sd = load_file(p)
            alpha = lora_formate.standard_alpha(p) if info["format"] == "peft" else None
            z = lora_formate.zuordnen(sd, formen, alpha)
            n_paare = sum(len(v) for v in z.values())
            skalen = sorted({round(s, 4) for v in z.values() for _, _, s, _ in v})
            teil = sum(1 for v in z.values() for *_, b in v if b is not None)
            print(f"OK  {os.path.relpath(p, o)}: {info['format']}, rank {info['lora_rank']}, steps {info.get('steps')}, "
                  f"{len(z)} Zielmodule, {n_paare} Paare ({teil} qkv-Drittel), Skala {skalen}")
