"""Wandelt die FLUX.2-VAE vom Diffusers-Schluesselformat ins BFL-Originalformat (ae.safetensors) um,
das musubi-tuner erwartet. Prueft strict-Laden und optional eine Rekonstruktion (Kodieren/Dekodieren).

Aufruf: python convert_vae_diffusers_to_bfl.py <quelle.safetensors> <ziel.safetensors> [testbild.jpg]
"""
import math
import re
import sys

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_models  # noqa: E402

NUM_UP = 4  # Aufloesungsstufen; diffusers up_blocks.i == BFL up.(NUM_UP-1-i)


def convert_key(k: str) -> str:
    if k in ("quant_conv.weight", "quant_conv.bias"):
        return "encoder." + k
    if k in ("post_quant_conv.weight", "post_quant_conv.bias"):
        return "decoder." + k
    k = k.replace("conv_norm_out", "norm_out").replace("conv_shortcut", "nin_shortcut")
    k = re.sub(r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.", r"encoder.down.\1.block.\2.", k)
    k = re.sub(r"encoder\.down_blocks\.(\d+)\.downsamplers\.0\.", r"encoder.down.\1.downsample.", k)

    def up_res(m):
        return f"decoder.up.{NUM_UP - 1 - int(m.group(1))}.block.{m.group(2)}."

    def up_smp(m):
        return f"decoder.up.{NUM_UP - 1 - int(m.group(1))}.upsample."

    k = re.sub(r"decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.", up_res, k)
    k = re.sub(r"decoder\.up_blocks\.(\d+)\.upsamplers\.0\.", up_smp, k)
    k = re.sub(r"\.mid_block\.resnets\.(\d+)\.", lambda m: f".mid.block_{int(m.group(1)) + 1}.", k)
    k = k.replace(".mid_block.attentions.0.group_norm.", ".mid.attn_1.norm.")
    k = k.replace(".mid_block.attentions.0.to_q.", ".mid.attn_1.q.")
    k = k.replace(".mid_block.attentions.0.to_k.", ".mid.attn_1.k.")
    k = k.replace(".mid_block.attentions.0.to_v.", ".mid.attn_1.v.")
    k = k.replace(".mid_block.attentions.0.to_out.0.", ".mid.attn_1.proj_out.")
    return k


def main():
    src_path, dst_path = sys.argv[1], sys.argv[2]
    src = load_file(src_path)
    ae = flux2_models.AutoEncoder(flux2_models.AutoEncoderParams())
    expected = ae.state_dict()

    out = {}
    for k, v in src.items():
        nk = convert_key(k)
        if nk not in expected:
            raise KeyError(f"Unbekannter Zielschluessel: {k} -> {nk}")
        if v.dim() == 2 and expected[nk].dim() == 4:
            v = v[:, :, None, None]  # Linear -> 1x1-Conv
        if tuple(v.shape) != tuple(expected[nk].shape):
            raise ValueError(f"Form passt nicht: {nk} {tuple(v.shape)} vs {tuple(expected[nk].shape)}")
        out[nk] = v.contiguous()

    missing = set(expected) - set(out)
    if missing:
        raise KeyError(f"Fehlende Schluessel: {sorted(missing)[:10]}")
    ae.load_state_dict(out, strict=True)
    save_file(out, dst_path)
    print(f"OK: {len(out)} Tensoren, strict geladen, gespeichert nach {dst_path}")

    if len(sys.argv) > 3:
        import numpy as np
        from PIL import Image

        if torch.cuda.is_available():
            torch.backends.cudnn.enabled = False
            dev = torch.device("cuda:0")
            print("Rekonstruktionstest auf", torch.cuda.get_device_name(0))
        else:
            dev = torch.device("cpu")
        img = Image.open(sys.argv[3]).convert("RGB").resize((512, 512))
        x = torch.from_numpy(np.asarray(img)).float().permute(2, 0, 1)[None] / 127.5 - 1.0
        ae = ae.to(dev).eval()
        with torch.no_grad():
            z = ae.encode(x.to(dev))
            y = ae.decode(z).float().cpu().clamp(-1, 1)
        mse = torch.mean(((y + 1) / 2 - (x + 1) / 2) ** 2).item()
        psnr = 10 * math.log10(1.0 / mse)
        print(f"Latent-Form {tuple(z.shape)}, Rekonstruktion PSNR = {psnr:.2f} dB")
        Image.fromarray(((y[0].permute(1, 2, 0).numpy() + 1) * 127.5).round().astype("uint8")).save(
            dst_path + ".recon.png"
        )


if __name__ == "__main__":
    main()
