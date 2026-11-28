from safetensors.torch import load_file
import torch
sd = load_file(r"C:\flux-train\output\pipeline_test_lora.safetensors")
ups = [k for k in sd if "lora_up" in k or "lora_B" in k]
downs = [k for k in sd if "lora_down" in k or "lora_A" in k]
print("Tensoren:", len(sd), "| up/B:", len(ups), "| down/A:", len(downs))
print("alle endlich:", all(torch.isfinite(v.float()).all().item() for v in sd.values()))
nz = sum(1 for k in ups if sd[k].float().abs().max().item() > 0)
print(f"up/B-Matrizen ungleich Null: {nz}/{len(ups)}")
print("Beispiel:", ups[0], tuple(sd[ups[0]].shape), "max|w| =", round(sd[ups[0]].float().abs().max().item(), 6))