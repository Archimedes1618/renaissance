# Third-party code, ports and credits

This repository is licensed under the Apache License 2.0 (`LICENSE`), except for the third-party parts listed
below, which keep their own licenses. Every file belongs to exactly one of four groups:

| Group | Meaning |
|---|---|
| **Own** | Written for this project. Apache-2.0. |
| **Third-party, unchanged** | Copied verbatim from the source named below. Original license applies. |
| **Third-party, modified** | Copied from the source below and changed by us. Original license applies; our changes are listed. |
| **Derived / ported** | Our code, but built on or re-implemented from the source below. Original license terms apply where code was taken over. |

Everything not listed here is **own** code: the API server and worker (`api\`), the control GUI (`gui\`), the
W8A8/int8 GEMM path over rocBLAS (`scripts\w8a8.py`, `scripts\w8a8_training.py`), the fused kernels
(`scripts\qk_rope.py`, `scripts\ln_mod.py`, `scripts\gate_res.py`, `scripts\wan_fusion.py`), the fast VAE
(`api\vae_schnell.py`), the LongCat and Wan loaders (`scripts\longcat_avatar.py`, `scripts\wan_dit.py` apart from
the model structure noted below), all measurement, test and evaluation scripts, and the documentation.

## Code in this repository

### Third-party, unchanged

| Path | Source | Version | License |
|---|---|---|---|
| `third_party\la_ruota_flash\fa_gfx906.py` | [2S-2Solution/la-ruota](https://github.com/2S-2Solution/la-ruota), branch `la-ruota-gfx906`, path `la-ruota/workspace/flash_gfx906/fa_gfx906.py` | commit `e288ad6124e5fc58df232e202b833b4799fa4dc5` (2026-11-23) | BSD-3-Clause, Copyright (c) 2026 2 Solution (`LICENSE-BSD3`, `NOTICE-la-ruota`, `HERKUNFT.txt`) |
| `scripts\wan22\t5.py`, `tokenizers.py`, `vae2_2.py` | [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2), `wan/modules/` | as of 2026-12-07 | Apache-2.0, Copyright 2024-2025 The Alibaba Wan Team Authors (`scripts\wan22\LICENSE.txt`) |
| `models\qwen3-4b-tokenizer\` (tokenizer files only, no weights) | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | snapshot `1cfa9a7208912126459214e8b04321603b3df60c` | Apache-2.0 (`LICENSE`, `HERKUNFT.txt`) |

### Third-party, modified

| Path | Source | Version | License | Our changes |
|---|---|---|---|---|
| `musubi-tuner\` | [kohya-ss/musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | 0.3.6, commit `f8a1b03794a49239a3539015075f5123d6c07d66` | Apache-2.0 (`musubi-tuner\LICENSE`) | FLUX.2 model and training code: fp32 residual stream under fp16 autocast, hooks for W8A8, fused kernels, LoRA and reference K/V cache. Complete diff against the commit: `patches\musubi-tuner-flux2-lokal.patch` (changed lines are marked "Lokale Erweiterung"). |
| `scripts\longcat\` | [meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video), subset needed for LongCat-Video-Avatar 1.6 | as of 2026-12-08 | MIT, Copyright (c) 2025 Meituan (`scripts\longcat\LICENSE.txt`) | Listed file by file in `scripts\longcat\README.md`: `flash_attn.py` replaces the CUDA package with our gfx906 kernels, optional imports, LoRA dtype, dense fp32 patch embedding. |

### Derived / ported

| Path | Built on | License of the source | What is ours |
|---|---|---|---|
| `scripts\flash_gfx906.py` and all `scripts\flash_*.py` | La Ruota `fa_gfx906.py` (above). Kernels v5, v6, v7 and Turbo are produced by patching La Ruota's kernel source (`SORGENTE_AVANTI_256`) at load time; Turbo follows its structure. | BSD-3-Clause, notice kept at the top of each file | Tiling, LDS layout, V pipeline, prefetch, int8 Q·Kᵀ (Turbo), PyTorch binding, ZLUDA/hipRTC 5.7 integration |
| `scripts\wan_dit.py` | Re-implementation of `wan/modules/model.py` from Wan-Video/Wan2.2 with the same parameter names as the checkpoint | Apache-2.0 | Attention over our kernels, fp32 RoPE, per-pass timestep modulation, W8A8 |
| `scripts\moss_sfx.py`, MOSS-SFX part of `api\pipelines.py` | Re-implementation of the inference path of `moss_soundeffect_v2` from [OpenMOSS/MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) (commit `6d24d68`; `WanAudioModel`, prompter, flow-match scheduler, pipeline; read only). The DAC decoder follows `dac_vae.py` there, which is based on the [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) (MIT). Parameter names as in the checkpoint. | Apache-2.0 (MOSS-TTS); DAC structure MIT, Copyright (c) 2023-present, Descript | Blocks of our `wan_dit.py`, 1D RoPE, W8A8, CFG as a batch, decoder without audiotools, restricted unpickler for the VAE file |
| `scripts\ace_step.py`, ACE-Step part of `api\pipelines.py` | Re-implementation of the text-to-music inference path of [ACE-Music/ACE-Step-1.5](https://github.com/ACE-Music/ACE-Step-1.5) (commit `2e59c9d`; `acestep\models\turbo\` and `xl_turbo\` model files, condition handler, prompt templates, 5 Hz LM prompt format and CFG sampling, DCW sampler correction; read only). The FSQ index-to-code mapping follows [vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) 1.27.20 (MIT). Parameter names as in the checkpoints. | MIT, Copyright (c) 2026 ACEStep; model files Apache-2.0 headers (The ACESTEO Team) | DiT/encoders on our flash attention with fp32 residual and fp16 blocks, banded sliding-window attention, DCW in closed Haar form, planner decode loop with CPU top-p (ZLUDA sort), FSQ without the package, resident pipeline |
| `scripts\qwen_tts.py`, `scripts\qwen_tts_kern.py`, Qwen3-TTS part of `api\pipelines.py` | Uses the original Qwen3-TTS model classes, prompt building and codec from [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (commit `022e286`, not included; loaded from a local clone with transformers 4.57.3 in a separate pydeps folder). Replaced: the generation loop (same logit processing as the HF generate path: repetition penalty, min new tokens, suppressed tokens, temperature, top-k), the librosa/soundfile parts used for cloning (Slaney mel filterbank after librosa's formulas, windowed-sinc resampling after torchaudio's method, WAV reading). Decode kernels follow the pattern of our `scripts\zaya_schnell.py`. | Apache-2.0, Copyright Alibaba Qwen team | Decode kernels (GEMV, RMSNorm, QK-norm+RoPE, flash decoding, SwiGLU) launched directly via HIP, KV-cache handling, residency (layer freeing), length cap, determinism (rocBLAS atomics off) |
| `scripts\flito.py`, FLiTo part of `api\pipelines.py` | Loads and runs Apple's [FLiTo / LiTo code](https://github.com/apple-aiml-research/ml-flito) (not included, unchanged, imported from a local copy). Re-implemented after it: the image preprocessing of its demo (crop, pad, alpha-weighted resize), the 3DGS `.ply` layout of `plibs.gs_utils.save_ply`, the vertex-colour bake of `lito.models.sdf_mesh.bake_vertex_rgb` (on the GPU instead of scipy's KD-tree). | Apple sample-code licence ("Apple Software"), Copyright (C) 2026 Apple Inc. | Placeholders for the training-only packages, `weights_only` loading, the tokenizer without its spconv mesh decoder (the mesh runs through LiTo's sparse head with our FlexGEMM stand-in), fp16 autocast instead of bf16, attention through our gfx906 flash kernel (head dim 64 in the v7 layout), chroma-key background removal (`scripts\freisteller.py`) |
| `scripts\trellis2_zluda.py`, TRELLIS.2 part of `api\pipelines.py` | Loads and runs Microsoft's [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (commit `75fbf01`; not included, unchanged, imported from a local copy): pipeline, samplers, networks and `o_voxel.postprocess`. | MIT, Copyright (c) Microsoft Corporation | Call forms of `flash_attn` on our gfx906 flash kernel, stand-in for O-Voxel's CUDA hash map (sorted int64 keys), fp16 weights with fp32 residual instead of bf16, loading on demand and release before decoding, progress, chroma-key background removal with shadow removal instead of RMBG-2.0; mesh clean-up, remesh, UV and bake through the stand-ins in `scripts\grog3d_zluda\shim` (no nvdiffrast, no Grog3D code) |
| `scripts\flux3_klein.py` | Re-implementation of the FLUX 3 Image Klein DiT from [black-forest-labs/flux-3-image-klein](https://github.com/black-forest-labs/flux-3-image-klein) (read only, no code copied), built from musubi-tuner's FLUX.2 blocks | Apache-2.0 | Mapping onto FLUX.2 single-stream blocks, all kernels |
| `scripts\ideogram46.py`, `ideogram46_latent.py`, `ideogram_kernel.py`, Ideogram part of `api\pipelines.py` | Re-implementation of the Ideogram 4.6 dev pipeline from [ideogram-oss/ideogram4.6](https://github.com/ideogram-oss/ideogram4.6) (`modeling_ideogram4_6.py`, `pipeline_ideogram4_6.py`, `scheduler.py`, `snapback.py`; read only). Numerical values taken over: model sizes, sampler preset, position offsets, and the latent normalisation table in `ideogram46_latent.py` (from `latent_norm.py`). | Apache-2.0, Copyright Ideogram AI | The computation, fp32 residual and fp32 outputs before the post-norms, W8A8 with rotation, kernels (RMSNorm·scale→int8, post-norm+gate+residual, QK-RMSNorm+RoPE for head_dim 256), w1/w3 as one GEMM, flash attention for head_dim 256 |
| `scripts\flung.py`, `flung_probe.py`, `flung_kernel.py`, `flung_bench.py`, FLUNG part of `api\pipelines.py` | Load and patch the reference code of [black-forest-labs/flung-8b](https://huggingface.co/black-forest-labs/flung-8b) (`modeling_flung.py`, `generation_flung.py`, downloaded with the model, not included here). The fused block and the fp32-residual block follow the structure of its `FlungBlock.forward`; the sampler stays BFL's. | CC BY-NC 4.0 (non-commercial, like the model) | fp32 residual stream, W8A8, kernels (QK-RMSNorm+RoPE for head_dim 64, LayerNorm+modulation+int8 and SwiGLU+int8 for width 3584), modulation tables, top-k nucleus, benchmark |
| `scripts\grog3d_zluda\shim\_grid_crossings_C.py` | Port of `csrc/grid_crossings.cu` of Meta [Grog3D](https://github.com/facebookresearch/grog3d) (commit `0522624e62ed656937bc6124c1ad338ef4ed14f0`) to vectorised PyTorch; that file adapts parts of TRELLIS.2 (MIT, Microsoft) | **FAIR Noncommercial Research License** (non-commercial research only), Copyright Meta Platforms, Inc. and affiliates. This file is not Apache-2.0. License text: `scripts\grog3d_zluda\LICENSE-FAIR-Grog3D.txt` | Vectorisation in PyTorch, record layout as the kernel's loop order |
| `scripts\grog3d_zluda\shim\cumesh\remeshing.py` | Port of `remesh_narrow_band_dc` of [CuMesh](https://github.com/JeffreyXiang/CuMesh) (`cumesh/remeshing.py`, `src/remesh/simple_dual_contour.cu`, as vendored in Grog3D) | MIT, Copyright (c) 2025 Jianfeng Xiang (`scripts\grog3d_zluda\shim\LICENSE-MIT-CuMesh.txt`) | Dual contouring and hash lookups in PyTorch (sorted int64 keys, `searchsorted`) |
| `scripts\grog3d_zluda\shim\flex_gemm\ops\grid_sample.py` | Follows `grid_sample_torch` of [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) (as vendored in Grog3D) | MIT, Copyright (c) 2025 Jianfeng Xiang (`scripts\grog3d_zluda\shim\LICENSE-MIT-FlexGEMM.txt`) | Lookup over sorted keys instead of a hash map, chunking |

The other files under `scripts\grog3d_zluda\` are own code (Apache-2.0): the runner, the PyTorch replacements for the
CUDA extensions that Grog3D imports (`flash_attn`, `xformers`, `flex_gemm` convolution, `cumesh` mesh repair, `nvdiffrast`
rasteriser, `_fps_C`) written against their APIs, the perceiver kernel and the ZLUDA sort workaround (`shim\einzig.py`).
The grouped UV atlas (`shim\cumesh\uv_gruppen.py`) re-implements the method of trellis2-cuda's `csrc/uv_atlas.cpp`
(Apache-2.0, Copyright 2026 Suvaditya Mukherjee) without taking code over; `_fps_C.py` reproduces the behaviour of
PyTorch3D's farthest point sampling (BSD-3-Clause) without its code.

### Test images

`dataset\pipeline_test\fern.jpg`, `lens.jpg`, `pavilion.jpg` were generated by the project author with Google Gemini
(image model "Nano Banana") for an earlier app of this project. They are AI-generated and may carry Google's SynthID
watermark. No third-party photographs are included.

The input images in `docs\results\trellis2_beispiele.jpg` (chest, teapot, helmet) were generated with this project's own
server (FLUX.2 klein base 4B); the 3D models shown next to them with TRELLIS.2.

### Ideas and methods (no code taken)

- Turbo attention (int8 Q·Kᵀ with K smoothing) follows the method of SageAttention (Zhang et al., 2024).
- The Hadamard rotation before int8 quantisation (`scripts\w8a8.py` `had_rot`, the FWHT kernels in
  `scripts\flung_kernel.py`) follows QuaRot (Ashkboos et al., 2024) and SpinQuant (Liu et al., 2024).
- The API server implements the endpoints of Unsloth Studio used by the APG test scripts, for compatibility only.

## Not included, obtained separately

These are needed at run time but are **not** distributed with this repository. Their own licenses apply.

| Component | Source | License |
|---|---|---|
| ZLUDA rel.5e71745 (ROCm 5 build) | [lshqqytiger/ZLUDA](https://github.com/lshqqytiger/ZLUDA/releases) | Apache-2.0 or MIT |
| AMD HIP SDK 5.7.1 (rocBLAS, hipRTC) | [AMD](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) | AMD license terms; rocBLAS MIT |
| PyTorch, diffusers, transformers, safetensors and other Python packages | PyPI / download.pytorch.org, versions in `env\venv-zluda-freeze.txt` | their respective licenses |
| PySide6 (control GUI) | PyPI | LGPL-3.0 |
| Model weights: FLUX.2 klein 4B/9B, FLUX 3 Image Klein, FLUNG 8B, Ideogram 4.6 dev, Wan2.2-TI2V-5B, LongCat-Video and LongCat-Video-Avatar 1.6, Qwen3-4B text encoder | Hugging Face model pages of Black Forest Labs, Ideogram AI, Wan-AI, meituan-longcat and Qwen | see each model card; Black Forest Labs models have their own license terms that differ between models |
| Grog3D code (`git clone` of facebookresearch/grog3d with its `third_party`) and weights ([facebook/grog3d](https://huggingface.co/facebook/grog3d)), used by `scripts\grog3d_zluda` and the API | Meta | FAIR Noncommercial Research License (code, Grog3D flows, VGGT-Omega); third_party parts keep theirs (TRELLIS.2 MIT, CuMesh MIT, FlexGEMM MIT, nvdiffrast NVIDIA Source Code License) |
| Qwen3-TTS 12Hz 1.7B weights ([VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign), [CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice), [Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base), each with the 12 Hz speech tokenizer) and transformers 4.57.3, huggingface_hub 0.36.2, tokenizers 0.22.2 (PyPI, installed locally into pydeps), used by `scripts\qwen_tts.py` and the API | Qwen (Alibaba Cloud); Hugging Face | Apache-2.0 |
| FLiTo weights ([apple/FLiTo](https://huggingface.co/apple/FLiTo): `flito_1step.ckpt`, `lito_new_ft_voxel.ckpt`, `lito_ovoxel_head.ckpt` for the PBR mesh), used by `scripts\flito.py` and the API | Apple Inc. | **Apple Machine Learning Research Model License: research purposes only** (non-commercial scientific research; no commercial use, product development or use in products; model derivatives are limited in the same way). Attribution: "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement." |
| DINOv2 ViT-L/14 with registers ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) code and `dinov2_vitl14_reg4_pretrain.pth`), TRELLIS ([microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) at `442aa1e`, its sparse-structure decoder from [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large)) and [FlexiCubes](https://github.com/MaxtirError/FlexiCubes) (`815e075`, fork of nv-tlabs/FlexiCubes), used by FLiTo; for FLiTo's PBR mesh the shape and material decoders of [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) (the files in the Grog3D folder, same SHA-256 as FLiTo pins) | Meta Platforms; Microsoft; NVIDIA | Apache-2.0; MIT (TRELLIS, TRELLIS.2); Apache-2.0 |
| TRELLIS.2 code ([microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2)) and weights ([microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), sparse-structure decoder from [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large)), used by `scripts\trellis2_zluda.py` and the API | Microsoft | MIT |
| DINOv3 ViT-L/16 ([facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)), image features for TRELLIS.2 | Meta Platforms | DINOv3 License (commercial use allowed; trade-control rules and no military, weapons or nuclear use; redistribution only with the licence) |
| ACE-Step 1.5 weights ([ACE-Music/Ace-Step1.5](https://huggingface.co/ACE-Music/Ace-Step1.5): turbo DiT, 5 Hz LM, VAE, Qwen3-Embedding-0.6B; [ACE-Music/acestep-v15-xl-turbo](https://huggingface.co/ACE-Music/acestep-v15-xl-turbo)), used by `scripts\ace_step.py` and the API | ACE-Music (ACE Studio, StepFun); text encoder Qwen (Alibaba Cloud) | MIT (Qwen3-Embedding: Apache-2.0); the model card states the generated music may be used commercially |
| MOSS-SoundEffect v2.0 weights ([OpenMOSS-Team/MOSS-SoundEffect-v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0)): DiT, DAC VAE and Qwen3-1.7B text encoder, used by `scripts\moss_sfx.py` and the API | OpenMOSS / MOSS AI; text encoder Qwen (Alibaba Cloud) | Apache-2.0 |
| GSM8K test and HumanEval (benchmark data for `scripts\flung_bench.py`, fetched into `output\bench_daten`) | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval) | MIT |

## Credits

- **2 Solution** for La Ruota and its gfx906 flash-attention kernel, the starting point of all our attention kernels.
- **kohya-ss** for musubi-tuner.
- **lshqqytiger** and the ZLUDA authors.
- **Black Forest Labs** (FLUX.2, FLUX 3, FLUNG), **Ideogram AI** (Ideogram 4.6 dev), **Alibaba Wan team** (Wan 2.2),
  **Meituan LongCat team** (LongCat-Video-Avatar), **Qwen team** for the models and their reference code.
- **Meta FAIR** for Grog3D, **Jianfeng Xiang** for CuMesh and FlexGEMM, **Microsoft** for TRELLIS.2,
  **Suvaditya Mukherjee** for trellis2-cuda.
- **Apple** for FLiTo and LiTo, **Meta** for DINOv2, **Microsoft** for TRELLIS, **NVIDIA** for FlexiCubes.
