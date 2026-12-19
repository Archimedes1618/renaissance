# Renaissance

**Current diffusion models on AMD Instinct MI50/MI60 (gfx906) under Windows.**
Image generation, video, talking avatars and LoRA training on GPUs that today's ROCm no longer supports.

The gfx906 cards (Instinct MI50/MI60, 32 GB HBM2) are cheap on the second-hand market and still have plenty of
memory bandwidth, but current PyTorch and ROCm releases have dropped them. Renaissance runs CUDA PyTorch on them
under Windows through [ZLUDA](https://github.com/lshqqytiger/ZLUDA). On top of that it adds its own gfx906 kernels:
flash attention, int8 GEMMs and fused layers. With these, the cards run models released in late 2026
two to three times faster than the project's own starting point, which already used a gfx906 flash kernel.

> **Status:** a working research setup by one developer, tested on one machine (2× MI60, Windows 11). Server, GUI
> and launch scripts work from any folder; some older measurement scripts still expect `C:\flux-train`, and most
> measurement reports are written in German. Expect rough edges.

![FLUX 3 Image Klein at 1024 px: Gold, baseline, hd and superspeed side by side](docs/results/readme_flux3_stages.jpg)
*FLUX 3 Image Klein, 1024 px, 16 steps, one MI60. The all-fp32 reference, the project's starting point and two
Renaissance stages: `superspeed` produces the same picture 2.5 times faster.*

## Results

Every timing below is measured on **one MI60** and covers denoising only (no text encoder, no VAE), unless noted.
The baseline is the project's starting point of 24 Nov 2026 on the same card: the original La Ruota flash kernel
and fp16 mixed precision, but none of the kernels and int8 paths described below. Plain PyTorch attention would be
slower still.

![Speed-up with Renaissance superspeed per model](docs/results/readme_speedup.png)

| Model | Task | Baseline | Renaissance `superspeed` | Speedup |
|---|---|---|---|---|
| FLUX.2 klein base 4B + LoRA | image, 20 steps, CFG, 1024 / 2048 px | 128 s / 814 s | 50 s / 326 s | **2.6× / 2.5×** |
| FLUX.2 klein 4B (distilled) | image, 8 steps, 1024 / 2048 px | 26.2 s / 163 s | 10.7 s / 66 s | **2.4× / 2.5×** |
| FLUX.2 klein 9B (distilled) | image, 8 steps, 1024 / 2048 px | 59.2 s / 397 s | 23.1 s / 143 s | **2.6× / 2.8×** |
| FLUX 3 Image Klein | image, 16 steps, 1024 / 2048 px | 59.2 s / 416 s | 23.7 s / 167 s | **2.5× / 2.5×** |
| Ideogram 4.6 dev (9.3B) | image and editing, 12 steps, 1024 / 2048 px | 79 s / – | 33 s / 224 s ² | **2.4×** |
| Wan 2.2 TI2V-5B | video 720p, 33 frames, 50 steps, CFG | 799 s | 355 s (one card), 180 s (two cards) | **2.3×**, **4.4×** on two cards |
| Wan 2.2 TI2V-5B | video 720p, 121 frames (5 s), two cards | – | 20 min denoising, about 26 min per clip | – |
| LongCat-Video-Avatar 1.6 (13.6B) | talking video from photo + audio, 736×544, per step | 276 s ¹ | 109 s (one card), 60 s (two cards, context parallel) | **2.5×** ¹, **4.5×** ¹ on two cards |
| LongCat-Video-Avatar 1.6 (13.6B) | 71 s showcase video, 22 sections, one card | does not fit on one card in fp16 | 5 h 55 min, peak 24.1 GB (projected about 3 h 20 min on two cards) | – |
| FLUX.2 klein base 4B LoRA training | 512 px, batch 1, per step | 9.75 s (bf16) | 1.60 s (mixed + int8 base) | **6×** |

¹ LongCat does not fit on one 32 GB card in fp16, so the baseline exists only per transformer block. One block was
measured at every stage under identical conditions (5.75 s baseline, 2.34 s `superspeed`) and multiplied by 48
blocks. The same projection gives 112 s for `superspeed`, 3 % above the 109 s measured in the real run.

² Ideogram: at 2048 px the baseline was not measured; `hd` takes 430 s there. `quality` runs like `hd`, because the
fp16 and int8 weight sets do not fit on one card together.

The table and charts predate the project's own int8 GEMM (12 Dec 2026), which takes a further 2–7 % off every
`speed` and `superspeed` pass at bit-identical output. Measured so far: FLUX.2 klein base 4B + LoRA at 1024 px,
`superspeed`, 50.6 s → 46.9 s with a pixel-identical image. The other rows have not been re-measured as whole runs
([MESSWERTE.md](MESSWERTE.md), section 4.16).

Reports with all numbers, settings and image comparisons (German):
[presets and FLUX.2 4B](docs/zusammenfassung_presets.md) ·
[FLUX.2 klein 9B](docs/klein9b_messung.md) ·
[FLUX 3 Image Klein](docs/flux3_klein_messung.md) ·
[Ideogram 4.6 dev](docs/ideogram46_messung.md) ·
[Wan 2.2](docs/wan5b_messung.md) ·
[LongCat-Video-Avatar](docs/longcat_avatar_messung.md) ·
[FLiTo vs. B200 / M5 Max](docs/flito_messung.md) ·
[all measurements](MESSWERTE.md).

Sample outputs: [LongCat avatar showcase video](docs/results/avatar_showcase_superspeed.mp4),
[Wan 2.2 5-second clip](docs/results/wan5b_katzen_121f_superspeed.mp4).

## Speed stages

Every model can run at one of five stages, chosen per job. "Gold" is the same model computed entirely in fp32.

![FLUX.2 klein base 4B at 2048 px: denoising time per stage](docs/results/readme_stages.png)

| Stage | What it does | Distance to Gold |
|---|---|---|
| `hd` | Flash attention v7, otherwise unchanged | as close as the original fp16 path |
| `hdfast` | adds fp16 weights, merged LoRA and fused kernels | no measurable loss |
| `quality` | `hdfast` for the first 40 % of steps, then int8 | about 31 dB (28 dB before the rotation); composition and details stay |
| `speed` | int8 weights and activations (W8A8) for all block linears, Hadamard-rotated | about 29 dB (25 dB before the rotation); same image, small details change |
| `superspeed` | `speed` plus int8 Q·Kᵀ in attention, q/k Hadamard-rotated per head | like `speed` |

The int8 stages keep composition, pose and colours. What changes are small details, such as a button or a strand of
hair. The reports show side-by-side comparisons.

## What is inside

- **Flash attention for gfx906**: kernels v7 and Turbo (int8 Q·Kᵀ with `v_dot4_i32_i8`), developed from the
  gfx906 kernel of [La Ruota](https://github.com/2S-2Solution/la-ruota) (BSD-3). On one MI60 at video sequence
  lengths (27k tokens): 13.9 TF fp16 and 17.1 TF with int8 Q·Kᵀ, against 7.1 TF for the original kernel and
  4.7 TF for PyTorch's attention.
- **W8A8 with an int8 GEMM of our own**: per-token int8 activations and per-channel int8 weights. The image and
  video models run them through our own `v_dot4_i32_i8` kernel, which does the rescale, bias, gate and residual in
  its epilogue; the result is bit-identical to `rocblas_gemm_ex` with packed int8x4, which the chat models still
  use. About 39 TOPS on one MI60 including quantisation, rotation and rescale (36 over rocBLAS), against 9–10 TF
  for fp16 GEMMs. Both GEMMs sit at about 82 % of what `sdot4` can deliver on this card.
- **Fused kernels**: QK norm + RoPE, LayerNorm + modulation + quantisation, dequant + gate + residual, and the Wan
  counterparts. They remove most of the elementwise PyTorch work between GEMMs.
- **Numerics for fp16 hardware**: gfx906 has no bf16 units. The residual stream stays in fp32 where models trained
  in bf16 would overflow fp16 (LongCat reaches 13.6 million in its FFN outputs). The VAE decodes in strips or tiles
  so that convolutions under ZLUDA do not need gigabytes of workspace.
- **Two-card use**: the API server runs one worker per card. For Wan, CFG is split across both cards (conditional
  and unconditional pass in parallel), bit-identical to the one-card result. LongCat uses context parallelism
  (Ulysses, from the original code) with the exchange routed through pinned host memory, because ZLUDA has no NCCL
  and direct card-to-card copies are unreliable here: 1.83× per step on two cards.
- **FLUNG 8B chat** (Black Forest Labs' language flow model) through an OpenAI-compatible endpoint
  (`/v1/chat/completions`, streaming): about 5.8x faster than fp16 on one MI60 at the same GSM8K accuracy.
- **ZAYA1.5 8B chat** (Zyphra's mixture-of-experts reasoning model) on our own decode path
  (`scripts\zaya_schnell.py`, 7 HIP kernels per layer instead of transformers and rocBLAS): about 220 tokens/s with
  int8 weights on one MI60 instead of 4, optional thinking, GSM8K-200 91.5 %.
- **Grog3D (Meta) photos to 3D**: 1–16 photos become a textured 3D mesh (GLB) on one MI60, with the models resident
  about 1 min without and under 2 min with texture for 4 photos. Meta's CUDA extensions (flash_attn, xformers, FlexGEMM, CuMesh, nvdiffrast) are
  replaced by PyTorch shims, plus a varlen cross-attention kernel for the point perceiver and a workaround for a ZLUDA
  bug: `torch.sort` returns wrong indices for 32-bit keys beyond ~4100 elements ([scripts/grog3d_zluda](scripts/grog3d_zluda/README.md)).
  In the GUI, the result opens in a small WebGL viewer.

  ![Grog3D in the Create tab: four photos, the textured room in the 3D viewer](docs/results/readme_grog3d_gui.jpg)
- **FLiTo (Apple) image to 3D**, research use only (Apple Machine Learning Research Model License): one image becomes
  3D Gaussians and a vertex-coloured mesh (GLB), optionally with metallic/roughness or as Apple's preview PBR mesh.
  From image to 3D Gaussians takes about 3.8 s on one MI60, against 0.2 s on a B200 and 3.2 s on an M5 Max
  (Apple's figures); the SDF mesh about 3.8 s, against 0.5 s and about 6 s. **These numbers are only a rough
  guide**: the B200 and M5 Max values are Apple's, over other objects and with another precision and compiler
  ([report, German](docs/flito_messung.md), `scripts\flito.py`).
- **TRELLIS.2 4B (Microsoft) image to 3D**, MIT licence: one image of an object becomes a GLB with PBR texture (base
  colour, metallic, roughness) and real geometry. On one MI60, 500,000 faces and a 2048² texture: 1.4 to 2.5 min per
  object at 512³ (three objects, peak 15 GB), 5.5 and 18 min at 1024³ (a teapot and a chest, peak 22 GB).
  The flow transformers compute with fp16 weights and an fp32 residual, closer to fp32 than the original bf16
  (relative error about 0.1 % instead of 1–2.5 %). Same seed, same file. Microsoft's code stays unchanged; CUDA
  extensions, nvdiffrast and the non-commercial background removal are replaced (`scripts\trellis2_zluda.py`).

  ![TRELLIS.2 at 512³: chest, teapot and helmet, each with the input image, two views and the shape alone](docs/results/trellis2_beispiele.jpg)
- **GUI and HTTP API server** for all models: images, videos, talking avatars and 3D scenes from one Create tab, a job queue
  over both cards, and a Models tab that downloads every model from Hugging Face. When something is missing, the
  GUI says what: a licence not accepted, no login, a full disk. The FLUX.2 endpoints are compatible with the Unsloth
  Studio API used by the APG test scripts ([api/README.md](api/README.md), [gui/README.md](gui/README.md)).
- **LoRA training** through a modified [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) with flash attention,
  mixed precision and an optional int8 base.

## Hardware and software

| | Tested |
|---|---|
| GPU | 2× AMD Instinct MI60 32 GB (gfx906), PCIe; MI50 32 GB should behave the same. Radeon VII and MI50 16 GB are untested. |
| OS | Windows 11 Pro |
| Runtime | ZLUDA rel.5e71745 (ROCm 5 build), AMD HIP SDK 5.7.1 (rocBLAS, hipRTC), Python 3.12.10 |
| Python packages | torch 2.7.1+cu118, diffusers 0.40.0, transformers 5.17.0 (full list: `env\venv-zluda-freeze.txt`) |

## Getting started

Setup is manual for now. The step-by-step guide is [WIEDERHERSTELLEN.md](WIEDERHERSTELLEN.md) (German). In short:

1. Clone the repository. Server, GUI and the launch scripts in `scripts\` find their folders relative to the clone;
   some older measurement scripts still expect `C:\flux-train`.
2. Extract Python 3.12.10, the HIP SDK 5.7.1 libraries and ZLUDA into the folders named in the guide.
3. Create `venv-zluda` from `env\venv-zluda-freeze.txt` and copy three ZLUDA DLLs into PyTorch. Create `venv-gui`
   with PySide6 and requests.
4. Start the GUI (`gui\start_gui.cmd`) and download models in the **Models** tab. Weights are not part of this
   repository. Gated models need a Hugging Face login and the licence accepted on the model page; the tab explains
   what is missing.
5. Start the server in the GUI and create images, videos or avatars in the **Create** tab. You can also run a model
   script directly on a free card with `scripts\auf_karte.ps1 -Karte 1 -Skript <script>`.

## Known limitations

- Windows only. Everything runs through ZLUDA, so CUDA-only packages such as bitsandbytes, Triton and
  flash-attn do not work.
- Direct GPU-to-GPU copies return wrong data on this setup. Multi-card work goes through the CPU or separate
  processes.
- The first run of a new configuration compiles kernels and can take several minutes.
- Models larger than one card's 32 GB only run in the int8 stages.

## Licence and credits

Renaissance's own code is licensed under the [Apache License 2.0](LICENSE). Third-party code keeps its licence.
[THIRD_PARTY.md](THIRD_PARTY.md) lists every external component, every modified or ported file and every dependency
that is not distributed here. Model weights are not included. Each model has its own licence, and some Black Forest
Labs models are non-commercial.

Built on the work of 2 Solution (La Ruota), kohya-ss (musubi-tuner), lshqqytiger and the ZLUDA authors,
Black Forest Labs, the Alibaba Wan team, the Meituan LongCat team and the Qwen team.

The previous project README (German) is archived at [docs/archiv/README_2026-12.md](docs/archiv/README_2026-12.md).
