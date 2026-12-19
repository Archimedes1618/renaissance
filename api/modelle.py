r"""Model catalogue and downloads for Renaissance (08.12.2026).

Every model the server can run is described here: which Hugging Face repositories and files it needs, how big the
download is, which licence applies and whether the repository is gated (licence must be accepted on the website).
Models are found in this order:
  1. a local folder from config.json "model_paths" {source_id: folder} (e.g. an existing D:\models\... download),
  2. the Hugging Face cache (config "hf_cache_dir", otherwise the huggingface_hub default).
Downloads go into the Hugging Face cache and run in their own process (this file as a script), so the server and
the GUI can both start them, show progress and cancel them.

Command line (venv-zluda python):
  python modelle.py status                 JSON with the state of every model
  python modelle.py download <model_id>    JSON lines: {"event": "progress"|"done"|"error", ...}
"""
import fnmatch
import json
import os
import shutil
import sys
import threading
import time

API = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(API)
CONFIG_PFAD = os.environ.get("FT_API_CONFIG", os.path.join(API, "config.json"))
CACHE_DIR = os.path.join(WURZEL, "cache")  # converted files (e.g. FLUX.2 VAE in BFL format), not in git

# --- sources: one Hugging Face repository (or part of one) ------------------------------------------------------
# "dateien": allow_patterns for the download; "pflicht": files that must exist for the source to count as ready.
QUELLEN = {
    "flux2-klein-base-4b": {
        "repo": "black-forest-labs/FLUX.2-klein-base-4B", "gated": False, "lizenz": "Apache-2.0",
        "dateien": ["flux-2-klein-base-4b.safetensors", "vae/*", "text_encoder/*", "tokenizer/*"],
        "pflicht": ["flux-2-klein-base-4b.safetensors", "vae/diffusion_pytorch_model.safetensors",
                    "text_encoder/model-00001-of-00002.safetensors", "tokenizer/tokenizer.json"],
    },
    "flux2-klein-4b": {
        "repo": "black-forest-labs/FLUX.2-klein-4B", "gated": False, "lizenz": "Apache-2.0",
        "dateien": ["flux-2-klein-4b.safetensors"],
        "pflicht": ["flux-2-klein-4b.safetensors"],
    },
    "flux2-klein-9b": {
        "repo": "black-forest-labs/FLUX.2-klein-9B", "gated": True, "lizenz": "FLUX Non-Commercial License",
        "dateien": ["flux-2-klein-9b.safetensors", "text_encoder/*", "tokenizer/*", "vae/*"],
        "pflicht": ["flux-2-klein-9b.safetensors", "text_encoder/model-00001-of-00004.safetensors",
                    "tokenizer/tokenizer.json"],  # vae/ optional: the 9B uses the FLUX.2 4B VAE if it is missing
    },
    "flux3-image-klein": {
        "repo": "black-forest-labs/flux-3-image-klein", "gated": True, "lizenz": "FLUX Community License v1.0",
        "dateien": ["model.safetensors", "ae.safetensors", "text_encoder/*"],
        "pflicht": ["model.safetensors", "ae.safetensors", "text_encoder/model-00001-of-00002.safetensors"],
    },
    "ideogram-4.6-dev": {
        "repo": "ideogram-ai/Ideogram-4.6-dev", "gated": True,
        "lizenz": "Ideogram 4.6 Non-Commercial (commercial use under US$1M annual revenue)",
        "dateien": ["transformer/*", "text_encoder/*", "tokenizer/*", "vae/*", "scheduler/*", "model_index.json",
                    "model_licenses/*"],
        "pflicht": ["transformer/diffusion_pytorch_model.safetensors.index.json",
                    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors", "text_encoder/model.safetensors",
                    "tokenizer/tokenizer.json", "vae/diffusion_pytorch_model.safetensors"],
    },
    "wan22-ti2v-5b": {
        "repo": "Wan-AI/Wan2.2-TI2V-5B", "gated": False, "lizenz": "Apache-2.0",
        "dateien": ["diffusion_pytorch_model*", "config.json", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.2_VAE.pth",
                    "google/umt5-xxl/*"],
        "pflicht": ["diffusion_pytorch_model.safetensors.index.json", "models_t5_umt5-xxl-enc-bf16.pth",
                    "Wan2.2_VAE.pth", "google/umt5-xxl/tokenizer.json"],
    },
    "longcat-avatar-1.6": {
        "repo": "meituan-longcat/LongCat-Video-Avatar-1.6", "gated": False, "lizenz": "MIT",
        "dateien": ["config.json", "model_index.json", "base_model/*", "loraA/*", "loraB/*", "scheduler/*",
                    "whisper-large-v3/*.json", "whisper-large-v3/*.txt", "whisper-large-v3/model.safetensors"],
        "pflicht": ["base_model/diffusion_pytorch_model.safetensors.index.json", "loraA/lora.safetensors",
                    "loraB/lora.safetensors", "whisper-large-v3/model.safetensors"],
    },
    "flung-8b": {
        "repo": "black-forest-labs/flung-8b", "gated": False, "lizenz": "CC BY-NC 4.0",
        "dateien": ["model.safetensors", "*.json", "*.py", "merges.txt", "vocab.json", "LICENSE", "NOTICE_TOKENIZER"],
        "pflicht": ["model.safetensors", "modeling_flung.py", "generation_flung.py", "configuration_flung.py",
                    "tokenizer.json"],
    },
    "zaya1.5-8b-diffusion": {
        "repo": "Zyphra/ZAYA1.5-8B-Diffusion", "gated": False, "lizenz": "Apache-2.0",
        # the diffusion draft heads (draft-heads.safetensors, 1.3 GB) are only used by Zyphra's vLLM: not needed
        "dateien": ["model-*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
                    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "README.md"],
        "pflicht": ["model.safetensors.index.json", "model-00001-of-00041.safetensors",
                    "model-00041-of-00041.safetensors", "config.json", "tokenizer.json", "chat_template.jinja"],
    },
    "longcat-video-base": {
        "repo": "meituan-longcat/LongCat-Video", "gated": False, "lizenz": "MIT",
        "dateien": ["text_encoder/*", "tokenizer/*", "vae/*"],
        "pflicht": ["text_encoder/model.safetensors.index.json", "tokenizer/tokenizer.json",
                    "vae/diffusion_pytorch_model.safetensors"],
    },
    # Grog3D (Meta): photos -> textured 3D mesh. Runs from a local folder only (model_paths "grog3d"): Meta's code
    # (git clone in code\), the weights (weights\) and an own venv (venv\) with trimesh/scipy/xatlas, set up as in
    # scripts\grog3d_zluda\README.md; a Hub download alone is not enough.
    "grog3d": {
        "repo": "facebook/grog3d", "gated": True, "lizenz": "FAIR Noncommercial Research License",
        "dateien": ["*"],
        "pflicht": ["code/grog3d/inference/pipeline.py", "weights/ss_flow.pt", "weights/geo_flow.pt",
                    "weights/tex_flow.pt", "weights/vggt_omega_1b_512.pt", "venv/Scripts/python.exe"],
    },
    # FLiTo 1-step (Apple, image -> 3D): research port in scripts\flito.py. One local folder with the Apple code
    # (github.com/apple-aiml-research/ml-flito), the weights (huggingface.co/apple/FLiTo: flito_1step.ckpt,
    # lito_new_ft_voxel.ckpt), DINOv2 ViT-L/14-reg (code + weights, Apache-2.0), TRELLIS at the commit FLiTo pins with
    # FlexiCubes (MIT / Apache-2.0) and TRELLIS's sparse-structure decoder (MIT). No Hub download from the server.
    "flito-laufzeit": {
        "repo": "apple/FLiTo", "gated": False,
        "lizenz": "Apple Machine Learning Research Model License (research purposes only)",
        "dateien": ["*"],
        "pflicht": ["code/src/lito/trainers/lito_dit_trainer.py", "weights/flito_1step.ckpt",
                    "weights/lito_new_ft_voxel.ckpt", "dinov2/hubconf.py",
                    "dinov2_weights/dinov2_vitl14_reg4_pretrain.pth", "trellis/trellis/__init__.py",
                    "trellis/trellis/representations/mesh/flexicubes/flexicubes.py",
                    "trellis_ss/ss_dec_conv3d_16l8_fp16.safetensors"],
    },
    # TRELLIS.2-4B (Microsoft, image -> textured 3D mesh), runner scripts\trellis2_zluda.py. One local folder: code\ =
    # github.com/microsoft/TRELLIS.2 (75fbf01), weights\ = microsoft/TRELLIS.2-4B plus ss_dec_conv3d_16l8_fp16 from
    # microsoft/TRELLIS-image-large in ckpts\ and the DINOv3 ViT-L/16 folder. Runs with the Python of the Grog3D venv
    # (trimesh, xatlas, scipy, fast-simplification). No Hub download from the server.
    "trellis2-laufzeit": {
        "repo": "microsoft/TRELLIS.2-4B", "gated": False, "lizenz": "MIT (image features: DINOv3 License)",
        "dateien": ["*"],
        "pflicht": ["code/trellis2/pipelines/trellis2_image_to_3d.py", "code/o-voxel/o_voxel/postprocess.py",
                    "weights/pipeline.json", "weights/ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
                    "weights/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
                    "weights/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
                    "weights/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
                    "weights/ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
                    "weights/ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
                    "weights/ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
                    "weights/ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
                    "weights/dinov3-vitl16-pretrain-lvd1689m/model.safetensors"],
    },
    # MOSS-SoundEffect v2.0 (OpenMOSS / MOSS AI): text -> sound effect, 48 kHz mono, up to 30 s. Our own runner
    # (scripts\moss_sfx.py) needs only the weights, not the MOSS-TTS package.
    "moss-sfx-v2": {
        "repo": "OpenMOSS-Team/MOSS-SoundEffect-v2.0", "gated": False, "lizenz": "Apache-2.0",
        "dateien": ["transformer/*", "text_encoder/*", "tokenizer/*", "vae/*", "scheduler/*", "model_index.json",
                    "README.md"],
        "pflicht": ["transformer/diffusion_pytorch_model.safetensors", "transformer/config.json",
                    "text_encoder/model-00001-of-00002.safetensors", "text_encoder/model-00002-of-00002.safetensors",
                    "tokenizer/tokenizer.json", "vae/vae_128d_48k.pth"],
    },
    # ACE-Step 1.5 (ACE-Music): text (+ lyrics) -> music, 48 kHz stereo. The bundle holds the text encoder
    # (Qwen3-Embedding-0.6B), the 5 Hz planner LM, the VAE and the 2B turbo DiT; the 4B XL-turbo DiT is a separate
    # repository. Our own runner (scripts\ace_step.py) needs only these files, not the ACE-Step package.
    "ace-step-1.5": {
        "repo": "ACE-Music/Ace-Step1.5", "gated": False, "lizenz": "MIT",
        "dateien": ["Qwen3-Embedding-0.6B/*", "acestep-5Hz-lm-1.7B/*", "acestep-v15-turbo/*", "vae/*", "config.json",
                    "README.md"],
        "pflicht": ["Qwen3-Embedding-0.6B/model.safetensors", "Qwen3-Embedding-0.6B/tokenizer.json",
                    "acestep-5Hz-lm-1.7B/model.safetensors", "acestep-5Hz-lm-1.7B/tokenizer.json",
                    "acestep-v15-turbo/model.safetensors", "acestep-v15-turbo/silence_latent.pt",
                    "vae/diffusion_pytorch_model.safetensors"],
    },
    "ace-step-1.5-xl-turbo": {
        "repo": "ACE-Music/acestep-v15-xl-turbo", "gated": False, "lizenz": "MIT",
        "dateien": ["model-*.safetensors", "model.safetensors.index.json", "config.json", "silence_latent.pt",
                    "README.md"],
        "pflicht": ["config.json", "model-00001-of-00004.safetensors", "model-00004-of-00004.safetensors",
                    "silence_latent.pt"],
    },
    # Qwen3-TTS 12Hz 1.7B (Qwen): speech in 10 languages. Three checkpoints (voice design from a description, 9 preset
    # voices, voice cloning) plus a local runtime: the Qwen3-TTS code (github.com/QwenLM/Qwen3-TTS) and the
    # transformers 4.57.3 it needs, installed with pip --target into pydeps\ (venv-zluda keeps transformers 5.x);
    # set up as in scripts\qwen_tts.py. The runtime has no Hub download.
    "qwen3-tts-laufzeit": {
        "repo": "QwenLM/Qwen3-TTS", "gated": False, "lizenz": "Apache-2.0",
        "dateien": ["*"],
        "pflicht": ["code/qwen_tts/core/models/modeling_qwen3_tts.py", "pydeps/transformers/__init__.py",
                    "pydeps/huggingface_hub/__init__.py", "pydeps/tokenizers/__init__.py"],
    },
    "qwen3-tts-voicedesign": {
        "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "gated": False, "lizenz": "Apache-2.0",
        "dateien": ["*"],
        "pflicht": ["model.safetensors", "config.json", "vocab.json", "speech_tokenizer/model.safetensors"],
    },
    "qwen3-tts-customvoice": {
        "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "gated": False, "lizenz": "Apache-2.0",
        "dateien": ["*"],
        "pflicht": ["model.safetensors", "config.json", "vocab.json", "speech_tokenizer/model.safetensors"],
    },
    "qwen3-tts-base": {
        "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "gated": False, "lizenz": "Apache-2.0",
        "dateien": ["*"],
        "pflicht": ["model.safetensors", "config.json", "vocab.json", "speech_tokenizer/model.safetensors"],
    },
}

# --- models as the user sees them ---------------------------------------------------------------------------------
MODELLE = {
    "flux2-klein-base-4b": {
        "name": "FLUX.2 klein base 4B", "aufgabe": "image", "quellen": ["flux2-klein-base-4b"],
        "beschreibung": "Image generation and editing with LoRAs and reference images, with CFG.",
        "schritte": 20, "guidance": 5.0, "loras": True, "referenzen": True,
    },
    "flux2-klein-4b": {
        "name": "FLUX.2 klein 4B (distilled)", "aufgabe": "image",
        "quellen": ["flux2-klein-4b", "flux2-klein-base-4b"],
        "beschreibung": "Fast distilled variant: 4-8 steps without CFG. Uses text encoder and VAE of the base model.",
        "schritte": 8, "guidance": 1.0, "loras": True, "referenzen": True,
    },
    "flux2-klein-9b": {
        "name": "FLUX.2 klein 9B (distilled)", "aufgabe": "image", "quellen": ["flux2-klein-9b"],
        "beschreibung": "Larger distilled FLUX.2 model, 8 steps without CFG. Non-commercial licence.",
        "schritte": 8, "guidance": 1.0, "loras": False, "referenzen": False,
    },
    "flux3-image-klein": {
        "name": "FLUX 3 Image Klein", "aufgabe": "image", "quellen": ["flux3-image-klein"],
        "beschreibung": "FLUX 3 distilled image model, 16 steps.",
        "schritte": 16, "guidance": 1.0, "loras": False, "referenzen": False,
    },
    "ideogram-4.6-dev": {
        "name": "Ideogram 4.6 dev", "aufgabe": "image", "quellen": ["ideogram-4.6-dev"],
        "beschreibung": "Image editing and text-to-image, 12 steps without CFG, strong at lettering. With reference "
                        "images it edits the first one (output at its size, unchanged pixels kept). Licence: "
                        "non-commercial, commercial use under US$1M annual revenue.",
        "schritte": 12, "guidance": 1.0, "loras": False, "referenzen": True,
    },
    "wan22-ti2v-5b": {
        "name": "Wan 2.2 TI2V 5B", "aufgabe": "video", "quellen": ["wan22-ti2v-5b"],
        "beschreibung": "Text-to-video and image-to-video, 720p at 24 fps. Two cards split CFG (about 2x faster).",
        "schritte": 50, "guidance": 5.0, "loras": False, "referenzen": True,
    },
    "longcat-avatar-1.6": {
        "name": "LongCat-Video-Avatar 1.6", "aufgabe": "avatar", "quellen": ["longcat-avatar-1.6", "longcat-video-base"],
        "beschreibung": "Talking video from one photo and an audio clip (25 fps, 736x544). Runs in sections of "
                        "about 3.2 s; two cards use context parallelism (about 1.8x faster).",
        "schritte": 8, "guidance": 1.0, "loras": False, "referenzen": True,
    },
    "flung-8b": {
        "name": "FLUNG 8B", "aufgabe": "text", "quellen": ["flung-8b"],
        "beschreibung": "Language flow model by Black Forest Labs: writes 128 tokens at a time by denoising. Chat "
                        "through the OpenAI-compatible endpoint /v1/chat/completions. Non-commercial licence.",
        "schritte": 64, "guidance": 1.0, "loras": False, "referenzen": False, "anbieter": "black-forest-labs",
    },
    "zaya1.5-8b": {
        "name": "ZAYA1.5 8B", "aufgabe": "text", "quellen": ["zaya1.5-8b-diffusion"],
        "beschreibung": "Mixture-of-experts reasoning model by Zyphra (8.8B parameters, 1.3B active per token), "
                        "on our own gfx906 decode path: about 220 tokens/s with int8 weights (speed), 160 in fp16 "
                        "(quality). Optional thinking. Chat through /v1/chat/completions. Apache 2.0.",
        "schritte": 0, "guidance": 1.0, "loras": False, "referenzen": False, "anbieter": "zyphra",
    },
    "grog3d": {
        "name": "Grog3D (photos to 3D)", "aufgabe": "3d", "quellen": ["grog3d"],
        "beschreibung": "Meta Grog3D: 1-16 photos of a room or object become a 3D mesh (GLB), optionally with PBR "
                        "texture. The first job loads the models (about 2 min, they stay loaded); after that about "
                        "1 min without and 2 min with texture for 4 photos. Licence: FAIR Noncommercial Research "
                        "License.",
        "schritte": 1, "guidance": 1.0, "loras": False, "referenzen": True,
    },
    "flito": {
        "name": "FLiTo 1-step (image to 3D, research only)", "aufgabe": "3d", "quellen": ["flito-laufzeit"],
        "beschreibung": "Apple FLiTo: one image of an object becomes a 3D mesh (GLB with vertex colours) and 3D "
                        "Gaussians (PLY) in a few seconds. Best input: the object alone, frontal, on a plain solid "
                        "green (chroma key) background or as PNG with transparency; on white, soft shadows become "
                        "part of the object. LICENCE: Apple Machine Learning Research Model License - research "
                        "purposes only, no commercial use or product development; this also covers what you make "
                        "with it.",
        "schritte": 1, "guidance": 1.0, "loras": False, "referenzen": True,
    },
    "trellis2": {
        "name": "TRELLIS.2 4B (image to 3D)", "aufgabe": "3d", "quellen": ["trellis2-laufzeit"],
        "beschreibung": "Microsoft TRELLIS.2: one image of an object becomes a textured 3D mesh (GLB with PBR texture: "
                        "base colour, metallic, roughness). Real geometry instead of painted detail; about 1.5 to 2.5 "
                        "min at 512, 5 to 20 min at 1024 (finer texture). Best input: the object alone on a plain "
                        "solid green (chroma key) background or as PNG with transparency. MIT licence: the models may "
                        "be used commercially.",
        "schritte": 1, "guidance": 1.0, "loras": False, "referenzen": True,
    },
    "moss-sfx": {
        "name": "MOSS-SoundEffect v2 (text to sound)", "aufgabe": "audio", "quellen": ["moss-sfx-v2"],
        "beschreibung": "Sound effects and ambience from a text prompt (English or Chinese): 48 kHz mono WAV, 0.1 to "
                        "30 s. Wan-style 1.3B diffusion transformer with int8 weights (speed) or fp16 (hd); about "
                        "22 s per clip with 50 steps. Apache 2.0.",
        "schritte": 50, "guidance": 4.0, "loras": False, "referenzen": False,
    },
    "ace-step": {
        "name": "ACE-Step 1.5 XL (text to music)", "aufgabe": "music",
        "quellen": ["ace-step-1.5", "ace-step-1.5-xl-turbo"],
        "beschreibung": "Songs and instrumentals from a description and optional lyrics: 48 kHz stereo WAV, 10 s to "
                        "5 min. A 1.7B planner first writes tempo, key and a detailed arrangement and plans the "
                        "structure (5 codes per second), then the 4B XL-turbo diffusion transformer renders it in 8 "
                        "steps (variant \"turbo\": the 2B model, a few seconds faster, somewhat weaker). About 30-60 s "
                        "per song (mostly the planner). MIT; generated music may be used commercially.",
        "schritte": 8, "guidance": 1.0, "loras": False, "referenzen": False,
    },
    "qwen3-tts": {
        "name": "Qwen3-TTS 1.7B (speech)", "aufgabe": "speech",
        "quellen": ["qwen3-tts-laufzeit", "qwen3-tts-voicedesign", "qwen3-tts-customvoice", "qwen3-tts-base"],
        "beschreibung": "Speech in 10 languages (incl. German and English), 24 kHz mono WAV. Three modes: design a "
                        "voice from a description, 9 preset voices with style instructions, or clone a voice from a "
                        "reference WAV (for a fixed character voice: design once, then clone). Own decode kernels: "
                        "about 3-4x faster than real time. Apache 2.0.",
        "schritte": 1, "guidance": 1.0, "loras": False, "referenzen": False,
    },
}


def lies_config():
    try:
        with open(CONFIG_PFAD, encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _hf_cache(cfg):
    return cfg.get("hf_cache_dir") or None


def _repo_cache_ordner(repo, cache_dir):
    from huggingface_hub import constants

    basis = cache_dir or constants.HF_HUB_CACHE
    return os.path.join(basis, "models--" + repo.replace("/", "--"))


def quelle_ordner(qid, cfg=None):
    """Folder that contains the files of a source, or None if it is not (completely) available."""
    cfg = lies_config() if cfg is None else cfg
    q = QUELLEN[qid]
    lokal = (cfg.get("model_paths") or {}).get(qid)
    if lokal:
        return lokal if all(os.path.exists(os.path.join(lokal, p)) for p in q["pflicht"]) else None
    from huggingface_hub import try_to_load_from_cache

    ordner = None
    for p in q["pflicht"]:
        treffer = try_to_load_from_cache(q["repo"], p, cache_dir=_hf_cache(cfg))
        if not isinstance(treffer, str):
            return None
        ordner = treffer[: -len(p)].rstrip("\\/")
    return ordner


def quelle_status(qid, cfg=None):
    cfg = lies_config() if cfg is None else cfg
    ordner = quelle_ordner(qid, cfg)
    lokal = (cfg.get("model_paths") or {}).get(qid)
    return {"id": qid, "repo": QUELLEN[qid]["repo"], "ready": ordner is not None, "folder": ordner,
            "local_override": lokal, "gated": QUELLEN[qid]["gated"], "license": QUELLEN[qid]["lizenz"],
            "url": f"https://huggingface.co/{QUELLEN[qid]['repo']}"}


def katalog(cfg=None):
    """All models with state; used by the server (/api/models) and the GUI."""
    cfg = lies_config() if cfg is None else cfg
    aus = []
    for mid, m in MODELLE.items():
        qs = [quelle_status(q, cfg) for q in m["quellen"]]
        aus.append({"id": mid, "name": m["name"], "task": m["aufgabe"], "description": m["beschreibung"],
                    "default_steps": m["schritte"], "default_guidance": m["guidance"], "loras": m["loras"],
                    "references": m["referenzen"], "ready": bereit(mid, cfg), "sources": qs,
                    "download_gb": GROESSEN_GB.get(mid)})
    return aus


# approximate download sizes (GB) for the GUI before any network request; exact sizes come from the Hub
GROESSEN_GB = {"flux2-klein-base-4b": 16.0, "flux2-klein-4b": 7.8, "flux2-klein-9b": 34.6, "flux3-image-klein": 20.3, "ideogram-4.6-dev": 35.1,
               "wan22-ti2v-5b": 34.2, "longcat-avatar-1.6": 63.2, "flung-8b": 18.1, "zaya1.5-8b": 17.7,
               "grog3d": 24.8, "flito": 7.2, "trellis2": 16.2, "moss-sfx": 11.2, "ace-step": 30.0,
               "qwen3-tts": 13.6}


def pfade(mid, cfg=None):
    """Folder per source of a model; raises ModellFehlt if something is missing."""
    cfg = lies_config() if cfg is None else cfg
    aus = {}
    for q in MODELLE[mid]["quellen"]:
        o = quelle_ordner(q, cfg)
        if o is None:
            raise ModellFehlt(mid, q)
        aus[q] = o
    return aus


FLUX2_FAMILIE = {"flux2-klein-base-4b": "klein-base-4b", "flux2-klein-4b": "klein-4b"}  # catalogue id -> DiT version


def flux2_pfade(cfg=None, konvertieren=True):
    """Files for the resident FLUX.2 klein 4B path of the worker: {model_version, dit, vae, text_encoder,
    alternativen}. An existing config "model" block with existing files wins (installations before the catalogue);
    otherwise the catalogue sources. konvertieren=False: do not convert the VAE (server, no torch)."""
    cfg = lies_config() if cfg is None else cfg
    alt = cfg.get("model") or {}
    if all(alt.get(k) and os.path.exists(alt[k]) for k in ("dit", "vae", "text_encoder")):
        alternativen = {v: p for v, p in (alt.get("alternativen") or {}).items() if os.path.exists(p)}
        o4 = quelle_ordner("flux2-klein-4b", cfg)
        if o4 and "klein-4b" not in alternativen:
            alternativen["klein-4b"] = os.path.join(o4, "flux-2-klein-4b.safetensors")
        return {"model_version": alt.get("model_version", "klein-base-4b"), "dit": alt["dit"], "vae": alt["vae"],
                "text_encoder": alt["text_encoder"], "alternativen": alternativen}
    basis = quelle_ordner("flux2-klein-base-4b", cfg)
    if basis is None:
        raise ModellFehlt("flux2-klein-base-4b", "flux2-klein-base-4b")
    vae = os.path.join(basis, "vae", "diffusion_pytorch_model.safetensors")
    aus = {"model_version": "klein-base-4b", "dit": os.path.join(basis, "flux-2-klein-base-4b.safetensors"),
           "vae": flux2_vae_bfl(vae) if konvertieren else vae,
           "text_encoder": os.path.join(basis, "text_encoder", "model-00001-of-00002.safetensors"), "alternativen": {}}
    o4 = quelle_ordner("flux2-klein-4b", cfg)
    if o4:
        aus["alternativen"]["klein-4b"] = os.path.join(o4, "flux-2-klein-4b.safetensors")
    return aus


def bereit(mid, cfg=None):
    """True if the model can run now (for FLUX.2 4B also via the config "model" block)."""
    cfg = lies_config() if cfg is None else cfg
    if mid in FLUX2_FAMILIE:
        try:
            p = flux2_pfade(cfg, konvertieren=False)
        except ModellFehlt:
            return False
        return mid == "flux2-klein-base-4b" or FLUX2_FAMILIE[mid] in p["alternativen"]
    return all(quelle_ordner(q, cfg) for q in MODELLE[mid]["quellen"])


class ModellFehlt(RuntimeError):
    def __init__(self, mid, qid):
        super().__init__(f"Model '{MODELLE[mid]['name']}' is not downloaded yet (missing: {QUELLEN[qid]['repo']}). "
                         f"Open the Models tab and download it, or set model_paths.{qid} in config.json.")
        self.modell, self.quelle = mid, qid


def flux2_vae_bfl(diffusers_vae, ziel_ordner=CACHE_DIR):
    """FLUX.2 VAE in the BFL key format that musubi-tuner expects; converted once from the diffusers file."""
    ziel = os.path.join(ziel_ordner, "flux2-ae-bfl.safetensors")
    if os.path.exists(ziel) and os.path.getmtime(ziel) >= os.path.getmtime(diffusers_vae):
        return ziel
    os.makedirs(ziel_ordner, exist_ok=True)
    sys.path.insert(0, os.path.join(WURZEL, "scripts"))
    import convert_vae_diffusers_to_bfl as conv
    from safetensors.torch import load_file, save_file

    sd = load_file(diffusers_vae)
    save_file({conv.convert_key(k): v for k, v in sd.items()}, ziel + ".tmp")
    os.replace(ziel + ".tmp", ziel)
    return ziel


# --- errors in plain words ----------------------------------------------------------------------------------------
def fehler_text(e, repo):
    """(code, message) for an exception during download or access check."""
    from huggingface_hub import errors

    url = f"https://huggingface.co/{repo}"
    name = type(e).__name__
    if isinstance(e, errors.GatedRepoError):
        return ("license", f"The licence for {repo} has not been accepted for your Hugging Face account. Open {url}, "
                           "log in, accept the licence terms, then start the download again.")
    if isinstance(e, getattr(errors, "LocalTokenNotFoundError", ())) or "401" in str(e)[:200]:
        return ("auth", "No Hugging Face login found. Run 'hf auth login' (or 'huggingface-cli login') once in a "
                        "terminal with the venv-zluda Python and paste an access token, then try again.")
    if isinstance(e, errors.RepositoryNotFoundError):
        return ("not_found", f"Repository {repo} was not found, or your account has no access to it. Check that you "
                             f"are logged in ('hf auth login') and that {url} opens in your browser.")
    if isinstance(e, getattr(errors, "OfflineModeIsEnabled", ())):
        return ("offline", "Downloads are blocked because HF_HUB_OFFLINE=1 is set in this environment.")
    if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
        return ("disk", f"The disk ran full during the download: {e}")
    if "ConnectionError" in name or "Timeout" in name or "connect" in str(e).lower()[:200]:
        return ("network", f"No connection to huggingface.co ({name}). Check the internet connection and try again.")
    return ("error", f"{name}: {e}")


# --- download -----------------------------------------------------------------------------------------------------
def _melde(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def _erwartete_bytes(api, q):
    info = api.model_info(q["repo"], files_metadata=True)
    return sum((s.size or 0) for s in info.siblings
               if any(fnmatch.fnmatch(s.rfilename, p) for p in q["dateien"]))


def _ordner_bytes(ordner):
    n = 0
    for wurzel, _, dateien in os.walk(ordner):
        for d in dateien:
            p = os.path.join(wurzel, d)
            if not os.path.islink(p):
                try:
                    n += os.path.getsize(p)
                except OSError:
                    pass
    return n


def download(mid, cfg=None):
    """Downloads all missing sources of a model; reports progress as JSON lines on stdout."""
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import HfApi, get_token, snapshot_download

    cfg = lies_config() if cfg is None else cfg
    if mid not in MODELLE:
        _melde(event="error", code="unknown", message=f"Unknown model id {mid!r}")
        return 2
    api = HfApi()
    offen = [q for q in MODELLE[mid]["quellen"] if quelle_ordner(q, cfg) is None]
    if not offen:
        _melde(event="done", model=mid, message="Already downloaded.")
        return 0
    cache = _hf_cache(cfg)
    # 1. checks before the first byte: login for gated repos, licence, size and free disk space
    plan = []
    for qid in offen:
        q = QUELLEN[qid]
        try:
            if q["gated"] and not get_token():
                raise errors_local_token()
            if hasattr(api, "auth_check"):
                api.auth_check(q["repo"])
            gesamt = _erwartete_bytes(api, q)
        except Exception as e:  # noqa: BLE001 - every error is shown to the user
            code, text = fehler_text(e, q["repo"])
            _melde(event="error", code=code, message=text, source=qid)
            return 1
        ordner = _repo_cache_ordner(q["repo"], cache)
        vorhanden = _ordner_bytes(ordner) if os.path.isdir(ordner) else 0
        plan.append((qid, q, gesamt, ordner, vorhanden))
    basis = cache or os.path.dirname(plan[0][3])
    os.makedirs(basis, exist_ok=True)
    noetig = sum(max(0, g - v) for _, _, g, _, v in plan)
    frei = shutil.disk_usage(basis).free
    if noetig > frei - 2 * 2**30:
        _melde(event="error", code="disk",
               message=f"Not enough disk space: the download needs {noetig / 1e9:.1f} GB, but only "
                       f"{frei / 1e9:.1f} GB are free on {os.path.splitdrive(os.path.abspath(basis))[0] or basis}. "
                       "Free some space or set hf_cache_dir in config.json to another drive.")
        return 1
    summe = sum(g for _, _, g, _, _ in plan)
    _melde(event="start", model=mid, total=summe, need=noetig, free=frei, folder=basis)
    # 2. download source by source; progress = bytes in the repo's cache folder (incl. .incomplete files)
    fertig_vorher = 0
    for qid, q, gesamt, ordner, vorhanden in plan:
        stop = threading.Event()

        def beobachte(ordner=ordner, start=fertig_vorher, qid=qid):
            while not stop.wait(1.0):
                jetzt = _ordner_bytes(ordner) if os.path.isdir(ordner) else 0
                _melde(event="progress", source=qid, done=min(summe, start + jetzt), total=summe)

        t = threading.Thread(target=beobachte, daemon=True)
        t.start()
        try:
            snapshot_download(q["repo"], allow_patterns=q["dateien"], cache_dir=cache)
        except Exception as e:  # noqa: BLE001
            stop.set()
            code, text = fehler_text(e, q["repo"])
            _melde(event="error", code=code, message=text, source=qid)
            return 1
        stop.set()
        fertig_vorher += gesamt
        _melde(event="progress", source=qid, done=fertig_vorher, total=summe)
    if quelle_ordner(MODELLE[mid]["quellen"][0], cfg) is None:
        _melde(event="error", code="incomplete", message="Download finished, but required files are still missing.")
        return 1
    _melde(event="done", model=mid, message="Download complete.")
    return 0


def errors_local_token():
    from huggingface_hub import errors

    cls = getattr(errors, "LocalTokenNotFoundError", None)
    return cls("no token") if cls else RuntimeError("401 no token")


def main(argv):
    if len(argv) >= 2 and argv[1] == "status":
        print(json.dumps(katalog(), ensure_ascii=False))
        return 0
    if len(argv) >= 3 and argv[1] == "download":
        return download(argv[2])
    if len(argv) >= 2 and argv[1] == "flux2":  # files of FLUX.2 klein base 4B for scripts (gen_timed, training)
        try:
            print(json.dumps(flux2_pfade(), ensure_ascii=False))
        except ModellFehlt as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
