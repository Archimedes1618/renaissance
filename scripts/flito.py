r"""FLiTo (Apple, image -> 3D) on gfx906 under ZLUDA - research port.

FLiTo ("fast one-step image-to-3D", Apple 2026) generates LiTo shape tokens from one image in a single mean-flow
step; LiTo's decoders turn them into 3D Gaussians and (SDF + FlexiCubes) a mesh. The Apple code stays unchanged
(D:\models\flito\code, github.com/apple-aiml-research/ml-flito); this module only supplies what it imports:

* placeholders for training-only packages (Lightning, LPIPS, pytorch3d, open3d, clean-fid, kaolin, gsplat) and a
  small timm stand-in (Mlp, DropPath),
* the CUDA stand-ins of the Grog3D port (scripts\grog3d_zluda\shim: xformers, flash_attn, flex_gemm),
* DINOv2 from a local copy of facebookresearch/dinov2 with locally stored weights (no torch.hub download),
* TRELLIS (microsoft/TRELLIS at the commit FLiTo pins) and FlexiCubes for the mesh decoder.

All checkpoints are loaded with weights_only=True (they hold only tensors and plain dicts).

LICENCE: the FLiTo weights are under the Apple Machine Learning Research Model License: research purposes only
(non-commercial scientific research). Outputs made with them are for research, not for products. The Apple code is
under Apple's sample-code licence; DINOv2 Apache-2.0; TRELLIS MIT; FlexiCubes Apache-2.0.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import math
import os
import sys
import time
import types

WURZEL = os.environ.get("FT_FLITO", r"D:\models\flito")
CODE = os.path.join(WURZEL, "code")
HIER = os.path.dirname(os.path.abspath(__file__))
SHIM = os.path.join(HIER, "grog3d_zluda", "shim")
GEWICHTE = {
    "generator": os.path.join(WURZEL, "weights", "flito_1step.ckpt"),
    "voxel": os.path.join(WURZEL, "weights", "lito_new_ft_voxel.ckpt"),
    "ovoxel": os.path.join(WURZEL, "weights", "lito_ovoxel_head.ckpt"),
    "dinov2": os.path.join(WURZEL, "dinov2_weights", "dinov2_vitl14_reg4_pretrain.pth"),
}
for p in (os.path.join(WURZEL, "dinov2"), os.path.join(WURZEL, "trellis"),
          os.path.join(CODE, "libraries", "plibs", "src"), os.path.join(CODE, "src"), SHIM):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # torch.compile needs Triton, which gfx906/Windows lacks
import torch  # noqa: E402
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

# ---------------------------------------------------------------- placeholders for training-only packages
class _FehltMeta(type):
    def __getattr__(cls, name):  # o3d.geometry.TriangleMesh in annotations
        if name.startswith("__"):
            raise AttributeError(name)
        return _FehltMeta(name, (cls,), {"_name": f"{cls._name}.{name}"})


class _Fehlt(metaclass=_FehltMeta):
    """Stands for anything of a package FLiTo only needs for training or viewing: importable, subclassable,
    and raises when actually used."""
    _name = "?"

    def __init__(self, *a, **k):
        raise RuntimeError(f"{self._name} is not available in the FLiTo port (training/viewer only)")

    def __class_getitem__(cls, item):
        return cls


class _PlatzhalterModul(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (_Fehlt,), {"_name": f"{self.__name__}.{name}"})


class _PlatzhalterFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    PAKETE = ("pytorch3d", "open3d", "lpips", "cleanfid", "kaolin", "gsplat", "fused_ssim", "torchsparse", "spconv",
              "wandb", "webdataset", "pymatting", "rembg", "onnxruntime", "matplotlib", "mpl_toolkits", "imageio",
              "Imath", "OpenEXR", "blender_rendering", "qoi", "skimage", "spz", "pygltflib", "fcntl", "resource",
              "lightning",  # lightning: submodules not set up below
              "plyfile", "utils3d", "igraph", "ipywidgets", "pandas", "pymeshfix", "pyvista", "torch_scatter",
              "diff_gaussian_rasterization", "diffoctreerast", "vox2seq", "xatlas", "trimesh", "fast_simplification")

    # FLiTo has pure-PyTorch fallbacks for xformers (the Grog3D stand-in in the shim folder lacks SwiGLU)
    GESPERRT = ("xformers",)

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.GESPERRT:
            raise ModuleNotFoundError(f"No module named {name!r} (blocked in the FLiTo port)", name=name)
        if name.split(".")[0] in self.PAKETE:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _PlatzhalterModul(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


# scipy: venv-zluda has none. FLiTo's plibs import scipy.stats.qmc at module level (Sobol sampling, not used on the
# voxel-decoder path); sdf_mesh's KD-tree for the vertex colours is replaced below (_bake_vertex_rgb).
# only packages that are really missing become placeholders (the Grog3D venv has trimesh, fast-simplification, ...)
_PlatzhalterFinder.PAKETE = tuple(p for p in _PlatzhalterFinder.PAKETE
                                  if p == "lightning" or importlib.util.find_spec(p) is None)
SCIPY = importlib.util.find_spec("scipy") is not None
if not SCIPY:
    _PlatzhalterFinder.PAKETE = _PlatzhalterFinder.PAKETE + ("scipy",)


class _CooMatrix:
    """What lito.models.ovoxel_mesh.boundary_loops builds: an undirected graph from (data, (rows, cols))."""

    def __init__(self, arg, shape):
        _, (self.row, self.col) = arg
        self.shape = shape


def _connected_components(graph, directed=False):
    """scipy.sparse.csgraph.connected_components for an undirected graph: labels numbered by each component's
    smallest node (as scipy numbers them), via union-find with path halving in numpy (pointer jumping)."""
    import numpy as np
    n = graph.shape[0]
    a = np.asarray(graph.row, dtype=np.int64)
    b = np.asarray(graph.col, dtype=np.int64)
    eltern = np.arange(n, dtype=np.int64)
    while True:
        ra, rb = eltern[a], eltern[b]
        lo, hi = np.minimum(ra, rb), np.maximum(ra, rb)
        neu = eltern.copy()
        np.minimum.at(neu, hi, lo)
        neu = neu[neu]
        while True:  # flatten
            nn = neu[neu]
            if np.array_equal(nn, neu):
                break
            neu = nn
        if np.array_equal(neu, eltern):
            break
        eltern = neu
    _, labels = np.unique(eltern, return_inverse=True)  # roots are each component's smallest node -> ordered
    return int(labels.max()) + 1 if n else 0, labels.astype(np.int32)
sys.meta_path.insert(0, _PlatzhalterFinder())



def _modul(name, **attrs):
    m = _PlatzhalterModul(name)  # everything not given here is a placeholder
    m.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
    m.__path__ = []
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class LightningModule(nn.Module):
    """The part of lightning.LightningModule FLiTo's trainers use at inference."""

    def __init__(self, *a, **k):
        super().__init__()
        self.hparams = {}

    def save_hyperparameters(self, *a, **k):
        pass

    def log(self, *a, **k):
        pass

    def log_dict(self, *a, **k):
        pass

    @property
    def device(self):
        for p in self.parameters():
            return p.device
        for b in self.buffers():
            return b.device
        return torch.device("cpu")

    @property
    def dtype(self):
        for p in self.parameters():
            return p.dtype
        return torch.float32

    @property
    def global_rank(self):
        return 0

    @property
    def local_rank(self):
        return 0

    @property
    def trainer(self):
        raise RuntimeError("not attached to a Trainer")  # what Lightning raises; plibs checks for it

    @property
    def global_step(self):
        return 0

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
        self.eval()


if "lightning" not in sys.modules:
    _L = _modul("lightning", LightningModule=LightningModule, Trainer=type("Trainer", (_Fehlt,), {}),
                Callback=type("Callback", (), {}), LightningDataModule=type("LightningDataModule", (), {}))
    _modul("lightning.pytorch", LightningModule=LightningModule, Callback=_L.Callback,
           LightningDataModule=_L.LightningDataModule, Trainer=_L.Trainer)
    _modul("lightning.pytorch.loggers", TensorBoardLogger=type("TensorBoardLogger", (_Fehlt,), {}),
           WandbLogger=type("WandbLogger", (_Fehlt,), {}))
    _modul("lightning.pytorch.utilities")
    _modul("lightning.pytorch.utilities.rank_zero", rank_zero_only=lambda f: f)
    _modul("lightning.pytorch.callbacks")


# timm: only Mlp and DropPath (same parameter names as timm, so the checkpoints load)
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, norm_layer=None,
                 bias=True, drop=0.0, use_conv=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = bias if isinstance(bias, (tuple, list)) else (bias, bias)
        drop = drop if isinstance(drop, (tuple, list)) else (drop, drop)
        lin = nn.Conv2d if use_conv else nn.Linear
        kw = {"kernel_size": 1} if use_conv else {}
        self.fc1 = lin(in_features, hidden_features, bias=bias[0], **kw)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = lin(hidden_features, out_features, bias=bias[1], **kw)
        self.drop2 = nn.Dropout(drop[1])

    def forward(self, x):
        return self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0, scale_by_keep=True):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return x


if "timm" not in sys.modules:
    _modul("timm")
    _modul("timm.models")
    _modul("timm.models.vision_transformer", Mlp=Mlp, DropPath=DropPath)
    _modul("timm.layers", Mlp=Mlp, DropPath=DropPath)
    _modul("timm.data", resolve_data_config=type("resolve_data_config", (_Fehlt,), {}))


# kaolin: FlexiCubes only uses its argument check
def _check_tensor(tensor, shape=None, dtype=None, device=None, throw=True):
    ok = torch.is_tensor(tensor)
    if ok and shape is not None:
        ok = len(shape) == tensor.ndim and all(s is None or s == t for s, t in zip(shape, tensor.shape))
    if ok and dtype is not None:
        ok = tensor.dtype == dtype
    if ok and device is not None:
        ok = tensor.device == torch.device(device)
    if not ok and throw:
        raise ValueError(f"check_tensor: {getattr(tensor, 'shape', None)} {getattr(tensor, 'dtype', None)} against "
                         f"{shape} {dtype} {device}")
    return ok


if not SCIPY and "scipy.sparse" not in sys.modules:
    _modul("scipy")
    _modul("scipy.sparse", coo_matrix=_CooMatrix)
    _modul("scipy.sparse.csgraph", connected_components=_connected_components)
    sys.modules["scipy"].sparse = sys.modules["scipy.sparse"]
    sys.modules["scipy.sparse"].csgraph = sys.modules["scipy.sparse.csgraph"]


if "kaolin" not in sys.modules:
    _modul("kaolin")
    _modul("kaolin.utils")
    _modul("kaolin.utils.testing", check_tensor=_check_tensor)


# TRELLIS: FLiTo uses its models, modules and representations; trellis/__init__.py also imports the text/image-to-3D
# pipelines (CLIP via transformers) and the renderers, which are not needed here
for _n in ("trellis.pipelines", "trellis.renderers"):
    if _n not in sys.modules:
        _modul(_n)


# omegaconf: the stored configs are already resolved plain dicts (no ${...}); instantiate_from_config only copies them
class _OmegaConf:
    @staticmethod
    def create(c):
        return c

    @staticmethod
    def to_container(c, resolve=True):
        import copy
        return copy.deepcopy(c)


if "omegaconf" not in sys.modules:
    _modul("omegaconf", OmegaConf=_OmegaConf, DictConfig=dict, ListConfig=list)


# ---------------------------------------------------------------- only weights, never code from checkpoints
_torch_load = torch.load


def _sicher_laden(f, *a, **k):
    k["weights_only"] = True
    return _torch_load(f, *a, **k)


torch.load = _sicher_laden


# ---------------------------------------------------------------- DINOv2 from the local copy
def _dinov2_lokal(repo, model, *a, pretrained=True, **k):
    import hubconf  # D:\models\flito\dinov2\hubconf.py (facebookresearch/dinov2)
    m = getattr(hubconf, model)(pretrained=False)
    if pretrained:
        name = {"dinov2_vitl14_reg": "dinov2"}.get(model)
        assert name, f"only dinov2_vitl14_reg is stored locally, not {model}"
        sd = _torch_load(GEWICHTE["dinov2"], map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=True)
    return m


torch.hub.load = _dinov2_lokal


# ---------------------------------------------------------------- TRELLIS sparse-structure decoder, local, without encoder
SS_DECODER = os.path.join(WURZEL, "trellis_ss", "ss_dec_conv3d_16l8_fp16")  # .json + .safetensors (HF TRELLIS-image-large)


def _ss_pipeline(checkpoint_dir=None):
    """LiTo's voxel path decodes its 16^3 sparse-structure latent with TRELLIS's SS decoder; the encoder is only used
    in training, so only the decoder is loaded (from a local copy, never downloaded)."""
    from lito.integrations.trellis.trellis_sparse_structure import TrellisSparseStructurePipeline
    import trellis.models
    if not os.path.exists(SS_DECODER + ".safetensors"):
        raise FileNotFoundError(f"TRELLIS SS decoder missing: {SS_DECODER}.safetensors")
    p = TrellisSparseStructurePipeline({"sparse_structure_decoder": trellis.models.from_pretrained(SS_DECODER)})
    p.sparse_structure_info = {"res_io": 64, "res_latent": 16, "dim_latent": 8}
    return p


import lito.integrations.trellis.trellis_sparse_structure as _tss  # noqa: E402

_tss.get_trellis_sparse_structure_pipeline = _ss_pipeline


# ---------------------------------------------------------------- tokenizer without TRELLIS's spconv mesh decoder
import lito.trainers.lito_trainer as _lt  # noqa: E402


def _tokenizer_ohne_mesh():
    """As lito_trainer.build_tokenizer_from_bundled_config, but without the tokenizer's own mesh decoder (TRELLIS's
    spconv sparse head). The mesh is decoded as on a Mac: lito.models.sdf_mesh builds lito.models.sparse_mesh_head
    from the checkpoint's pretrained_tokenizer.mesh_decoder.* weights, with flex_gemm (scripts\\grog3d_zluda\\shim)."""
    import yaml
    with open(_lt.BUNDLED_TOKENIZER_CONFIG, "r") as f:
        params = yaml.safe_load(f)
    mesh_config = params.get("mesh_decoder_config")
    params["mesh_decoder_config"] = None
    t = _lt.LightTokenizationTrainer(**params)
    t.mesh_decoder_config_ft = mesh_config  # for mesh_laden
    return t


_lt.build_tokenizer_from_bundled_config = _tokenizer_ohne_mesh


def _ohne_lpips(self):
    """LPIPS (with VGG16) is the tokenizer's training loss only: not built, nothing downloaded."""
    self.lpips_model = None


_lt.LightTokenizationTrainer.get_lpips_models = _ohne_lpips


# ---------------------------------------------------------------- gfx906 has no bf16: bf16 autocast runs as fp16
_autocast = torch.autocast
AUTOCAST_DTYPE = {"fp16": torch.float16, "fp32": None}[os.environ.get("FT_FLITO_AUTOCAST", "fp16")]


class _Autocast(_autocast):
    def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        if device_type == "cuda" and (dtype is None or dtype == torch.bfloat16):
            if AUTOCAST_DTYPE is None:
                enabled, dtype = False, None
            else:
                dtype = AUTOCAST_DTYPE
        super().__init__(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)


torch.autocast = _Autocast


# ---------------------------------------------------------------- input image
def freistellen(bild, schwelle=24):
    """RGBA from an image: its own alpha if it has some; else the background is the colour of the image border,
    flood-filled from the edges. On a coloured (chroma-key) background, e.g. plain green, every border-connected pixel
    of that hue counts as background, shadows included, and the colour spill on the edges is removed. On white or
    grey only near-background pixels are removed (soft shadows stay). No neural background removal (BRIA RMBG is
    non-commercial)."""
    import cv2
    import numpy as np
    from PIL import Image
    if bild.mode == "RGBA" and np.asarray(bild)[..., 3].min() < 255:
        return bild
    rgb = np.asarray(bild.convert("RGB")).astype(np.float32)
    rand = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    hg = np.median(rand, axis=0)
    grau = rgb.mean(-1, keepdims=True)
    chroma = rgb - grau
    hg_chroma = hg - hg.mean()
    staerke = float(np.linalg.norm(hg_chroma))
    if staerke > 40:  # coloured background: by hue (shadows keep it), not by brightness
        richtung = hg_chroma / staerke
        anteil = (chroma @ richtung) / staerke  # 1: as coloured as the background, 0: neutral
        quer = np.linalg.norm(chroma - (chroma @ richtung)[..., None] * richtung, axis=-1)
        nah = (anteil > 0.6) & (quer < 0.35 * staerke)
        innen = (anteil > 0.85) & (quer < 0.25 * staerke)  # enclosed background (helmet visor): nearly pure key colour
    else:
        innen = None
        nah = np.abs(rgb - hg).max(-1) <= schwelle
    _, lab = cv2.connectedComponents(nah.astype(np.uint8), connectivity=4)
    randlab = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    hintergrund = np.isin(lab, randlab[randlab > 0]).astype(np.uint8)
    kreuz = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    hintergrund = cv2.morphologyEx(hintergrund, cv2.MORPH_OPEN, kreuz).astype(bool)
    if innen is not None:
        hintergrund |= cv2.morphologyEx(innen.astype(np.uint8), cv2.MORPH_OPEN, kreuz).astype(bool)
    alpha = cv2.GaussianBlur((~hintergrund).astype(np.float32), (0, 0), 0.7)
    if staerke > 40:  # spill: pull the key hue out of the object (reflections on shiny or white surfaces, edges)
        richtung = hg_chroma / staerke
        an = np.clip(chroma @ richtung, 0, None)[..., None]
        rgb = rgb - an * richtung
    rgb = np.clip(rgb, 0, 255)
    return Image.fromarray(np.concatenate([rgb.round().astype(np.uint8),
                                           (alpha[..., None] * 255).round().astype(np.uint8)], -1), "RGBA")


def vorbereiten(bild, groesse=518, fill_ratio=0.8):
    """As the demo's preprocess_image (crop to the object, pad, square, alpha-weighted INTER_AREA resize):
    returns (groesse, groesse, 4) float32 in [0, 1], rgb straight."""
    import cv2
    import numpy as np
    from lito.eval_scripts import st_paper_utils
    rgba = np.asarray(freistellen(bild)).copy()
    alpha = rgba[..., 3]
    c = st_paper_utils.determine_crop_and_pad(alpha=torch.from_numpy(alpha).float() / 255.0, keep_optical_axis=True,
                                              fill_ratio=fill_ratio, th_alpha=0.8, pad_x_ratio=0.5, pad_y_ratio=0.5)
    rgba = rgba[c["crop_y1"]:c["crop_y2"], c["crop_x1"]:c["crop_x2"]]
    rgba = np.pad(rgba, ((c["pad_top"], c["pad_bottom"]), (c["pad_left"], c["pad_right"]), (0, 0)))
    h, w = rgba.shape[:2]
    if h != w:
        s = max(h, w)
        t, l = (s - h) // 2, (s - w) // 2
        rgba = np.pad(rgba, ((t, s - h - t), (l, s - w - l), (0, 0)))
    a = rgba[..., 3] / 255.0
    pm = rgba[..., :3] / 255.0 * a[..., None]
    pm = cv2.resize(pm, (groesse, groesse), interpolation=cv2.INTER_AREA)
    a = np.clip(cv2.resize(a, (groesse, groesse), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    rgb = np.clip(np.divide(pm, a[..., None], out=np.zeros_like(pm), where=a[..., None] >= 1.0 / 255.0), 0.0, 1.0)
    return torch.from_numpy(np.concatenate([rgb, a[..., None]], -1).astype(np.float32))


# ---------------------------------------------------------------- model
def laden(device, dtype=torch.float32):
    """FLiTo 1-step (EMA velocity estimator) with its LiTo tokenizer, without the training-only parts."""
    import inspect
    from lito.eval_scripts import st_model_utils
    from lito.script_utils import config_utils
    ck = torch.load(GEWICHTE["generator"], map_location="cpu", mmap=True)
    cfg = ck["config"]["plm_config"]
    cls = config_utils.get_obj_from_str(cfg["target"])
    p = st_model_utils.null_sub_checkpoint_args(dict(cfg["params"]), cls)
    if "build_fd_losses" in inspect.signature(cls.__init__).parameters:
        p["build_fd_losses"] = False
    m = cls(**p)
    r = m.load_state_dict(ck["state_dict"], strict=False)
    fehlt = [k for k in r.missing_keys if not k.startswith("patch_encoder.dinov2_model.")]
    assert not fehlt, f"weights missing: {fehlt[:5]}"
    # the released checkpoint samples with the EMA copy (release.slim: velocity_estimator -> velocity_estimator_ema)
    m.velocity_estimator = m.velocity_estimator_ema.module
    m.sampler = dict(ck["exported_from"]["valid_samplers"]["q"])
    m.mesh_state = {k[len("pretrained_tokenizer.mesh_decoder."):]: v for k, v in ck["state_dict"].items()
                    if k.startswith("pretrained_tokenizer.mesh_decoder.")}
    del ck
    m.to(device=device, dtype=dtype)
    m.freeze()
    if W16:
        halbieren(m.velocity_estimator)
    return m


W16 = os.environ.get("FT_FLITO_W16", "1") == "1"


def halbieren(modul):
    """Linear weights in fp16: everything runs under fp16 autocast, which otherwise casts the fp32 weights again in every
    call (frozen weights are not in autocast's cache). The Linear layers get a forward that casts their input."""
    n = 0
    for sub in modul.modules():
        if type(sub) is nn.Linear:
            sub.weight.data = sub.weight.data.half()
            if sub.bias is not None:
                sub.bias.data = sub.bias.data.half()
            sub.forward = (lambda x, _l=sub: F.linear(x.to(torch.float16), _l.weight, _l.bias))
            n += 1
    return n


def erzeugen(m, cond_rgba, schritte=None):
    """cond_rgba (h, w, 4) [0, 1] -> {"unnormalized_latent": (1, nl, dl), "latent_coord": ...}"""
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        return m.inference_sample_latent_imf(cond_rgba=cond_rgba[None, None], ode_num_steps=schritte or m.sampler["steps"],
                                             use_ema=True)


def gaussians(m, out, attn_backend="pytorch"):
    st = m.pretrained_tokenizer
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=True):
        g = st.inference_estimate_gaussians(fpoint_latent=out["unnormalized_latent"], latent_coord=out.get("latent_coord"),
                                            init_coord_src=m.sampler.get("init_coord_src") or "voxel_decoder",
                                            steps_for_sample_xyz=50, attn_backend=attn_backend)
    return g[0]


# ---------------------------------------------------------------- attention: gfx906 flash kernel instead of the SDPA math path
_sdpa = F.scaled_dot_product_attention
FLASH = os.environ.get("FT_FLITO_FLASH", "1") == "1"


def _sdpa_flash(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    """PyTorch SDPA [B, H, S, D] -> flash_gfx906.sdpa_fa (fp16, D in 64/128/256) when nothing else is asked for."""
    q, k, v = query, key, value
    if (FLASH and q.is_cuda and attn_mask is None and not is_causal and dropout_p == 0.0 and not kw
            and q.shape[-1] in (64, 128, 256) and q.shape[-1] == v.shape[-1] and q.ndim == 4
            and q.shape[:2] == k.shape[:2] and not torch.is_grad_enabled()):
        fg = _flash_d64()
        o = fg.sdpa_fa(q.half().contiguous(), k.half().contiguous(), v.half().contiguous(), scale)
        return o.to(q.dtype)
    return _sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)


_flash_bereit = False


def _flash_d64():
    """Forward kernel for head_dim 64 (FLiTo's DiT: 24 heads x 64, DINOv2-L: 16 x 64) in the v7 style of
    flash_gfx906 (scripts\\flash_gfx906.py _v7): 512 threads, 128 queries x 128 keys (v7's V load needs
    (BC/2) * (D/2/4) = NT). L 9662, 24 heads: 44 ms against 95 ms of La Ruota's D=64 kernel, same error against fp32
    (4e-5); measured 16.12.2026. Only this process (the FLiTo pipeline) uses it."""
    global _flash_bereit
    import flash_gfx906 as fg
    _fa = fg._fa
    if _flash_bereit:
        return fg
    src = fg._v7(_fa.SORGENTE_AVANTI_256.replace("#define BR 64", "#define BR 128").replace("#define BC 32",
                                                                                            "#define BC 128"))
    basis = _fa.kernel

    def kernel(nome, head_dim):
        if nome == "fa_avanti" and head_dim == 64:
            return ("#define NT 512\n" + src, 512, 128)
        return basis(nome, head_dim)

    with _fa._lock:
        _fa.kernel = kernel
        _fa._funzioni.pop(("fa_avanti", 64), None)
    _flash_bereit = True
    return fg


F.scaled_dot_product_attention = _sdpa_flash
torch.nn.functional.scaled_dot_product_attention = _sdpa_flash


def mesh_laden(m, conv_backend="auto"):
    """The SDF mesh decoder as on a Mac (lito.models.sdf_mesh): LiTo's sparse mesh head from the generator checkpoint's
    pretrained_tokenizer.mesh_decoder.* weights ("lito" implementation: no spconv; 3x3x3 convs via flex_gemm from the
    Grog3D shim or PyTorch), and the voxel decoder fine-tuned on mesh occupancy (lito_new_ft_voxel.ckpt) for the cells."""
    from lito.models import sdf_mesh
    st = m.pretrained_tokenizer
    dev = next(st.parameters()).device
    kopf = sdf_mesh.load_mesh_decoder(checkpoint_filename=GEWICHTE["generator"], mesh_decoder_config=st.mesh_decoder_config_ft,
                                      device=dev, sparse_impl="lito", conv_backend=conv_backend)["module"]
    vox = sdf_mesh.load_voxel_decoder(checkpoint_url=GEWICHTE["voxel"], template=st.voxel_decoder)["module"]
    # FlexiCubes on the CPU by default: on CUDA its float atomics move the vertices by ~1e-7 from run to run (Apple's
    # note in sdf_mesh.extract_mesh); the CPU repeats bit for bit. FT_FLITO_FLEXICUBES=cuda: on the card.
    m.mesh = sdf_mesh.SdfMeshDecoder(mesh_decoders={"lito": kopf}, finetuned_voxel_decoder=vox, attn_backend="pytorch",
                                     autocast_dtype=torch.bfloat16,
                                     flexicubes_device=os.environ.get("FT_FLITO_FLEXICUBES", "cpu"))
    return m.mesh


def mesh(m, out, g=None, farbe=True, zellen="finetuned", fortschritt=None):
    """GLB bytes of the tokens' mesh (FlexiCubes on the SDF, vertex colours baked from the Gaussians)."""
    dec = getattr(m, "mesh", None) or mesh_laden(m)
    if farbe and g is None:
        g = gaussians(m, out)
    with torch.no_grad():
        r = dec.decode(st_model=m.pretrained_tokenizer, fpoint_latent=out["unnormalized_latent"], decoder_id="lito",
                       cells=zellen, colour="gaussians" if farbe else "none", gaussians_fn=(lambda: g) if farbe else None,
                       progress=fortschritt)
    return r


# ---------------------------------------------------------------- vertex colours without scipy
RASTER = 128
JE_VOXEL = 128     # Gaussians kept per voxel (the most opaque); against cKDTree: 0.03 % of vertices off by >0.05


def _bake_vertex_rgb(vertex_xyz_w, gaussians, num_neighbors=None):
    """As lito.models.sdf_mesh.bake_vertex_rgb (the opacity / (distance + 1e-3) weighted mean of the k nearest
    Gaussians' colours), without scipy's cKDTree (not in venv-zluda): on the GPU over a voxel grid. Each Gaussian goes
    to its voxel (at most JE_VOXEL per voxel, the most opaque; grouping by sorting on the CPU, as GPU sorts of this
    size are wrong under ZLUDA); each vertex searches the 27 voxels around it (27 * JE_VOXEL candidates, topk below
    the size where ZLUDA's sort breaks). Vertices with fewer than k candidates try a 4x and a 16x coarser grid, the
    rest an exact search on the CPU. Deterministic."""
    import numpy as np
    from lito.models import sdf_mesh
    k = min(int(num_neighbors or sdf_mesh.NUM_COLOUR_NEIGHBOURS), len(gaussians["xyz_w"]))
    V = np.asarray(vertex_xyz_w, dtype=np.float32)
    out = np.empty((len(V), 3), np.float32)
    offen = np.arange(len(V))
    for raster in (RASTER, max(4, RASTER // 4), max(2, RASTER // 16)):
        if len(offen) == 0:
            break
        rgb, ok = _bake_raster(V[offen], gaussians, k, raster)
        out[offen[ok]] = rgb[ok]
        offen = offen[~ok]
    if len(offen):
        out[offen] = _bake_exakt(V[offen], gaussians, k)
    return out


def _bake_raster(V, gaussians, k, raster):
    import numpy as np
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    P = np.asarray(gaussians["xyz_w"], dtype=np.float32)
    O = np.asarray(gaussians["opacity"], dtype=np.float32).reshape(-1)
    C = np.asarray(gaussians["rgb"], dtype=np.float32)
    lo = np.minimum(P.min(0), V.min(0)) - 1e-4
    h = float((np.maximum(P.max(0), V.max(0)) + 1e-4 - lo).max()) / raster
    R = raster + 2  # border of empty voxels: neighbours never leave the grid
    vox = np.clip(((P - lo) / h).astype(np.int64), 0, raster - 1) + 1
    vid = (vox[:, 0] * R + vox[:, 1]) * R + vox[:, 2]
    order = np.lexsort((np.arange(len(O)), -O, vid))  # by voxel, most opaque first, ties by index
    vid_s = vid[order]
    start = np.r_[0, np.flatnonzero(np.diff(vid_s)) + 1]
    rang = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    keep = rang < JE_VOXEL
    besetzt = vid_s[start]
    slot = np.full(R ** 3, len(besetzt), np.int64)  # empty voxel -> last row
    slot[besetzt] = np.arange(len(besetzt))
    tab = np.full((len(besetzt) + 1, JE_VOXEL), len(P), np.int64)  # index len(P): no Gaussian
    tab[slot[vid_s[keep]], rang[keep]] = order[keep]
    slot, tab = torch.from_numpy(slot).to(dev), torch.from_numpy(tab).to(dev)
    Pt = torch.cat([torch.from_numpy(P).to(dev), torch.full((1, 3), 1e6, device=dev)])
    Ot = torch.cat([torch.from_numpy(O).to(dev), torch.zeros(1, device=dev)])
    Ct = torch.cat([torch.from_numpy(C).to(dev), torch.zeros(1, 3, device=dev)])
    d = torch.arange(-1, 2, device=dev)
    nachbar = ((d[:, None, None] * R + d[None, :, None]) * R + d[None, None, :]).reshape(-1)  # (27,)
    lo_t = torch.from_numpy(lo).to(dev)
    out = np.empty((len(V), 3), np.float32)
    ok = np.empty(len(V), bool)
    for a in range(0, len(V), 8192):
        v = torch.from_numpy(V[a:a + 8192]).to(dev)
        vv = torch.clamp(((v - lo_t) / h).long(), 0, raster - 1) + 1
        vi = (vv[:, 0] * R + vv[:, 1]) * R + vv[:, 2]
        kand = tab[slot[vi[:, None] + nachbar[None]]].reshape(len(v), -1)  # (n, 27 * JE_VOXEL)
        dist = (Pt[kand] - v[:, None]).norm(dim=-1)
        dk, ik = torch.topk(dist, k, dim=1, largest=False)
        idx = torch.gather(kand, 1, ik)
        w = Ot[idx] / (dk + 1e-3)
        rgb = (w[..., None] * Ct[idx]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-8)
        out[a:a + len(v)] = rgb.cpu().numpy()
        ok[a:a + len(v)] = (idx < len(P)).all(1).cpu().numpy()
    return out, ok


def _bake_exakt(V, gaussians, k):
    """The vertices without candidates in their 27 voxels (few): exact k nearest on the CPU (deterministic)."""
    import numpy as np
    P = torch.from_numpy(np.asarray(gaussians["xyz_w"], dtype=np.float32))
    O = np.asarray(gaussians["opacity"], dtype=np.float32).reshape(-1)
    C = np.asarray(gaussians["rgb"], dtype=np.float32)
    aus = np.empty((len(V), 3), np.float32)
    for a in range(0, len(V), 32):
        d = torch.cdist(torch.from_numpy(np.asarray(V[a:a + 32], dtype=np.float32)), P)
        dk, ik = torch.topk(d, k, dim=1, largest=False)
        dk, ik = dk.numpy().astype(np.float64), ik.numpy()
        w = O[ik] / (dk + 1e-3)
        aus[a:a + 32] = ((w[..., None] * C[ik]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-8))
    return aus


if not SCIPY:
    from lito.models import sdf_mesh as _sdf_mesh
    _sdf_mesh.bake_vertex_rgb = _bake_vertex_rgb


def ply_schreiben(pfad, g):
    """The Gaussians as a 3DGS .ply (layout of the original 3D Gaussian Splatting code, as plibs.gs_utils.save_ply:
    x y z, nx ny nz, f_dc_0..2, f_rest_0..44 channel-major, opacity as logit, scale_0..2 as log, rot_0..3)."""
    import numpy as np
    xyz = g["xyz_w"].reshape(-1, 3).float().cpu()
    n = xyz.shape[0]
    sh = g["rgb_sh"].reshape(n, -1, 3).float().cpu()  # (n, 16, 3)
    op = g["opacity"].reshape(n, 1).float().cpu().clamp(1e-6, 1 - 1e-6)
    spalten = [xyz, torch.zeros(n, 3), sh[:, 0], sh[:, 1:].permute(0, 2, 1).reshape(n, -1), torch.log(op / (1 - op)),
               g["scaling"].reshape(n, 3).float().cpu().clamp_min(1e-12).log(), g["quaternion"].reshape(n, 4).float().cpu()]
    werte = torch.cat(spalten, 1).numpy().astype(np.float32)
    namen = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] +
             [f"f_rest_{i}" for i in range(sh.shape[1] * 3 - 3)] + ["opacity", "scale_0", "scale_1", "scale_2",
                                                                    "rot_0", "rot_1", "rot_2", "rot_3"])
    assert werte.shape[1] == len(namen)
    kopf = ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" +
            "".join(f"property float {k}\n" for k in namen) + "end_header\n")
    with open(pfad, "wb") as f:
        f.write(kopf.encode("ascii"))
        f.write(np.ascontiguousarray(werte).tobytes())
    return n


def rocblas_ohne_atomics():
    """As api\\worker.rocblas_ohne_atomics: rocBLAS may otherwise pick GEMM kernels whose atomic partial-sum
    additions run in a different order on each run (same seed, different result). For PyTorch's rocBLAS handle of the
    current device."""
    import ctypes
    hip = os.environ.get("HIP_PATH") or os.path.join(os.path.dirname(HIER), "hip57", "Program Files 64", "AMD", "ROCm",
                                                     "5.7")
    rb = ctypes.CDLL(os.path.join(hip, "bin", "rocblas.dll"))
    h = ctypes.c_void_p(torch.cuda.current_blas_handle())
    modus = ctypes.c_int(-1)
    st = rb.rocblas_set_atomics_mode(h, ctypes.c_int(0))  # 0 = rocblas_atomics_not_allowed
    rb.rocblas_get_atomics_mode(h, ctypes.byref(modus))
    if st != 0 or modus.value != 0:
        raise RuntimeError(f"rocBLAS atomics cannot be switched off (status {st}, mode {modus.value})")


# ---------------------------------------------------------------- PBR mesh (O-Voxel head + TRELLIS.2 decoders)
# TRELLIS.2-4B's shape and material decoders: the Grog3D folder holds exactly the files FLiTo pins (same SHA-256 as
# lito.models.ovoxel_mesh.TRELLIS2_SHA256, MIT). FT_FLITO_TRELLIS2 overrides the folder.
TRELLIS2 = os.environ.get("FT_FLITO_TRELLIS2", r"D:\models\grog3d\weights")


def pbr_laden(m):
    """Apple's PBR mesh ("work in progress", triangle soups at complex geometry): O-Voxel head -> TRELLIS.2 latents ->
    TRELLIS.2's decoders (torch backend, fp32, FlexGEMM stand-in from the Grog3D shim) -> dual-grid mesh -> hole
    filling -> per-vertex PBR GLB. Uses the fine-tuned voxel decoder of mesh_laden."""
    from lito.models import ovoxel_mesh
    if getattr(m, "mesh", None) is None:
        mesh_laden(m)
    dev = next(m.pretrained_tokenizer.parameters()).device
    kopf = ovoxel_mesh.load_ovoxel_head(GEWICHTE["ovoxel"]).to(dev)
    dec = ovoxel_mesh.Trellis2Decoders(ckpt_dir=TRELLIS2, device=dev, backend="torch", dtype="float32")
    m.pbr = ovoxel_mesh.OVoxelMeshDecoder(head=kopf, decoders=dec, finetuned_voxel_decoder=m.mesh.finetuned_voxel_decoder,
                                          attn_backend="pytorch", autocast_dtype=torch.bfloat16)
    return m.pbr


# quadric decimation needs fast-simplification (Grog3D venv; the worker starts FLiTo there), else the full mesh
VEREINFACHEN = "quadric" if importlib.util.find_spec("fast_simplification") else "none"


def pbr(m, out, flaechen=1_000_000, loecher=True, fortschritt=None):
    """GLB bytes of the tokens' PBR mesh (base colour, metallic, roughness per vertex)."""
    dec = getattr(m, "pbr", None) or pbr_laden(m)
    with torch.no_grad():
        return dec.decode(st_model=m.pretrained_tokenizer, fpoint_latent=out["unnormalized_latent"],
                          latent_coord=out.get("latent_coord"), cells="finetuned", num_faces=flaechen,
                          with_material=True, fill_holes=loecher, simplify=VEREINFACHEN, progress=fortschritt)


# ---------------------------------------------------------------- SDF mesh + PBR values (metallic, roughness)
def _glb_lesen(glb):
    """Attributes and indices of a one-primitive GLB (as lito's sdf_mesh writes it) as numpy arrays."""
    import json
    import struct
    import numpy as np
    n = struct.unpack("<I", glb[12:16])[0]
    j = json.loads(glb[20:20 + n])
    binstart = 20 + n + 8
    typ = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}
    breite = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        off = binstart + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        k = breite[a["type"]]
        return np.frombuffer(glb, typ[a["componentType"]], a["count"] * k, off).reshape(a["count"], k).copy()

    prim = j["meshes"][0]["primitives"][0]
    attr = {name: acc(i) for name, i in prim["attributes"].items()}
    return attr, acc(prim["indices"]).reshape(-1, 3), j.get("materials", [{}])[0]


def _glb_schreiben(attr, faces, material):
    """One-primitive GLB from float32 attributes (POSITION, NORMAL, COLOR_0, custom _NAMES) and uint32 faces."""
    import json
    import struct
    import numpy as np
    puffer, views, accs = bytearray(), [], []
    art = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}

    def anhaengen(arr, ziel=None, ct=5126, minmax=False):
        arr = np.ascontiguousarray(arr)
        while len(puffer) % 4:
            puffer.append(0)
        views.append({"buffer": 0, "byteOffset": len(puffer), "byteLength": arr.nbytes, **({"target": ziel} if ziel else {})})
        puffer.extend(arr.tobytes())
        a = {"bufferView": len(views) - 1, "componentType": ct, "count": int(arr.shape[0]),
             "type": art[1 if arr.ndim == 1 else arr.shape[1]]}
        if minmax:
            a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    attribute = {}
    for name, werte in attr.items():
        w = np.asarray(werte, np.float32)
        attribute[name] = anhaengen(w[:, 0] if w.ndim == 2 and w.shape[1] == 1 else w, 34962, minmax=name == "POSITION")
    idx = anhaengen(np.asarray(faces, np.uint32).reshape(-1), 34963, ct=5125)
    j = {"asset": {"version": "2.0", "generator": "renaissance flito.py (FLiTo/LiTo SDF mesh + PBR material)"},
         "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
         "meshes": [{"name": "sdf_mesh_pbr", "primitives": [{"attributes": attribute, "indices": idx, "material": 0,
                                                             "mode": 4}]}],
         "materials": [material], "buffers": [{"byteLength": len(puffer)}], "bufferViews": views, "accessors": accs}
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(puffer) % 4:
        puffer.append(0)
    laenge = 12 + 8 + len(js) + 8 + len(puffer)
    return (struct.pack("<III", 0x46546C67, 2, laenge) + struct.pack("<II", len(js), 0x4E4F534A) + js +
            struct.pack("<II", len(puffer), 0x004E4942) + bytes(puffer))


def pbr_werte(m, out, punkte_lito):
    """Metallic and roughness (and the decoder's base colour) at arbitrary LiTo-frame points: the O-Voxel head and
    TRELLIS.2's shape + material decoders as in the PBR mesh, then their trilinear attribute lookup at the points
    (nearest decoded voxel where none of the 8 neighbours is decoded). Returns (n, 6) in [0, 1]: base colour (linear),
    metallic, roughness, alpha."""
    from lito.models import ovoxel_mesh, sdf_mesh
    dec = getattr(m, "pbr", None) or pbr_laden(m)
    st = m.pretrained_tokenizer
    lat_tok = out["unnormalized_latent"]
    with torch.no_grad():
        ijk = sdf_mesh.estimate_cells(st_model=st, fpoint_latent=lat_tok, voxel_decoder=dec._voxel_decoder_on(lat_tok.device),
                                      threshold=dec.occ_threshold, autocast_dtype=dec.autocast_dtype)
        lat = dec.head.estimate(fpoint_latent=lat_tok.to(dec.device), ovoxel_ijk=ijk.to(dec.device),
                                latent_coord=None if out.get("latent_coord") is None else out["latent_coord"].to(dec.device),
                                with_material=True, attn_backend=dec.attn_backend, autocast_dtype=dec.autocast_dtype)
        try:
            decoded = dec.decoders.decode(ovoxel_ijk=ijk.cpu(), shape_latent=lat["shape"], material_latent=lat["material"],
                                          run=lambda schritt, fn, device=None: fn())
            werte = dec.decoders.sample_attrs(decoded=decoded,
                                              vertices_grid=ovoxel_mesh.lito_to_grid(punkte_lito,
                                                                                     ovoxel_mesh.INFERENCE_NORMALIZATION),
                                              nearest_fallback=True)
        finally:
            dec.decoders.release_memory()
    return werte


def _nearest_kdtree(self, xyz_voxel, max_radius=None):
    """lito.models.ovoxel_mesh.VoxelIndex.nearest with scipy's KD-tree on the voxel centres (when scipy is there):
    the truly nearest voxel instead of the nearest in the first non-empty Chebyshev shell, and seconds instead of a
    minute for the SDF mesh's vertices (half of them lie off the PBR decode's voxels: 239,000 for the chest took 50 s).
    Same limit: -1 beyond max_radius voxels (Chebyshev)."""
    import numpy as np
    from lito.models import ovoxel_mesh
    from scipy.spatial import cKDTree
    max_radius = ovoxel_mesh.NEAREST_VOXEL_RADIUS if max_radius is None else max_radius
    q = np.asarray(xyz_voxel, dtype=np.float64)
    if len(q) == 0 or len(self.sorted_keys) == 0:
        return np.full(len(q), -1, dtype=np.int64)
    if getattr(self, "_baum", None) is None:
        r = self.resolution
        keys = self.sorted_keys.astype(np.int64)
        ijk = np.stack([keys // (r * r), (keys // r) % r, keys % r], 1)  # voxel_keys: i r^2 + j r + k
        assert np.array_equal(ovoxel_mesh.voxel_keys(ijk, r), keys), "voxel_keys layout changed"
        self._baum, self._ijk = cKDTree(ijk + 0.5), ijk
    _, pos = self._baum.query(q, k=1, workers=-1)
    weit = np.abs(self._ijk[pos] - np.floor(q).astype(np.int64)).max(1) > max_radius
    return np.where(weit, -1, self.order[pos]).astype(np.int64)


if SCIPY:
    from lito.models import ovoxel_mesh as _ovm
    _ovm.VoxelIndex.nearest = _nearest_kdtree


def mesh_mit_pbr(m, out, g=None, fortschritt=None):
    """The SDF mesh with its own vertex colours from the Gaussians, plus metallic and roughness per vertex from the PBR
    material decoder (custom attributes _METALLIC / _ROUGHNESS, as Apple's PBR GLB). Returns (glb bytes, stats)."""
    import numpy as np
    r = mesh(m, out, g, farbe=True, fortschritt=fortschritt)
    attr, faces, material = _glb_lesen(r["glb"])
    if fortschritt:
        fortschritt("material", 0)
    t0 = time.time()
    werte = pbr_werte(m, out, attr["POSITION"])
    attr["_METALLIC"] = werte[:, 3:4]
    attr["_ROUGHNESS"] = werte[:, 4:5]
    material = dict(material, name="vertex_colour_pbr")
    glb = _glb_schreiben(attr, faces, material)
    stats = dict(r["stats"], material_s=round(time.time() - t0, 2),
                 metallic_mean=round(float(werte[:, 3].mean()), 3), roughness_mean=round(float(werte[:, 4].mean()), 3))
    return glb, stats, r["timings"]
