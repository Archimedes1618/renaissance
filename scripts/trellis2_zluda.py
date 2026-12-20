r"""TRELLIS.2-4B (Microsoft, image -> textured 3D mesh) on gfx906 under ZLUDA.

Microsoft's code stays unchanged (D:\models\trellis2\code, github.com/microsoft/TRELLIS.2 at 75fbf01); this module only
supplies what it imports and how the networks compute:

* the CUDA stand-ins of the Grog3D port (scripts\grog3d_zluda\shim: flash_attn, flex_gemm, cumesh, nvdiffrast) and a
  stand-in for O-Voxel's CUDA hash map (sorted int64 keys),
* flow transformers with fp16 linears under autocast and an fp32 residual. Against a full fp32 pass: 3e-4 to 1.3e-3,
  the original bf16 is at 8e-3 to 2.5e-2,
* flow models are loaded on demand; at 1024 they leave the card before decoding (otherwise out of memory),
* no RMBG-2.0 background removal (BRIA, non-commercial) and no nvdiffrast (NVIDIA, non-commercial).

Needs trimesh, xatlas, scipy, fast-simplification and cv2: runs with the Python of the Grog3D venv.

LICENCES: TRELLIS.2 code and weights MIT, DINOv3 (image features) Meta's DINOv3 License.
"""
import gc
import importlib.machinery
import io
import json
import os
import sys
import time
import types

WURZEL = os.environ.get("FT_TRELLIS2", r"D:\models\trellis2")
CODE = os.path.join(WURZEL, "code")
GEWICHTE = os.path.join(WURZEL, "weights")
HIER = os.path.dirname(os.path.abspath(__file__))
SHIM = os.path.join(HIER, "grog3d_zluda", "shim")
os.environ.setdefault("FT_SCRIPTS", HIER)
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
for _p in (CODE, SHIM):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import einzig  # noqa: E402  (shim: torch.sort returns wrong indices under ZLUDA for keys of 32 bits or less)

einzig.einbauen()
_unique = torch.Tensor.unique


def _unique_zeilen(self, sorted=True, return_inverse=False, return_counts=False, dim=None):  # noqa: A002
    """unique(dim=0) of (N, 4) voxel coordinates over one int64 key per row (same order as torch on the CPU)."""
    if (dim == 0 and self.is_cuda and self.ndim == 2 and self.shape[1] == 4 and not self.is_floating_point()
            and not (return_inverse or return_counts) and len(self)):
        c = self.long()
        if int(c.min()) < 0 or int(c.max()) >= 65536:
            raise ValueError("voxel coordinates outside 0..65535")
        k = torch.unique((c[:, 0] << 48) | (c[:, 1] << 32) | (c[:, 2] << 16) | c[:, 3])
        return torch.stack([(k >> s) & 65535 for s in (48, 32, 16, 0)], 1).to(self.dtype)
    return _unique(self, sorted, return_inverse, return_counts, dim)


torch.Tensor.unique = _unique_zeilen

# ---------------------------------------------------------------- flash_attn: the call forms TRELLIS.2 uses
import _attn  # noqa: E402
import flash_attn  # noqa: E402


def _dicht(q, k, v, **_):  # [B, L, H, C]
    return _attn.attn(*(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2)


flash_attn.flash_attn_func = _dicht
flash_attn.flash_attn_qkvpacked_func = lambda qkv, **_: _dicht(*qkv.unbind(2))
flash_attn.flash_attn_kvpacked_func = lambda q, kv, **_: _dicht(q, *kv.unbind(2))
flash_attn.flash_attn_varlen_qkvpacked_func = (
    lambda qkv, cu, m, **_: flash_attn.flash_attn_varlen_func(*qkv.unbind(1), cu, cu, m, m))
flash_attn.flash_attn_varlen_kvpacked_func = (
    lambda q, kv, cq, ck, mq, mk, **_: flash_attn.flash_attn_varlen_func(q, *kv.unbind(1), cq, ck, mq, mk))

# ---------------------------------------------------------------- o_voxel without its compiled extension
_KARTEN = {}


def _schluessel(c, w, h, d):
    c = c.long()
    return ((c[:, 0] * w + c[:, 1]) * h + c[:, 2]) * d + c[:, 3]


def _einfuegen(keys, vals, coords, w, h, d):
    _KARTEN.clear()   # one map at a time: O-Voxel builds it, asks once and drops it
    _KARTEN[keys.data_ptr()] = torch.sort(_schluessel(coords, w, h, d))


def _nachschlagen(keys, vals, coords, w, h, d):
    s, folge = _KARTEN.pop(keys.data_ptr())
    grenze = torch.tensor([w, h, d], device=coords.device)
    drin = ((coords[:, 1:] >= 0) & (coords[:, 1:] < grenze)).all(1)
    q = _schluessel(coords, w, h, d)
    pos = torch.searchsorted(s, q).clamp_max(len(s) - 1)
    return torch.where(drin & (s[pos] == q), folge[pos], torch.full_like(q, 0xFFFFFFFF))


_ov = types.ModuleType("o_voxel")   # its __init__ would pull in file formats (plyfile, zstandard) we do not need
_ov.__path__ = [os.path.join(CODE, "o-voxel", "o_voxel")]
_ov.__spec__ = importlib.machinery.ModuleSpec("o_voxel", None, is_package=True)
_c = types.ModuleType("o_voxel._C")
_c.hashmap_insert_3d_idx_as_val_cuda, _c.hashmap_lookup_3d_cuda = _einfuegen, _nachschlagen
sys.modules["o_voxel"], sys.modules["o_voxel._C"] = _ov, _c
_ov._C = _c

import cumesh  # noqa: E402  (shim)
from o_voxel import postprocess  # noqa: E402
from trellis2 import models  # noqa: E402
from trellis2.modules import image_feature_extractor as _ife  # noqa: E402
from trellis2.pipelines import samplers  # noqa: E402
from trellis2.pipelines.samplers import flow_euler  # noqa: E402
from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline  # noqa: E402
from trellis2.representations.mesh import base as _mesh  # noqa: E402

from freisteller import freistellen  # noqa: E402


def _loecher(self, max_hole_perimeter=3e-2):
    m = cumesh.CuMesh()
    m.init(self.vertices, self.faces)
    m.fill_holes(max_hole_perimeter=max_hole_perimeter)
    self.vertices, self.faces = m.read()


_mesh.Mesh.fill_holes = _loecher
cumesh.CuMesh.AGGRESSIV = (4, 5, 6, 7)   # careful simplification first: no spikes at 50,000 faces
flow_euler.tqdm = lambda it, **_: it
if not hasattr(_ife.DINOv3ViTModel, "layer"):   # transformers 5.x keeps the layers one level deeper
    _ife.DINOv3ViTModel.layer = property(lambda self: self.model.layer)

# ---------------------------------------------------------------- models
FLOWS = {512: ("sparse_structure_flow_model", "shape_slat_flow_model_512", "tex_slat_flow_model_512"),
         1024: ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024",
                "tex_slat_flow_model_1024")}
TYP = {512: "512", 1024: "1024_cascade"}
TEXT = {"sparse_structure_flow_model": "Structure", "shape_slat_flow_model_512": "Shape 512",
        "shape_slat_flow_model_1024": "Shape 1024", "tex_slat_flow_model_512": "Texture 512",
        "tex_slat_flow_model_1024": "Texture 1024"}
AUFRUFE = {"sparse_structure_flow_model": 22, "shape_slat_flow_model_512": 21, "shape_slat_flow_model_1024": 21,
           "tex_slat_flow_model_512": 12, "tex_slat_flow_model_1024": 12}   # 12 steps, CFG only in its interval
# share of the whole job up to the end of each stage (chest, measured 19.12.2026)
ANTEIL = {512: {"sparse_structure_flow_model": (.02, .21), "shape_slat_flow_model_512": (.21, .52),
                "tex_slat_flow_model_512": (.52, .70), "decode": (.70, .77), "glb": (.77, 1.)},
          1024: {"sparse_structure_flow_model": (.01, .035), "shape_slat_flow_model_512": (.035, .08),
                 "shape_slat_flow_model_1024": (.08, .56), "tex_slat_flow_model_1024": (.56, .84),
                 "decode": (.84, .90), "glb": (.90, 1.)}}


def _modell(pfad):
    """Model class from its JSON without the (slow, pointless) random initialisation; all weights must be there."""
    from safetensors.torch import load_file
    with open(pfad + ".json", encoding="utf-8") as f:
        c = json.load(f)
    klasse = getattr(models, c["name"])
    alt = [(k, n, getattr(k, n)) for k, n in ((torch.nn.Linear, "reset_parameters"), (klasse, "initialize_weights"))
           if hasattr(k, n)]
    for k, n, _ in alt:
        setattr(k, n, lambda self: None)
    try:
        m = klasse(**c["args"])
    finally:
        for k, n, f in alt:
            setattr(k, n, f)
    r = m.load_state_dict(load_file(pfad + ".safetensors"), strict=False)
    fehlt = [k for k in r.missing_keys if k != "rope_phases"]   # computed, not stored
    if fehlt or r.unexpected_keys:
        raise RuntimeError(f"{os.path.basename(pfad)} does not fit the code: missing {fehlt[:3]}, "
                           f"unexpected {r.unexpected_keys[:3]}")
    return m.eval().requires_grad_(False)


def _fp32(modul):
    orig = modul.forward

    def forward(x):
        with torch.autocast("cuda", enabled=False):
            return orig(x.float())
    modul.forward = forward


class Bild3D:
    """The pipeline with lazily loaded flow models. melden(anteil 0..1, text) reports the progress."""

    def __init__(self, device):
        self.device = torch.device(device)
        with open(os.path.join(GEWICHTE, "pipeline.json"), encoding="utf-8") as f:
            a = self.args = json.load(f)["args"]
        self.modelle = {n: _modell(self._pfad(n)).to(self.device)
                        for n in ("sparse_structure_decoder", "shape_slat_decoder", "tex_slat_decoder")}
        dino = _ife.DinoV3FeatureExtractor(os.path.join(GEWICHTE, a["image_cond_model"]["args"]["model_name"]
                                                        .split("/")[-1]))
        dino.to(self.device)

        def s(n):
            return getattr(samplers, a[n]["name"])(**a[n]["args"])
        self.p = Trellis2ImageTo3DPipeline(
            self.modelle, s("sparse_structure_sampler"), s("shape_slat_sampler"), s("tex_slat_sampler"),
            a["sparse_structure_sampler"]["params"], a["shape_slat_sampler"]["params"],
            a["tex_slat_sampler"]["params"], a["shape_slat_normalization"], a["tex_slat_normalization"], dino, None,
            low_vram=False)
        self.p._device = self.device
        self.p.decode_latent = self._dekodieren
        self._decode = Trellis2ImageTo3DPipeline.decode_latent
        self.melden = None
        self._res, self._n, self._zeiten, self._t = 512, {}, {}, 0.0

    def _pfad(self, name):
        return os.path.join(GEWICHTE, "ckpts", self.args["models"][name].split("/")[-1])

    def _melde(self, stufe, teil, text):
        if self.melden:
            a, e = ANTEIL[self._res][stufe]
            self.melden(a + (e - a) * min(1.0, teil), text)

    def flows_laden(self, res):
        for n in FLOWS[res]:
            if n not in self.modelle:
                if self.melden:
                    self.melden(0.0, f"Loading {TEXT[n]} model")
                self.modelle[n] = self._flow(n)

    def flows_frei(self):
        for n in list(AUFRUFE):
            self.modelle.pop(n, None)
        gc.collect()
        torch.cuda.empty_cache()

    def _flow(self, name):
        """Blocks: fp16 linears under autocast, residual and modulation fp32; input, output, time embedding fp32."""
        m = _modell(self._pfad(name))
        m.convert_to(torch.float16)
        m.to(self.device)
        for t in (m.input_layer, m.out_layer, m.adaLN_modulation):
            _fp32(t)
        zeit_orig, orig = m.t_embedder.forward, m.forward

        def zeit(t):
            with torch.autocast("cuda", enabled=False):
                return zeit_orig(t)

        def forward(*a, **k):
            n = self._n[name] = self._n.get(name, 0) + 1
            if n == 1:
                self._stufe(name)
            with torch.autocast("cuda", dtype=torch.float16):
                r = orig(*a, **k)
            torch.cuda.synchronize()   # progress that matches the card
            self._melde(name, n / AUFRUFE[name], f"{TEXT[name]} {n}/{max(n, AUFRUFE[name])}")
            return r
        m.t_embedder.forward, m.forward = zeit, forward
        return m

    def _stufe(self, name):
        torch.cuda.synchronize()
        jetzt = time.time()
        if self._zeiten:
            letzte = list(self._zeiten)[-1]
            self._zeiten[letzte] = round(jetzt - self._t, 2)
        self._zeiten[name], self._t = 0.0, jetzt

    def _dekodieren(self, shape_slat, tex_slat, res):
        self._stufe("decode")
        self._token = int(shape_slat.feats.shape[0])
        self._melde("decode", 0.0, "Decoding shape and texture")
        if self._res == 1024:
            self.flows_frei()
        return self._decode(self.p, shape_slat, tex_slat, res)

    def eingang(self, bild):
        """Cut out, cropped to the object, on black: what the model sees."""
        rgba = freistellen(bild, schatten=True)
        if (np.asarray(rgba)[..., 3] > 0.8 * 255).sum() < 64:
            raise RuntimeError("No object found in the image: use an object on a plain green background or a PNG with "
                               "transparency.")
        return self.p.preprocess_image(rgba)

    @torch.no_grad()
    def erzeugen(self, eingang, seed=0, res=512, faces=500_000, textur=2048, melden=None):
        """Prepared image (eingang()) -> (GLB bytes, statistics)."""
        self.melden, self._res, self._n, self._zeiten = melden, res, {}, {}
        t0 = time.time()
        self.flows_laden(res)
        laden = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        m = self.p.run(eingang, seed=int(seed) % 2**63, preprocess_image=False, pipeline_type=TYP[res])[0]
        self._stufe("glb")
        roh = len(m.faces)
        if not roh:
            raise RuntimeError("The model produced no surface for this image; try another seed or image.")
        self._melde("glb", 0.0, "Mesh clean-up, UV map and texture")
        g = postprocess.to_glb(
            vertices=m.vertices, faces=m.faces, attr_volume=m.attrs, coords=m.coords, attr_layout=m.layout,
            voxel_size=m.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=int(faces),
            texture_size=int(textur), remesh=True, remesh_band=1, remesh_project=0)
        puffer = io.BytesIO()
        g.export(file_obj=puffer, file_type="glb")
        self._stufe("ende")
        z = {k: v for k, v in self._zeiten.items() if k != "ende"}
        if laden > 0.5:
            z["load"] = round(laden, 2)
        stats = {"num_faces": len(g.faces), "num_vertices": len(g.vertices), "raw_faces": roh, "tokens": self._token,
                 "timings": z, "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return puffer.getvalue(), stats


def rocblas_ohne_atomics():
    """As api\\worker.rocblas_ohne_atomics: with atomics the same seed gave another mesh (2.49 against 2.61 million
    vertices); without them two runs are bit-identical."""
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
