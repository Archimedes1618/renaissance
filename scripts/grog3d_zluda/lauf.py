r"""Grog3D (Meta, facebook/grog3d) auf gfx906 unter ZLUDA: Geometrie-Lauf ohne Textur und ohne Mesh-Reparatur.

Der Meta-Code bleibt unveraendert (D:\models\grog3d\code). Dieses Skript schiebt Ersatzmodule fuer die CUDA-Teile
vor (scripts\grog3d_zluda\shim: flash_attn, xformers, flex_gemm, FPS), stellt bf16-Autocast auf fp16 um (gfx906 hat
kein bf16) und misst die Stufen.

Start (Umgebung wie scripts\auf_karte.ps1, aber mit dem Grog3D-venv):
    scripts\grog3d_zluda\lauf.ps1 -Karte 0 [-Bilder "D:\...\a.jpg","..."] [-Aus D:\models\grog3d\aus\room]
"""
import argparse
import gc
import glob
import json
import os
import sys
import time

HIER = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("FT_GROG_CODE", r"D:\models\grog3d\code")
os.environ.setdefault("GROG3D_WEIGHTS", r"D:\models\grog3d\weights")
os.environ.setdefault("FT_SCRIPTS", os.path.dirname(HIER))
for p in (os.path.join(CODE, "third_party", "vggt-omega"), os.path.join(CODE, "third_party", "trellis2"), CODE,
          os.path.join(HIER, "shim")):
    sys.path.insert(0, p)

import torch  # noqa: E402

import _fps_C  # noqa: E402  (Ersatz)
import _grid_crossings_C  # noqa: E402  (Platzhalter)

sys.modules["grog3d.utils._fps_C"] = _fps_C
sys.modules["grog3d.utils._grid_crossings_C"] = _grid_crossings_C

ZEITEN = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# Fortschritt fuer den API-Server (FT_GROG_FORTSCHRITT=1): Zeilen "@@FORTSCHRITT <0..1> <Text>" auf stdout
# (Texte englisch: die GUI zeigt sie als Phase).
# Abschnitte (Anfang, Ende) als Anteil am ganzen Lauf; mit Textur bzw. nur Geometrie + Reparatur.
FORTSCHRITT = os.environ.get("FT_GROG_FORTSCHRITT") == "1"
ABSCHNITTE = {}
ERWARTETE_AUFRUFE = {"SS-Flow (je Aufruf)": 22, "Geo-Flow (je Aufruf)": 21, "Textur-Flow (je Aufruf)": 18}
TEXTE = {"SS-Flow (je Aufruf)": "Sparse structure (SS flow)", "Geo-Flow (je Aufruf)": "Geometry (geo flow)",
         "Textur-Flow (je Aufruf)": "Texture (flow)"}


def abschnitte_setzen(textur):
    if textur:
        t = {"laden": (0.0, 0.14), "szene": (0.14, 0.16), "SS-Flow (je Aufruf)": (0.16, 0.30),
             "Geo-Flow (je Aufruf)": (0.30, 0.44), "mesh": (0.44, 0.46), "reparatur": (0.46, 0.66),
             "textur_laden": (0.66, 0.72), "Textur-Flow (je Aufruf)": (0.72, 0.82), "backen": (0.82, 0.98)}
    else:
        t = {"laden": (0.0, 0.25), "szene": (0.25, 0.28), "SS-Flow (je Aufruf)": (0.28, 0.50),
             "Geo-Flow (je Aufruf)": (0.50, 0.72), "mesh": (0.72, 0.75), "reparatur": (0.75, 0.98)}
    ABSCHNITTE.clear()
    ABSCHNITTE.update(t)


def fortschritt(abschnitt, text, teil=0.0):
    if not FORTSCHRITT or abschnitt not in ABSCHNITTE:
        return
    a, e = ABSCHNITTE[abschnitt]
    print(f"@@FORTSCHRITT {a + (e - a) * min(1.0, max(0.0, teil)):.3f} {text}", flush=True)


def gemessen(name, fn):
    def f(*a, **k):
        torch.cuda.synchronize()
        t0 = time.time()
        r = fn(*a, **k)
        torch.cuda.synchronize()
        z = ZEITEN.setdefault(name, [0.0, 0])
        z[0] += time.time() - t0
        z[1] += 1
        if name in ERWARTETE_AUFRUFE:
            n = ERWARTETE_AUFRUFE[name]
            fortschritt(name, f"{TEXTE[name]} {min(z[1], n)}/{n}", z[1] / n)
        return r
    return f


def beschleunigen(models):
    """Verlustfreie Aenderungen gegenueber dem Meta-Code (gleiches Ergebnis):
    1. Punkt-Perceiver je Flow nur einmal: encode haengt nur von den Punkten ab (nicht von x oder t), wird aber in
       jedem der ~22 Flow-Aufrufe neu gerechnet (SS: 19,5 s und +9 GB je Aufruf). Zwischenspeicher je Eingabe.
    2. Linear-Gewichte der Flow-DiTs als fp16 statt fp32: unter fp16-Autocast rechnen sie ohnehin in fp16 (Autocast
       castet das Gewicht bei jedem Aufruf); Normen bleiben fp32 (LayerNorm32 erwartet das)."""
    from grog3d.models import point_conditioning as pc

    if os.environ.get("FT_GROG_PERCEIVER_CACHE", "1") == "1" and not getattr(pc.VoxelPointResidual, "_gecacht", False):
        orig = pc.VoxelPointResidual.encode

        def encode(self, features, lengths):
            key = (features.data_ptr(), tuple(features.shape), lengths.data_ptr(), tuple(lengths.shape))
            c = getattr(self, "_cache", None)
            if c is None or c[0] != key:
                self._cache = (key, orig(self, features, lengths), features, lengths)  # Eingaben festhalten
            return self._cache[1]

        pc.VoxelPointResidual.encode = encode
        pc.VoxelPointResidual._gecacht = True
    if os.environ.get("FT_GROG_FLASH_DICHT", "1") == "1":
        # dichte Self-/Cross-Attention (trellis2_lite) ueber unsere Flash-Kernel statt torch-SDPA (unter ZLUDA nur der
        # Math-Weg ohne Flash/MemEff-Backend)
        from trellis2_lite.modules import attention as A

        import _attn

        def sdpa(*a):
            if len(a) == 1:
                q, k, v = a[0].unbind(dim=2)
            elif len(a) == 2:
                q, (k, v) = a[0], a[1].unbind(dim=2)
            else:
                q, k, v = a
            dt = torch.float16 if torch.is_autocast_enabled() else q.dtype
            q, k, v = (x.permute(0, 2, 1, 3).to(dt) for x in (q, k, v))
            return _attn.attn(q, k, v).permute(0, 2, 1, 3)

        A.scaled_dot_product_attention = sdpa
    if os.environ.get("FT_GROG_FP16_LINEAR", "1") == "1":
        for m in (models.ss, models.geo):
            for mod in m.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.half()
        torch.cuda.empty_cache()


def _gb():
    return torch.cuda.max_memory_allocated() / 2**30


@torch.no_grad()
def profil(models, scene, pipeline, config):
    """Je ein Aufruf von SS- und Geo-Flow, aufgeteilt in Punkt-Packen (inkl. FPS), Punkt-Perceiver und DiT-Bloecke,
    jeweils mit Zeit und Speicherspitze."""
    def stufe(name, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        r = fn()
        torch.cuda.synchronize()
        log(f"  {name:<40} {time.time() - t0:8.2f} s   Spitze {_gb():6.2f} GB")
        return r

    shared = {k: v for k, v in pipeline.conditioning(scene).items() if k != "neg_cond"}
    teile = {}

    def haken(modell):
        """Zeit je Teilmodul (synchronisiert): Kinder des Modells, Bloecke zusammengefasst, view_context."""
        def vor(name):
            def f(mod, inp):
                torch.cuda.synchronize()
                mod._t0 = time.time()
            return f

        def nach(name):
            def f(mod, inp, out):
                torch.cuda.synchronize()
                teile[name] = teile.get(name, 0.0) + time.time() - mod._t0
            return f

        for n, m in modell.named_children():
            if n == "blocks":
                for b in m:
                    b.register_forward_pre_hook(vor("blocks (alle)"))
                    b.register_forward_hook(nach("blocks (alle)"))
                    for cn, c in b.named_children():
                        c.register_forward_pre_hook(vor("  block." + cn))
                        c.register_forward_hook(nach("  block." + cn))
            else:
                m.register_forward_pre_hook(vor(n))
                m.register_forward_hook(nach(n))
        orig = modell.view_context

        def vc(*a, **k):
            torch.cuda.synchronize()
            t0 = time.time()
            r = orig(*a, **k)
            torch.cuda.synchronize()
            teile["view_context"] = teile.get("view_context", 0.0) + time.time() - t0
            return r
        modell.view_context = vc

    def teile_ausgeben():
        for k, v in sorted(teile.items(), key=lambda kv: -kv[1]):
            log(f"      {k:<36} {v:8.2f} s")
        teile.clear()

    haken(models.ss)
    haken(models.geo)
    c = shared["cond"]
    log(f"Kontext: cond {tuple(c.shape)} {c.dtype}, view_counts {shared['view_counts'].tolist()}, "
        f"camera_tokens {tuple(shared['camera_tokens'].shape)}")
    for name, modell, res in (("SS", models.ss, config.SS_MODEL["resolution"]),
                              ("Geo", models.geo, config.GEO_MODEL["resolution"])):
        log(f"{name}-Flow, Gitter {res}^3:")
        for m in (models.ss, models.geo):
            m.point_conditioning.__dict__.pop("_cache", None)
        torch.cuda.empty_cache()
        pts = stufe("Punkte packen (inkl. FPS)", lambda: pipeline.point_inputs(scene, scene.cube, res))
        f, l = pts["voxel_point_features"], pts["voxel_point_lengths"]
        log(f"    {l.numel()} Voxel, Punkte je Voxel max {int(l.max())}, Summe {int(l.sum())}, Merkmal {tuple(f.shape)}")
        pc = modell.point_conditioning
        with pipeline.autocast():
            stufe("Punkt-Perceiver (encode)", lambda: pc.encode(f, l))
            stufe("Punkt-Perceiver (2. Aufruf, Zwischenspeicher)", lambda: pc.encode(f, l))
            if name == "SS":
                x = torch.randn(1, modell.latent_channels, res, res, res, device="cuda")
                stufe("ganzer Forward (t=1)", lambda: modell(x, torch.ones(1, device="cuda") * 1000, **shared, **pts))
                stufe("ganzer Forward, 2. Mal", lambda: modell(x, torch.ones(1, device="cuda") * 1000, **shared, **pts))
                teile_ausgeben()
            else:
                occ = torch.zeros(res, res, res, device="cuda")
                occ.view(-1)[torch.randperm(res ** 3, device="cuda")[:4272]] = 1
                coords = torch.argwhere(occ > 0)
                batch = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).int()
                xs = pipeline.SparseTensor(feats=torch.randn(len(coords), modell.latent_channels, device="cuda"),
                                           coords=batch)
                stufe("ganzer Forward (t=1, 4272 Token)",
                      lambda: modell(xs, torch.ones(1, device="cuda") * 1000, **shared, **pts))
                stufe("ganzer Forward, 2. Mal",
                      lambda: modell(xs, torch.ones(1, device="cuda") * 1000, **shared, **pts))
                teile_ausgeben()


def speicher():
    """Belegt, reserviert und Spitze seit dem letzten Aufruf (PyTorch-Zaehler), dazu frei laut Treiber."""
    a, r, sp = (torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30,
                torch.cuda.max_memory_reserved() / 2**30)
    torch.cuda.reset_peak_memory_stats()
    frei = torch.cuda.mem_get_info()[0] / 2**30
    return f"belegt {a:.2f} GB, reserviert {r:.2f} GB, Spitze reserviert {sp:.2f} GB, frei laut Treiber {frei:.2f} GB"


def protokolliert(name, fn):
    """Umhuellt fn: Speicher vor und nach dem Aufruf ins Protokoll."""
    def f(*a, **k):
        torch.cuda.synchronize()
        log(f"  > {name}: {speicher()}")
        r = fn(*a, **k)
        torch.cuda.synchronize()
        log(f"  < {name}: {speicher()}")
        return r
    return f


WAECHTER = {}


def waechter_pruefen(wo):
    """Vergleicht den Wuerfel (origin, side) mit der Kopie direkt nach mesh_to_ovoxel. True = unveraendert."""
    if "soll" not in WAECHTER:
        return True
    torch.cuda.synchronize()
    if "muster" not in WAECHTER:
        WAECHTER["muster"] = torch.arange(1 << 16, dtype=torch.int32, device="cuda") * 7 + 3
    erwartet = torch.arange(1 << 16, dtype=torch.int32) * 7 + 3
    gelesen = WAECHTER["muster"].cpu()
    if not torch.equal(gelesen, erwartet) and not WAECHTER.get("muster_gemeldet"):
        WAECHTER["muster_gemeldet"] = True
        falsch = int((gelesen != erwartet).sum())
        auf_gpu = bool(torch.equal(WAECHTER["muster"], erwartet.cuda()))
        log(f"    !!! Rueckkopie GPU->CPU kaputt {wo}: {falsch} von {1 << 16} Werten falsch; Vergleich auf der GPU: "
            f"{'Muster dort intakt' if auf_gpu else 'Muster auch auf der GPU anders'}")
    lo, side = WAECHTER["origin"].detach().cpu(), WAECHTER["side"].detach().cpu()
    ok = torch.equal(lo, WAECHTER["soll"][0]) and torch.equal(side, WAECHTER["soll"][1])
    if not ok and not WAECHTER.get("gemeldet"):
        WAECHTER["gemeldet"] = True
        log(f"    !!! Wuerfel ueberschrieben {wo}: lo {lo.tolist()} Seite {float(side)} "
            f"(als int32: {lo.view(torch.int32).tolist()} / {side.reshape(1).view(torch.int32).tolist()})")
    return ok


def encoder_profil(encoder):
    """Jedes Blatt-Modul des Shape-Encoders synchron messen (Suche nach dem Kernel ueber 2 s, nach dem Windows die
    Engine zuruecksetzt). Beendet den Lauf nach dem Encoder."""
    import flex_gemm.ops.spconv as SC

    t = {}

    def vor(m, inp):
        torch.cuda.synchronize()
        t[id(m)] = time.time()

    def nach(m, inp, out):
        torch.cuda.synchronize()
        dt = time.time() - t.pop(id(m))
        x = inp[0] if inp else None
        form = tuple(x.feats.shape) if hasattr(x, "feats") else tuple(getattr(x, "shape", ()))
        log(f"    enc {m._name:<40} {dt * 1000:8.1f} ms  Eingang {form}")
        waechter_pruefen(f"in/nach Modul {m._name}")

    for name, m in encoder.named_modules():
        if not list(m.children()):
            m._name = name
            m.register_forward_pre_hook(vor)
            m.register_forward_hook(nach)
    karte = SC.nachbarkarte

    def nachbarkarte(coords, shape, kernel_size, dilation):
        torch.cuda.synchronize()
        t0 = time.time()
        r = karte(coords, shape, kernel_size, dilation)
        torch.cuda.synchronize()
        log(f"    enc Nachbarkarte {coords.shape[0]} Voxel, Form {list(shape)}: {(time.time() - t0) * 1000:.1f} ms")
        waechter_pruefen(f"in/nach Nachbarkarte ({coords.shape[0]} Voxel)")
        return r
    SC.nachbarkarte = nachbarkarte
    fwd = encoder.forward

    def forward(*a, **k):
        waechter_pruefen("vor dem Encoder (encoder_inputs, SparseTensor)")
        r = fwd(*a, **k)
        torch.cuda.synchronize()
        log("    Encoder-Profil fertig, Lauf endet hier")
        raise SystemExit(0)
    encoder.forward = forward


def fps_sicher(P):
    """grog3d.utils.points._fps_candidates mit gleicher Rechnung, aber Stapeln nach Elementzahl statt fester
    Voxelzahl (FPS_VOXELS_PER_BATCH = 4096 Voxel zu je bis 16384 Punkten wollte bei der Textur 19 GB am Stueck;
    unter ZLUDA laesst ein Speicherfehler die Karte bis zum Neustart unbrauchbar). FPS je Voxel ist unabhaengig vom
    Stapel, das Ergebnis also gleich. Protokolliert die Groessen."""
    grenze = int(float(os.environ.get("FT_GROG_FPS_ELEMENTE", "8e6")))

    def _fps_candidates(points, voxel, crowded):
        vmin, vmax = (int(x) for x in voxel[crowded].aminmax())
        if vmin < 0 or vmax >= 2 ** 30:
            vc = voxel.cpu()
            raise RuntimeError(f"FPS: unsinnige Voxel-Ids {vmin}..{vmax} (voxel {voxel.dtype} {tuple(voxel.shape)}, "
                               f"davon ausserhalb 0..2^30: {int(((vc < 0) | (vc >= 2 ** 30)).sum())}); Abbruch "
                               f"vor dem FPS, damit sich die Karte nicht festrechnet")
        shuffle = torch.randperm(crowded.numel(), device=voxel.device)
        members = crowded[shuffle[torch.argsort(voxel[crowded[shuffle]], stable=True)]]
        _, counts = torch.unique_consecutive(voxel[members], return_counts=True)
        starts, lengths = torch.cumsum(counts, 0) - counts, counts.clamp(max=P.FPS_MAX_GROUP)
        log(f"    FPS: {crowded.numel()} Punkte in {counts.numel()} vollen Voxeln, je Voxel max {int(counts.max())} "
            f"(gekappt {int(lengths.max())}), Punktform {tuple(points.shape)}")
        vc = voxel[crowded].cpu()
        vm = voxel[members].cpu()
        u_cpu, c_cpu = torch.unique_consecutive(vm, return_counts=True)
        log(f"    FPS-Pruefung: voxel {voxel.dtype} {tuple(voxel.shape)}, Bereich {int(vc.min())}..{int(vc.max())}, "
            f"verschiedene {torch.unique(vc).numel()}; voxel[members] sortiert {bool((vm[1:] >= vm[:-1]).all())}; "
            f"CPU-Laeufe {u_cpu.numel()} max {int(c_cpu.max())}; GPU-Laeufe {counts.numel()}")
        points = points.float()
        chosen = []
        L = lengths.tolist()
        first = 0
        while first < len(L):
            w, last = 0, first
            while last < len(L) and max(w, L[last]) * (last - first + 1) <= max(grenze, L[first]):
                w = max(w, L[last])
                last += 1
            group_starts, group_lengths = starts[first:last], lengths[first:last]
            width = int(group_lengths.max())
            slot = torch.arange(width, device=points.device)
            valid = slot[None] < group_lengths[:, None]
            index = members[(group_starts[:, None] + slot[None]).clamp(max=members.numel() - 1)]
            g = points[index]
            padded = torch.where(valid[..., None], g, torch.zeros_like(g))
            _, picked = P.sample_farthest_points(padded, lengths=group_lengths, K=min(P.FPS_POINTS, width))
            rows = torch.arange(index.shape[0], device=points.device)[:, None]
            ok = picked >= 0
            chosen.append(index[rows.expand_as(picked)[ok], picked[ok]])
            first = last
        return torch.cat(chosen)

    return _fps_candidates


RESIDENT = {}   # Dienstmodus (--dienst): Modelle bleiben zwischen Auftraegen auf der Karte


def textur_modelle(device):
    """Shape-Encoder und Textur-Flow (Linear-Gewichte fp16 wie bei den Geometrie-Flows)."""
    from grog3d.inference.texture import TextureModels

    tex = TextureModels(device)
    for mod in tex.flow.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.half()
    torch.cuda.empty_cache()
    tex.flow.forward = gemessen("Textur-Flow (je Aufruf)", tex.flow.forward)
    return tex


def dekoder_laden():
    """Shape- und PBR-Dekoder fuers Backen."""
    from grog3d import config
    from grog3d.inference import bake as B

    return B._vae(config.WEIGHTS["shape_decoder"]), B._vae(config.WEIGHTS["pbr_decoder"])


def caches_leeren():
    """Perceiver-Zwischenspeicher aller Modelle leeren (Schluessel = Adresse und Form der Eingabe: ueber Auftraege
    hinweg koennte ein neuer Auftrag dieselbe Adresse bekommen; ausserdem haelt der Cache Grafikspeicher)."""
    from grog3d.models import point_conditioning as pc

    for m in list(RESIDENT.get("module", [])):
        for mod in m.modules():
            if isinstance(mod, pc.VoxelPointResidual) and hasattr(mod, "_cache"):
                del mod._cache


def textur_schritt(models, scene, result, args, pipeline, config):
    """Wie grog3d.inference.run mit --texture (Einzelwuerfel): Reparatur (write), Textur-Flow (texture_single) und
    Backen in diesem Prozess statt im Unterprozess (dort fehlten die Ersatzmodule)."""
    import numpy as np

    import cumesh
    from grog3d.inference import bake as B
    from grog3d.inference.run import write
    from grog3d.inference.texture import TextureModels, texture_single

    zeiten = {}

    def mess(name, fn):
        torch.cuda.synchronize()
        t0 = time.time()
        r = fn()
        torch.cuda.synchronize()
        zeiten[name] = round(time.time() - t0, 2)
        log(f"{name}: {zeiten[name]} s, {speicher()}")
        return r

    if result is None:   # --nur-textur: repariertes Mesh eines frueheren Laufs (Szenenrahmen, ohne Schwerkraft)
        import trimesh

        mesh = trimesh.load(os.path.join(args.aus, "single_repaired.ply"), process=False)
    else:
        fortschritt("reparatur", "Repairing the mesh (CPU)")
        rec, mesh = mess("Reparatur (write)", lambda: write(result, args.aus, "single"))
    log(f"repariert: {len(mesh.faces)} Faces")
    from grog3d.utils import points as P

    if not getattr(P, "_sicher", False):
        P._fps_candidates = fps_sicher(P)
        P._sicher = True
    if not getattr(P, "_ids_geprueft", False):
        orig_ids = P.voxel_ids

        def voxel_ids(points, cube, resolution):
            """GPU-Rechnung gegen CPU pruefen (im Textur-Pfad kamen Ids bis +-9,2e18 an); bei Abweichung CPU nehmen."""
            inside_g, ids_g = orig_ids(points, cube, resolution)
            pc = points.detach().cpu()
            cc = P.Cube(lo=cube.lo.detach().cpu(), side=cube.side.detach().cpu())
            inside_c, ids_c = orig_ids(pc, cc, resolution)
            ig, idg = inside_g.cpu(), ids_g.cpu()
            fi = int((ig != inside_c).sum())
            fd = int(((idg != ids_c) & inside_c).sum())
            log(f"    voxel_ids: {points.shape[0]} Punkte {points.dtype}, Wuerfel lo {cc.lo.tolist()} Seite "
                f"{float(cc.side):.4f} ({cube.lo.dtype}/{cube.side.dtype}), Aufloesung {resolution}; innen CPU "
                f"{int(inside_c.sum())} GPU {int(ig.sum())}; abweichend innen {fi}, Ids {fd}")
            if fi or fd:
                return inside_c.to(points.device), ids_c.to(points.device)
            return inside_g, ids_g
        P.voxel_ids = voxel_ids
        P._ids_geprueft = True
    from grog3d.inference import texture as T
    from grog3d.utils import voxelize as VX

    if not getattr(T, "_protokoll", False):
        _mo = protokolliert("mesh_to_ovoxel", T.mesh_to_ovoxel)

        def _mesh_to_ovoxel(*a, **k):
            ov = _mo(*a, **k)
            WAECHTER["origin"], WAECHTER["side"] = ov.origin, ov.side
            WAECHTER["soll"] = (ov.origin.detach().cpu().clone(), ov.side.detach().cpu().clone())
            log(f"    Wuerfel nach mesh_to_ovoxel: lo {WAECHTER['soll'][0].tolist()} Seite {float(WAECHTER['soll'][1]):.4f}"
                f" ({ov.origin.dtype}), Voxel {ov.coords.shape[0]}")
            return ov
        T.mesh_to_ovoxel = _mesh_to_ovoxel
        _sl = protokolliert("shape_latent (Voxel + Shape-Encoder)", T.shape_latent)

        def _shape_latent_frei(*a, **k):
            r = _sl(*a, **k)
            waechter_pruefen("nach shape_latent")
            torch.cuda.empty_cache()   # der Encoder laesst ~10 GB im Zwischenspeicher zurueck
            log(f"  nach empty_cache: {speicher()}")
            return r
        T.shape_latent = _shape_latent_frei
        T.point_inputs = protokolliert("point_inputs (Punkte packen, FPS)", T.point_inputs)
        T._protokoll = True
    del VX
    if not RESIDENT:
        models.ss = models.geo = None   # die Geometrie-DiTs werden nicht mehr gebraucht
        models.vggt = None              # VGGT-Omega auch nicht (Szene vorbereitet; die Kachel-Textur braeuchte ihn)
        gc.collect()                    # die gemessen()-Huellen bilden Zyklen: ohne gc bliebe der Speicher belegt
        torch.cuda.empty_cache()
    fortschritt("textur_laden", "Loading texture models")
    if "tex" in RESIDENT:
        tex = RESIDENT["tex"]
        zeiten["Textur-Modelle laden"] = 0.0
    else:
        tex = mess("Textur-Modelle laden", lambda: textur_modelle(models.device))
    if os.environ.get("FT_GROG_ENC_PROFIL") == "1":
        encoder_profil(tex.encoder)
    pieces = mess("Textur-Flow (texture_single)", lambda: texture_single(
        models, tex, scene, np.asarray(mesh.vertices), np.asarray(mesh.faces), args.seed))
    if "tex" not in RESIDENT:
        del tex
    caches_leeren()
    torch.cuda.empty_cache()
    shape_dec, pbr_dec = RESIDENT.get("dekoder") or dekoder_laden()
    glb = os.path.join(args.aus, "single_textured.glb")
    fortschritt("backen", "Baking the texture (UV, raster)")
    szene = mess("Backen (bake_pieces)", lambda: B.bake_pieces(
        shape_dec, pbr_dec, [p.arrays(scene.frame) for p in pieces], "cumesh"))
    mess("GLB schreiben", lambda: szene.export(glb))
    log(f"GLB {glb}")
    return {"zeiten": zeiten, "repariert_faces": int(len(mesh.faces)), "cumesh": dict(cumesh.ZEITEN),
            "stuecke": [p.record for p in pieces]}


def rocblas_ohne_atomics():
    """Wie api\\worker.rocblas_ohne_atomics: Mit Atomics addiert rocBLAS Teilsummen je Lauf in anderer Reihenfolge,
    gleicher Seed liefert dann ein anderes Mesh. FT_GROG_ATOMICS=1 laesst sie an (Vergleiche)."""
    import ctypes

    rb = ctypes.CDLL(os.path.join(os.environ["HIP_PATH"], "bin", "rocblas.dll"))
    h, modus = ctypes.c_void_p(torch.cuda.current_blas_handle()), ctypes.c_int(-1)
    st = rb.rocblas_set_atomics_mode(h, ctypes.c_int(0))   # 0 = rocblas_atomics_not_allowed
    rb.rocblas_get_atomics_mode(h, ctypes.byref(modus))
    if st != 0 or modus.value != 0:
        raise RuntimeError(f"rocBLAS-Atomics lassen sich nicht abschalten (Status {st}, Modus {modus.value})")


def einrichten(dtype):
    """Einmal je Prozess: Speichergrenze, rocBLAS ohne Atomics, Sortier-Reparatur, Perceiver-Block, DINOv3-Alias, Autocast-Typ."""
    # Obergrenze fuer den Grafikspeicher: ohne sie ueberzieht PyTorch unter ZLUDA die Karte ohne Fehlermeldung, und
    # Windows lagert schlagartig in den Hauptspeicher aus (12.12.2026 zweimal, Rechner hing). Wie lauf_kern.py.
    if not getattr(torch.cuda, "_grog_grenze", False):
        grenze = float(os.environ.get("FT_GROG_VRAM_GB", "26"))   # 30 GB liess dem Rest (rocBLAS, ZLUDA, hipRTC) zu wenig
        gesamt = torch.cuda.mem_get_info(0)[1]
        torch.cuda.set_per_process_memory_fraction(min(1.0, grenze * 2 ** 30 / gesamt), 0)
        torch.cuda._grog_grenze = True
        log(f"Grenze fuer reservierten Grafikspeicher: {grenze:.1f} GB von {gesamt / 2 ** 30:.1f} GB")
    if os.environ.get("FT_GROG_ATOMICS", "0") != "1":
        rocblas_ohne_atomics()
        log("rocBLAS-Atomics aus (gleicher Seed, gleiches Mesh)")
    if os.environ.get("FT_GROG_SORT_REPARATUR", "1") == "1":
        import einzig   # torch.sort-Indizes unter ZLUDA fuer Schluessel <= 32 Bit falsch, siehe shim\einzig.py
        einzig.einbauen()
        log("Sortier-Reparatur eingebaut (sort/argsort/unique ueber 64-Bit-Schluessel)")
    if os.environ.get("FT_GROG_PERCEIVER_STUECK", "1") == "1":
        import perceiver_kern   # Norm und k/v-Projektion der Punkte stueckweise (W4A4-Session)

        perceiver_kern.block_einbauen()
    import _attn   # waehlt den Flash-Kernel v7 fuer den ganzen Prozess. Frueher geschah das erst im SS-Flow: VGGT-Omegas
    # Kamera-Kopf (head_dim 128, ueber die SDPA-Umleitung aus sitecustomize) rechnete im ersten Auftrag noch mit der
    # Variante des Servers (v6), danach mit v7, und der erste Auftrag lieferte ein anderes Mesh (19.12.2026).
    _attn._flash()
    torch.cuda.is_bf16_supported = lambda *a, **k: dtype == "bfloat16"   # VGGT-Omega waehlt danach
    # Grog3D ist fuer transformers 4.57 geschrieben (model.layer); in 5.x liegen die Schichten unter model.model.layer
    from transformers.models.dinov3_vit import modeling_dinov3_vit as _dino

    if not hasattr(_dino.DINOv3ViTModel, "layer"):
        _dino.DINOv3ViTModel.layer = property(lambda self: self.model.layer)
    from grog3d import config

    config.AUTOCAST_DTYPE = dtype
    from grog3d.inference import pipeline

    return pipeline, config


def modelle_laden(pipeline):
    """Alle Geometrie-Netze auf die Karte, beschleunigt und mit Zeitmessung."""
    t0 = time.time()
    models = pipeline.Models(torch.device("cuda"))
    log(f"Modelle geladen in {time.time() - t0:.1f} s, belegt {torch.cuda.memory_allocated() / 2**30:.2f} GB")
    beschleunigen(models)
    log(f"nach fp16-Linear: belegt {torch.cuda.memory_allocated() / 2**30:.2f} GB")
    # __call__ wird ueber die Klasse aufgeloest: daher die Klassenmethoden umhuellen
    for cls_obj, name in ((type(models.vggt), "VGGT-Omega"), (type(models.dino), "DINOv3")):
        if not getattr(cls_obj.__call__, "_gemessen", False):
            cls_obj.__call__ = gemessen(name, cls_obj.__call__)
            cls_obj.__call__._gemessen = True
    models.ss.forward = gemessen("SS-Flow (je Aufruf)", models.ss.forward)
    models.geo.forward = gemessen("Geo-Flow (je Aufruf)", models.geo.forward)
    models.ss_decoder.forward = gemessen("SS-Decoder", models.ss_decoder.forward)
    models.shape_decoder.forward = gemessen("Shape-Decoder + Mesh", models.shape_decoder.forward)
    return models


def auftrag(models, pipeline, config, args, bilder):
    """Ein Lauf: Szene, Geometrie, Mesh; mit args.textur Reparatur, Textur und Backen; mit args.glb Reparatur und GLB
    ohne Textur. Schreibt lauf.json in args.aus und gibt dessen Inhalt zurueck."""
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    fortschritt("szene", "Cameras and points (VGGT-Omega)")
    scene = pipeline.prepare_scene(models, bilder, gravity=False)
    t2 = time.time()
    log(f"Szene vorbereitet in {t2 - t1:.1f} s: {scene.num_views} Ansichten, {scene.cube_points.shape[0]} Punkte")
    if args.profil:
        profil(models, scene, pipeline, config)
        return {}
    if args.nur_textur:
        erg = textur_schritt(models, scene, None, args, pipeline, config)
        with open(os.path.join(args.aus, "textur.json"), "w", encoding="utf-8") as f:
            json.dump(erg, f, indent=1)
        log(json.dumps(erg, indent=1))
        return erg
    result = pipeline.reconstruct_single(models, scene, args.seed)
    t3 = time.time()
    mesh = result.mesh()
    os.makedirs(args.aus, exist_ok=True)
    import trimesh

    ziel = os.path.join(args.aus, "single.ply")
    trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(ziel)
    import _attn
    from flex_gemm.ops import spconv

    fortschritt("mesh", "Extracting the mesh")
    caches_leeren()
    if RESIDENT:   # resident models leave little room: hand the geometry phase's cached blocks back before the repair
        gc.collect()
        torch.cuda.empty_cache()
    textur = textur_schritt(models, scene, result, args, pipeline, config) if args.textur else {}
    if args.glb and not args.textur:   # API: repariertes Mesh als GLB ohne Textur
        from grog3d.inference.run import write

        fortschritt("reparatur", "Repairing the mesh (CPU)")
        t4 = time.time()
        _, repariert = write(result, args.aus, "single")
        glb = os.path.join(args.aus, "single.glb")
        trimesh.Trimesh(repariert.vertices, repariert.faces, process=False).export(glb)
        textur = {"zeiten": {"Reparatur (write)": round(time.time() - t4, 2)},
                  "repariert_faces": int(len(repariert.faces))}
        log(f"GLB {glb}")
    erg = {"bilder": len(bilder), "dtype": args.dtype, "vorbereiten_s": round(t2 - t1, 2), "textur": textur,
           "rekonstruktion_s": round(t3 - t2, 2), "gesamt_s": round(t3 - t1, 2),
           "spitze_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), **result.record,
           "vertices": int(len(mesh.vertices)),
           "stufen": {k: {"s": round(v[0], 2), "aufrufe": v[1]} for k, v in ZEITEN.items()},
           "attention": dict(_attn.STATISTIK), "spconv": dict(spconv.STATISTIK),
           "resident": bool(RESIDENT)}
    with open(os.path.join(args.aus, "lauf.json"), "w", encoding="utf-8") as f:
        json.dump(erg, f, indent=1)
    log(f"Mesh {ziel}: {len(mesh.vertices)} Vertices, {len(mesh.faces)} Faces")
    log(json.dumps(erg, indent=1))
    return erg


def dienst(args):
    r"""Dienstmodus fuer den API-Server (api\pipelines.py grog3d): Modelle einmal laden, dann je Zeile auf stdin einen
    Auftrag {"bilder": [...], "aus": ordner, "seed": n, "textur": bool}; Antwort "@@FERTIG <json>" oder
    "@@FEHLER <text>", Fortschritt wie sonst ("@@FORTSCHRITT"). Ende bei leerer Eingabe (stdin geschlossen) oder
    "ende". Mit FT_GROG_TEXTUR_RESIDENT=1 (Standard) bleiben auch Textur-Modelle und Dekoder auf der Karte."""
    import traceback
    from types import SimpleNamespace

    import cumesh

    pipeline, config = einrichten(args.dtype)
    t0 = time.time()
    models = modelle_laden(pipeline)
    RESIDENT["models"] = models
    RESIDENT["module"] = [models.ss, models.geo]
    if os.environ.get("FT_GROG_TEXTUR_RESIDENT", "1") == "1":
        RESIDENT["tex"] = textur_modelle(models.device)
        RESIDENT["module"].append(RESIDENT["tex"].flow)
        RESIDENT["dekoder"] = dekoder_laden()
    torch.cuda.empty_cache()
    log(f"Dienst bereit in {time.time() - t0:.1f} s, belegt {torch.cuda.memory_allocated() / 2**30:.2f} GB")
    print(f"@@BEREIT {json.dumps({'s': round(time.time() - t0, 1), 'vram_gb': round(torch.cuda.memory_reserved() / 2**30, 1)})}",
          flush=True)
    for zeile in sys.stdin:
        zeile = zeile.strip().lstrip("\ufeff")
        if not zeile:
            continue
        if zeile == "ende":
            break
        try:
            j = json.loads(zeile)
            a = SimpleNamespace(aus=j["aus"], seed=int(j.get("seed") or 0), dtype=args.dtype, profil=False,
                                textur=bool(j.get("textur")), glb=not j.get("textur"), nur_textur=False)
            ZEITEN.clear()
            cumesh.ZEITEN.clear()
            abschnitte_setzen(a.textur)
            fortschritt("laden", "Models are loaded")
            erg = None
            try:
                erg = auftrag(models, pipeline, config, a, list(j["bilder"]))
            except torch.cuda.OutOfMemoryError:
                if "tex" not in RESIDENT:
                    raise
            if erg is None:
                # too little room with everything resident: drop the texture models and decoders (they then load per
                # texture job, about 28 s), keep the geometry models, and run the job once more. Outside the except
                # block: inside it the traceback keeps the tensors of the failed run alive, and the second run failed
                # too (19.12.2026, Meta's example room with 1.53 million points).
                log("Speicher knapp: Textur-Modelle und Dekoder verlassen die Karte, Auftrag wird wiederholt")
                RESIDENT.pop("dekoder", None)
                tex = RESIDENT.pop("tex")
                RESIDENT["module"] = [m for m in RESIDENT["module"] if m is not tex.flow]
                del tex
                caches_leeren()
                gc.collect()
                torch.cuda.empty_cache()
                log(f"vor der Wiederholung: {speicher()}")
                ZEITEN.clear()
                cumesh.ZEITEN.clear()
                erg = auftrag(models, pipeline, config, a, list(j["bilder"]))
                erg["textur_resident"] = False
            print(f"@@FERTIG {json.dumps(erg, default=str)}", flush=True)
        except Exception as e:  # noqa: BLE001 - Fehler melden, Dienst bleibt
            traceback.print_exc(file=sys.stdout)
            print(f"@@FEHLER {type(e).__name__}: {str(e)[:500]}", flush=True)
        finally:
            caches_leeren()
            gc.collect()
            torch.cuda.empty_cache()
            log(f"nach dem Auftrag: {speicher()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bilder", nargs="*", default=None)
    ap.add_argument("--aus", default=r"D:\models\grog3d\aus\room")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default=os.environ.get("FT_GROG_DTYPE", "float16"))
    ap.add_argument("--profil", action="store_true", help="nur je ein SS- und Geo-Aufruf mit Zeit- und Speicherprofil")
    ap.add_argument("--textur", action="store_true", help="dazu Reparatur, Textur-Flow und GLB-Backen")
    ap.add_argument("--glb", action="store_true",
                    help="ohne --textur: Mesh reparieren und als single.glb (ohne Textur) schreiben (API-Server)")
    ap.add_argument("--nur-textur", action="store_true",
                    help="Geometrie ueberspringen: Textur auf <aus>\\single_repaired.ply eines frueheren Laufs")
    ap.add_argument("--dienst", action="store_true",
                    help="Dienstmodus: Modelle bleiben geladen, Auftraege als JSON-Zeilen auf stdin (API-Server)")
    args = ap.parse_args()
    if args.dienst:
        return dienst(args)
    pipeline, config = einrichten(args.dtype)
    bilder = args.bilder or sorted(glob.glob(os.path.join(CODE, "assets", "example", "room", "*.jpg")))
    abschnitte_setzen(args.textur)
    fortschritt("laden", "Loading models")
    log(f"Geraet {torch.cuda.get_device_name(0)}, {len(bilder)} Bilder, Autocast {args.dtype}")
    models = modelle_laden(pipeline)
    auftrag(models, pipeline, config, args, bilder)


if __name__ == "__main__":
    main()
