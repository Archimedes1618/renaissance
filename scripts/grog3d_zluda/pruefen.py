r"""Grog3D-Kernel im echten Lauf pruefen (12.12.2026): alter und neuer Weg auf denselben Eingaben, Vergleich auf der
Karte, nur Kennzahlen kommen zurueck. (Grosse Kopien zum Host mitten im Lauf liefern unter ZLUDA kaputte Daten und
machen den Prozess unbrauchbar, wenn der Grafikspeicher fast voll ist - darum kein Abspeichern der Eingaben.)

Teil A, Punkt-Perceiver (SS 16^3 und Geo 32^3, je ein Aufruf des Aggregators mit den echten Punkten):
  - Kernel (shim\perceiver_kern.py) gegen eine fp64-Referenz auf q/k/v des ersten Blocks
  - Zeit und Speicherspitze: Kernel-Weg, dann bisheriger Weg (aufgefuellt), je erster und zweiter Aufruf
  - Ausgabe des Aggregators: Kernel-Weg gegen bisherigen Weg
Teil B, Sparse-Faltung: ganzer Lauf (Perceiver ueber den Kernel), jede Faltung des Shape-Decoders ueber den
  bisherigen Weg und ueber shim\spconv_kern.py (Gruppengroesse FT_GROG_SPCONV_GRUPPE), Vergleich auf der Karte;
  weitergerechnet wird mit dem bisherigen Weg (das Mesh dieses Laufs prueft also nur den Perceiver-Kernel).
Teil A laeuft nur mit FT_PRUEFEN_PERCEIVER=1 (er rechnet den bisherigen Geo-Weg mit seiner 28,8-GB-Spitze mit).
Sicherung: PyTorch darf hoechstens FT_PRUEFEN_VRAM_GB (30) GB Grafikspeicher reservieren, darueber bricht der Lauf
mit einem Speicherfehler ab. Ohne die Grenze ueberzieht der Prozess den Grafikspeicher ohne Fehlermeldung, und
Windows lagert ihn dann auf einen Schlag in den Hauptspeicher aus (die erste Fassung dieses Tests hat so den RAM
gefuellt). Dazu als zweite Sicherung: Abbruch, wenn weniger als 6 GB Hauptspeicher frei sind.

    $env:FT_GROG_SKRIPT="pruefen.py"; scripts\grog3d_zluda\lauf.ps1 -Karte 0 -Aus D:\models\grog3d\aus\kern_pruefung
"""
import ctypes
import glob
import json
import os
import sys
import time

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
import lauf  # noqa: E402  (setzt die Suchpfade, laedt torch)

import torch  # noqa: E402

import flash_attn  # noqa: E402
import perceiver_kern  # noqa: E402
import spconv_kern  # noqa: E402
from flex_gemm.ops import spconv  # noqa: E402

AUS = sys.argv[sys.argv.index("--aus") + 1] if "--aus" in sys.argv else r"D:\models\grog3d\aus\kern_pruefung"
DTYPE = sys.argv[sys.argv.index("--dtype") + 1] if "--dtype" in sys.argv else "float16"
RAM_GRENZE_GB = 6.0


class _Speicher(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                          "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def ram_frei_gb():
    m = _Speicher()
    m.dwLength = ctypes.sizeof(_Speicher)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30


def notbremse(wo):
    frei = ram_frei_gb()
    if frei < RAM_GRENZE_GB:
        lauf.log(f"NOTBREMSE bei {wo}: nur noch {frei:.1f} GB Hauptspeicher frei, belegt auf der Karte "
                 f"{torch.cuda.memory_allocated() / 2 ** 30:.1f} GB, reserviert {torch.cuda.memory_reserved() / 2 ** 30:.1f} GB")
        os._exit(3)
    return frei

faltungen = []
AB = [False]
_conv = spconv.sparse_submanifold_conv3d


def sync():
    torch.cuda.synchronize()
    return time.time()


def rel(a, b):
    """(RMS-Fehler / RMS der Referenz, max. Fehler / max. Betrag)"""
    d = a.float() - b.float()
    return (float(d.pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt().clamp_min(1e-30)),
            float(d.abs().max() / b.float().abs().max().clamp_min(1e-30)))


def conv_ab(feats, coords, shape, weight, bias=None, neighbor_cache=None, dilation=(1, 1, 1)):
    if not AB[0]:
        return _conv(feats, coords, shape, weight, bias, neighbor_cache, dilation)
    merk = spconv.KERN
    spconv.KERN = False
    torch.cuda.reset_peak_memory_stats()
    t0 = sync()
    out, cache = _conv(feats, coords, shape, weight, bias, neighbor_cache, dilation)
    t_alt = sync() - t0
    sp_alt = torch.cuda.max_memory_allocated() / 2 ** 30
    spconv.KERN = merk
    e = {"N": int(feats.shape[0]), "Ci": int(weight.shape[-1]), "Co": int(weight.shape[0]), "dtype": str(feats.dtype),
         "wdtype": str(weight.dtype), "karte_da": neighbor_cache is not None, "alt_s": t_alt, "alt_spitze_gb": sp_alt}
    notbremse(f"Faltung {len(faltungen)} nach dem bisherigen Weg")
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = sync()
        y = spconv_kern.conv(feats, cache, weight, bias)
        e["neu_s"] = sync() - t0
        e["neu_spitze_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        if y is None:
            e["neu_s"] = None
        else:
            e["zu_alt"] = rel(y, out)
            e["endlich"] = bool(torch.isfinite(y).all())
        del y
    except Exception as ex:  # noqa: BLE001
        e["fehler"] = repr(ex)[:300]
    e["ram_frei_gb"] = notbremse(f"Faltung {len(faltungen)} nach dem Kernel")
    e["reserviert_gb"] = torch.cuda.memory_reserved() / 2 ** 30
    torch.cuda.empty_cache()   # nur im Test: zwei Wege je Faltung sollen sich den Zwischenspeicher nicht teilen
    faltungen.append(e)
    return out, cache


spconv.sparse_submanifold_conv3d = conv_ab


def perceiver(models, scene, pipeline, config):
    erg = {}
    merk = flash_attn.flash_attn_varlen_func
    for name, modell, res in (("SS", models.ss, config.SS_MODEL["resolution"]),
                              ("Geo", models.geo, config.GEO_MODEL["resolution"])):
        torch.cuda.empty_cache()
        pts = pipeline.point_inputs(scene, scene.cube, res)
        f, l = pts["voxel_point_features"], pts["voxel_point_lengths"]
        agg = modell.point_conditioning.aggregator
        e = {"voxel": int((l > 0).sum()), "punkte": int(l.sum()), "laenge_max": int(l.max())}
        lauf.log(f"{name}: {e['voxel']} besetzte Voxel, {e['punkte']} Punkte, je Voxel bis {e['laenge_max']}")
        ref_fehler = []

        def mit_referenz(q, k, v, cu_q, cu_k, mq, mk, *a, **kw):
            out = merk(q, k, v, cu_q, cu_k, mq, mk, *a, **kw)
            if not ref_fehler:
                soll = perceiver_kern.referenz(q, k, v, cu_k)
                ref_fehler.append((float((out.double() - soll).abs().max()), float(soll.abs().max()),
                                   bool(torch.isfinite(out).all())))
                del soll
            return out

        def messen(kern):
            flash_attn.KERN = kern
            z = []
            for _ in range(2):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t0 = sync()
                o = agg(f, l)
                z.append((sync() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
            return o, z

        with pipeline.autocast(), torch.no_grad():
            flash_attn.KERN = True
            flash_attn.flash_attn_varlen_func = mit_referenz
            agg(f, l)
            flash_attn.flash_attn_varlen_func = merk
            e["kern_gegen_fp64"] = {"max_fehler": ref_fehler[0][0], "betrag_max": ref_fehler[0][1],
                                    "endlich": ref_fehler[0][2]}
            lauf.log(f"  Kernel gegen fp64-Referenz (1. Block): max. Abweichung {ref_fehler[0][0]:.2e} bei Betrag bis "
                     f"{ref_fehler[0][1]:.2f}, endlich {ref_fehler[0][2]}")
            o_k, z_k = messen(True)
            lauf.log(f"  Kernel-Weg:     1. Aufruf {z_k[0][0]:7.2f} s, 2. Aufruf {z_k[1][0]:7.2f} s, Spitze {z_k[1][1]:.2f} GB")
            o_a, z_a = messen(False)
            lauf.log(f"  bisheriger Weg: 1. Aufruf {z_a[0][0]:7.2f} s, 2. Aufruf {z_a[1][0]:7.2f} s, Spitze {z_a[1][1]:.2f} GB")
            r = rel(o_k, o_a)
            lauf.log(f"  Ausgabe Kernel-Weg gegen bisherigen Weg: RMS {r[0]:.2e}, max {r[1]:.2e} (relativ)")
        e.update(kern_s=[z[0] for z in z_k], kern_spitze_gb=[z[1] for z in z_k], alt_s=[z[0] for z in z_a],
                 alt_spitze_gb=[z[1] for z in z_a], ausgabe_rms=r[0], ausgabe_max=r[1],
                 kern_aufrufe=flash_attn.STATISTIK["kern"])
        erg[name] = e
        del o_k, o_a, pts, f, l
        flash_attn.KERN = True
    torch.cuda.empty_cache()
    return erg


def main():
    torch.cuda.is_bf16_supported = lambda *a, **k: DTYPE == "bfloat16"
    from transformers.models.dinov3_vit import modeling_dinov3_vit as _dino

    if not hasattr(_dino.DINOv3ViTModel, "layer"):
        _dino.DINOv3ViTModel.layer = property(lambda self: self.model.layer)
    from grog3d import config

    config.AUTOCAST_DTYPE = DTYPE
    from grog3d.inference import pipeline

    bilder = sorted(glob.glob(os.path.join(lauf.CODE, "assets", "example", "room", "*.jpg")))
    f, t = torch.cuda.mem_get_info(0)
    lauf.log(f"Geraet {torch.cuda.get_device_name(0)}, frei {f / 2 ** 30:.1f} von {t / 2 ** 30:.1f} GB, {len(bilder)} Bilder")
    if f < 28 * 2 ** 30:
        raise SystemExit("Karte belegt - Abbruch")
    grenze = float(os.environ.get("FT_PRUEFEN_VRAM_GB", "30"))
    torch.cuda.set_per_process_memory_fraction(min(1.0, grenze * 2 ** 30 / t), 0)
    lauf.log(f"Grenze fuer reservierten Grafikspeicher: {grenze:.1f} GB; freier Hauptspeicher {ram_frei_gb():.1f} GB")
    models = pipeline.Models(torch.device("cuda"))
    lauf.beschleunigen(models)
    lauf.log(f"Modelle geladen, belegt {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB")
    scene = pipeline.prepare_scene(models, bilder, gravity=False)
    os.makedirs(AUS, exist_ok=True)
    erg = {"gruppe": spconv_kern.GRUPPE}
    if os.environ.get("FT_PRUEFEN_PERCEIVER") == "1":
        erg["perceiver"] = perceiver(models, scene, pipeline, config)
    with open(os.path.join(AUS, "pruefung.json"), "w", encoding="utf-8") as fh:
        json.dump(erg, fh, indent=1)

    # Teil B: ganzer Lauf, Perceiver ueber den Kernel, Faltungen im Vergleich
    for m in (models.ss, models.geo):
        m.point_conditioning.__dict__.pop("_cache", None)
    flash_attn.KERN = True
    AB[0] = True
    torch.cuda.empty_cache()
    notbremse("Beginn des ganzen Laufs")
    torch.cuda.reset_peak_memory_stats()
    t0 = sync()
    result = pipeline.reconstruct_single(models, scene, 0)
    t1 = sync()
    mesh = result.mesh()
    import trimesh

    ziel = os.path.join(AUS, "single.ply")
    trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(ziel)
    lauf.log(f"Mesh {ziel}: {len(mesh.vertices)} Vertices, {len(mesh.faces)} Faces; Rekonstruktion mit Vergleichsrechnungen "
             f"{t1 - t0:.1f} s, Spitze {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
    erg["faltungen"] = faltungen
    erg["flash_attn"] = dict(flash_attn.STATISTIK)
    with open(os.path.join(AUS, "pruefung.json"), "w", encoding="utf-8") as fh:
        json.dump(erg, fh, indent=1)
    # Zusammenfassung je Form
    gr = {}
    for e in faltungen:
        gr.setdefault((e["N"], e["Ci"], e["Co"]), []).append(e)
    lauf.log(f"Faltungen im Vergleich, Gruppe {spconv_kern.GRUPPE}: {len(faltungen)} Aufrufe")
    lauf.log(f"{'N':>8s} {'Ci':>4s} {'Co':>4s} {'x':>2s} | {'bisher s':>8s} {'Kernel s':>8s} {'Faktor':>6s} | "
             f"{'RMS zu bisher':>13s} {'max':>8s} | {'Spitze alt/neu GB':>17s} {'TF':>5s}")
    s_alt = s_neu = 0.0
    for (N, Ci, Co), g in gr.items():
        if any("fehler" in e or e.get("neu_s") is None for e in g):
            lauf.log(f"{N:8d} {Ci:4d} {Co:4d} {len(g):2d} | nicht ueber den Kernel: {g[0].get('fehler')}")
            s_alt += sum(e["alt_s"] for e in g)
            s_neu += sum(e["alt_s"] for e in g)
            continue
        a_, n_ = sum(e["alt_s"] for e in g), sum(e["neu_s"] for e in g)
        s_alt += a_
        s_neu += n_
        tf = 2.0 * N * 27 * Ci * Co * len(g) / 1e12
        lauf.log(f"{N:8d} {Ci:4d} {Co:4d} {len(g):2d} | {a_:8.3f} {n_:8.3f} {a_ / n_:5.1f}x | "
                 f"{max(e['zu_alt'][0] for e in g):13.1e} {max(e['zu_alt'][1] for e in g):8.1e} | "
                 f"{max(e['alt_spitze_gb'] for e in g):8.1f}/{max(e['neu_spitze_gb'] for e in g):<8.1f} {tf / n_:5.1f}"
                 f"{'' if all(e['endlich'] for e in g) else '  NICHT ENDLICH'}")
    lauf.log(f"Summe Faltung: bisher {s_alt:.2f} s, Kernel {s_neu:.2f} s; freier Hauptspeicher zuletzt "
             f"{ram_frei_gb():.1f} GB, kleinster Wert {min((e['ram_frei_gb'] for e in faltungen), default=0):.1f} GB")
    lauf.log("FERTIG")


if __name__ == "__main__":
    main()
