r"""Grundmessung LoRA-Kosten (05.12.2026, Plan docs\plan_flux2_optimierung.md, Abschnitt 4 Schritt 1).

Je Stufe (hd, speed, superspeed; SmoothQuant aus wie im Server seit e8314b6) und Groesse: ein DiT-Durchlauf
mit und ohne LoRA (v4ext2-Endstand, PEFT Rank 128, 60 Paare), dazu eine Zeitaufteilung je Durchlauf in
Attention / Linear (Basis) / LoRA-Hook / Rest. Stufen werden wie in worker.erzeuge geschaltet (Flash v7,
flash_gfx906.TURBO, w8a8.AKTIV), die LoRA ueber worker.LoraSchalter. Eingaben sind Zufallswerte in den richtigen
Formen (Bild-Token, 512 Text-Token): die Rechenzeit haengt nicht von den Werten ab.

Start (Server aus, Karte frei), Groessen per FT_GROESSEN (Komma-Liste, Standard 1024):
  $env:FT_GROESSEN="1024"; scripts\profil_schritt.ps1 -Karte 0 -Praezision mixed `
      -Skript ..\.claude\worktrees\flux2-optimierung-recherche-c66bf3\api\test_lora_kosten.py
Ergebnis: api\test_output\lora_kosten\ergebnis_<groessen>.jsonl und .txt (in diesem Checkout).
"""
import json
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import torch  # noqa: E402

import worker  # noqa: E402  (setzt sys.path auf musubi und scripts)
import flash_gfx906  # noqa: E402
import w8a8  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

HAUPT_API = r"C:\flux-train\api"  # config.json und state.json liegen nur im Hauptordner (nur gelesen)
AUS = os.path.join(API, "test_output", "lora_kosten")
ENDSTAND = "endst__train_walk3x3dru_v4ext2_deosz_XL64_1024"
STUFEN = ["hd", "speed", "superspeed"]
WDH = {1024: 6, 2048: 3}  # gemessene Durchlaeufe je Fall (ohne Messhaken)
ZEILEN = []


def aus(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    ZEILEN.append(s)


def sync():
    torch.cuda.synchronize()


# ------------------------------------------------------------------ Messhaken
class Uhr:
    aktiv = False
    t = {}
    n = {}

    @classmethod
    def reset(cls):
        cls.t = {"attention": 0.0, "linear": 0.0, "lora": 0.0}
        cls.n = {"attention": 0, "linear": 0, "lora": 0}


Uhr.reset()
_orig_sdpa = torch.nn.functional.scaled_dot_product_attention  # durch sitecustomize schon auf Flash umgebogen


def _sdpa_gemessen(*a, **kw):
    if not Uhr.aktiv:
        return _orig_sdpa(*a, **kw)
    sync()
    t0 = time.perf_counter()
    r = _orig_sdpa(*a, **kw)
    sync()
    Uhr.t["attention"] += time.perf_counter() - t0
    Uhr.n["attention"] += 1
    return r


torch.nn.functional.scaled_dot_product_attention = _sdpa_gemessen


def haken_vor_lora(modell, marken):
    """Vor dem LoraSchalter registrieren: Pre-Hook (Start) und Forward-Hook (Ende der Basis-Rechnung). Forward-Hooks
    laufen in Registrierungsreihenfolge, der LoRA-Hook kommt also danach."""

    def vor(m, inp):
        if Uhr.aktiv:
            sync()
            marken[id(m)] = time.perf_counter()

    def nach(m, inp, out):
        if Uhr.aktiv:
            sync()
            t = time.perf_counter()
            Uhr.t["linear"] += t - marken[id(m)]
            Uhr.n["linear"] += 1
            marken[id(m)] = t

    for m in modell.modules():
        if isinstance(m, torch.nn.Linear):
            m.register_forward_pre_hook(vor)
            m.register_forward_hook(nach)


def haken_nach_lora(modell, marken, schalter):
    namen = {id(m): n for n, m in modell.named_modules() if isinstance(m, torch.nn.Linear)}

    def nach(m, inp, out):
        if Uhr.aktiv and schalter.aktiv.get(namen[id(m)]):
            sync()
            Uhr.t["lora"] += time.perf_counter() - marken[id(m)]
            Uhr.n["lora"] += 1

    for m in modell.modules():
        if isinstance(m, torch.nn.Linear):
            m.register_forward_hook(nach)


# ------------------------------------------------------------------ Eingaben und Stufen
def eingaben(groesse, device):
    g = torch.Generator(device="cpu").manual_seed(0)
    lat = groesse // 16
    x, x_ids = flux2_utils.prc_img(torch.randn(1, 128, lat, lat, generator=g).to(device))
    ctx, ctx_ids = flux2_utils.prc_txt((torch.randn(1, 512, 7680, generator=g) * 0.1).to(device))
    return x, x_ids, ctx, ctx_ids, torch.full((1,), 0.5, device=device)


def durchlauf(modell, e):
    x, x_ids, ctx, ctx_ids, t_vec = e
    with torch.no_grad(), flux2_utils._ft_autocast(x):
        return modell(x=x, x_ids=x_ids, timesteps=t_vec, ctx=ctx, ctx_ids=ctx_ids, guidance=None)


def stufe_setzen(stufe):
    """Wie worker.erzeuge (ohne quality-Umschaltung, SmoothQuant aus)."""
    basis, glatt, _ = worker.turbo_stufe(stufe, 20)
    flash_gfx906.TURBO = basis is True or basis == "voll"
    w8a8.AKTIV = basis in ("w8a8", "voll")
    w8a8.GLATT = False
    flash_gfx906.waehle("v7")
    return basis


def lora_eintrag():
    with open(os.path.join(HAUPT_API, "state.json"), encoding="utf-8") as f:
        aufgaben = json.load(f)["tasks"].values()
    for t in aufgaben:
        for l in t.get("lora_resolved") or []:
            if l["id"] == ENDSTAND and os.path.exists(l["path"]):
                return dict(l, weight=1.0)
    raise SystemExit(f"LoRA {ENDSTAND} nicht gefunden")


def miss(modell, e, schalter, lora, wdh, hook):
    worker.LORA_HOOK = hook
    schalter.setze([lora] if lora else [])
    for _ in range(2):
        y = durchlauf(modell, e)
    sync()
    t0 = time.perf_counter()
    for _ in range(wdh):
        durchlauf(modell, e)
    sync()
    t_frei = (time.perf_counter() - t0) / wdh
    Uhr.reset()
    Uhr.aktiv = True
    sync()
    t0 = time.perf_counter()
    durchlauf(modell, e)
    sync()
    t_inst = time.perf_counter() - t0
    Uhr.aktiv = False
    a, l, lo = Uhr.t["attention"], Uhr.t["linear"], Uhr.t["lora"]
    return {"t_frei": t_frei, "t_inst": t_inst, "attention": a, "linear": l, "lora": lo,
            "rest": max(t_inst - a - l - lo, 0.0), "n_attention": Uhr.n["attention"], "n_linear": Uhr.n["linear"],
            "n_lora": Uhr.n["lora"]}, y.float()


def main():
    groessen = [int(g) for g in os.environ.get("FT_GROESSEN", "1024").split(",") if g.strip()]
    runden = int(os.environ.get("FT_RUNDEN", "2"))
    # FT_HOOKS: LoRA-Hook-Formen (worker.LORA_HOOK), z. B. "alt,neu"; dazu immer ein Fall ohne LoRA
    hooks = [h.strip() for h in os.environ.get("FT_HOOKS", "neu").split(",") if h.strip()]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    bus = flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    with open(os.path.join(HAUPT_API, "config.json"), encoding="utf-8-sig") as f:
        m = json.load(f)["model"]
    info = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
    t0 = time.time()
    modell = flux2_utils.load_flow_model(device, info, m["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    w8a8.einbauen(modell, danach_fp16=True)
    marken = {}
    haken_vor_lora(modell, marken)
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2, m["dit"])
    haken_nach_lora(modell, marken, schalter)
    lora = lora_eintrag()
    if "merge" in [h.strip() for h in os.environ.get("FT_HOOKS", "neu").split(",")]:
        # Pruefung: mergen und zuruecksetzen muss bitgleich zum Ladezustand sein (fp16-Gewicht und int8-Satz)
        proben = ["double_blocks.0.img_attn.qkv", "single_blocks.0.linear1", "single_blocks.19.linear2"]
        vorher = {n: (schalter.module[n].weight.detach().clone(), schalter.module[n]._w8.clone(),
                      schalter.module[n]._sw.clone()) for n in proben}
        worker.LORA_HOOK = "merge"
        t0 = time.time()
        schalter.setze([lora])
        t_merge = time.time() - t0
        anders = {n: not torch.equal(schalter.module[n].weight, vorher[n][0]) for n in proben}
        t0 = time.time()
        worker.LORA_HOOK = "neu"
        schalter.setze([])
        t_zurueck = time.time() - t0
        gleich = {n: all(torch.equal(a, b) for a, b in zip((schalter.module[n].weight, schalter.module[n]._w8,
                                                             schalter.module[n]._sw), vorher[n])) for n in proben}
        aus(f"Merge-Pruefung: mergen {t_merge:.1f} s (Gewichte geaendert: {anders}), zuruecksetzen {t_zurueck:.1f} s, "
            f"bitgleich zum Ladezustand: {gleich}")
        if not all(gleich.values()):
            raise SystemExit("Zuruecksetzen nicht bitgleich")
        del vorher
    aus(f"Messung {time.strftime('%Y-%m-%d %H:%M')}: {torch.cuda.get_device_name(device)}, PCI-Bus {bus}, "
        f"FT_AUTOCAST={os.environ.get('FT_AUTOCAST')}, DiT geladen in {time.time() - t0:.0f} s, "
        f"LoRA {lora['id']}, Groessen {groessen}, {runden} Runden, Hooks {hooks}")
    os.makedirs(AUS, exist_ok=True)
    tag = "_".join(str(g) for g in groessen)
    protokoll = os.path.join(AUS, f"ergebnis_{tag}.jsonl")
    for groesse in groessen:
        e = eingaben(groesse, device)
        n_tok = e[0].shape[1] + e[2].shape[1]
        for runde in range(runden):
            for stufe in STUFEN:
                basis = stufe_setzen(stufe)
                # Reihenfolge je Runde umdrehen, damit Erwaermung/Takt nicht immer dieselbe Seite trifft
                faelle = [None] + hooks
                ausgaben = {}
                for hook in (faelle if runde % 2 == 0 else faelle[::-1]):
                    mit = hook is not None
                    r, y = miss(modell, e, schalter, lora if mit else None, WDH.get(groesse, 3), hook or "neu")
                    ausgaben[hook] = y
                    r.update({"groesse": groesse, "token": n_tok, "stufe": stufe, "basis": basis, "mit_lora": mit,
                              "hook": hook, "runde": runde,
                              "spitze_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2)})
                    with open(protokoll, "a", encoding="utf-8") as f:
                        f.write(json.dumps(r) + "\n")
                    ti = r["t_inst"]
                    aus(f"{groesse} px ({n_tok} Tok) {stufe:10s} {('LoRA ' + hook) if mit else 'ohne LoRA'} R{runde}: "
                        f"{r['t_frei'] * 1000:7.0f} ms/Durchlauf | mit Haken {ti * 1000:6.0f} ms: "
                        f"Attn {r['attention'] / ti:5.1%} ({r['n_attention']}), Linear {r['linear'] / ti:5.1%} "
                        f"({r['n_linear']}), LoRA {r['lora'] / ti:5.1%} ({r['n_lora']}), Rest {r['rest'] / ti:5.1%}")
                if len(hooks) > 1:  # Ausgabe des DiT: zweite Hook-Form gegen die erste
                    ref, y = ausgaben[hooks[0]], ausgaben[hooks[1]]
                    d = y - ref
                    v = {"vergleich": f"{hooks[1]}-{hooks[0]}", "groesse": groesse, "stufe": stufe, "runde": runde,
                         "max_abs": d.abs().max().item(), "rel_l2": (d.norm() / ref.norm()).item(),
                         "rel_zum_lora_beitrag": (d.norm() / (ref - ausgaben[None]).norm()).item(),
                         "lora_beitrag_rel": ((ref - ausgaben[None]).norm() / ref.norm()).item()}
                    with open(protokoll, "a", encoding="utf-8") as f:
                        f.write(json.dumps(v) + "\n")
                    aus(f"    Ausgabe {v['vergleich']}: max {v['max_abs']:.2e}, rel L2 {v['rel_l2']:.2e} "
                        f"({v['rel_zum_lora_beitrag']:.2e} des LoRA-Beitrags, der selbst {v['lora_beitrag_rel']:.2e} ist)")
        del e
        torch.cuda.empty_cache()
    schalter.setze([])
    # Zusammenfassung: Median ueber die Runden
    zeilen = [json.loads(z) for z in open(protokoll, encoding="utf-8")]
    zeilen = [z for z in zeilen if "t_frei" in z and "hook" in z]
    aus("\nZusammenfassung (Mittel ueber Runden; Bild = 20 Schritte x 2 Durchlaeufe):")
    for groesse in groessen:
        for stufe in STUFEN:
            def mittel(hook, k):
                v = [z[k] for z in zeilen if z["groesse"] == groesse and z["stufe"] == stufe and z["hook"] == hook]
                return sum(v) / len(v) if v else float("nan")
            ohne = mittel(None, "t_frei")
            for hook in hooks:
                mit = mittel(hook, "t_frei")
                lora_haken = mittel(hook, "t_inst") - mittel(hook, "attention") - mittel(hook, "linear") - mittel(hook, "rest")
                aus(f"  {groesse} px {stufe:10s} Hook {hook}: ohne {ohne * 1000:6.0f} ms, mit {mit * 1000:6.0f} ms, "
                    f"LoRA +{(mit - ohne) * 1000:5.0f} ms (+{(mit - ohne) / ohne:5.1%}) = +{(mit - ohne) * 40:5.1f} s je Bild; "
                    f"Bild ohne/mit ~{ohne * 40:5.0f}/{mit * 40:5.0f} s; Hook laut Haken {lora_haken * 1000:5.0f} ms")
    with open(os.path.join(AUS, f"ergebnis_{tag}.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(ZEILEN) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
