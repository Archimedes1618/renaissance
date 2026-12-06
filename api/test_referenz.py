r"""Referenz und Entwicklungsstufen (02.12.2026): gleiche Eingaben, alle Rechenwege von "Gold" bis heute.
In-Prozess wie ein API-Worker, je Karte ein Lauf (Server aus):
  Gold (Karte 0):  scripts\profil_schritt.ps1 -Karte 0 -Praezision fp32  -Skript ..\api\test_referenz.py
  Rest (Karte 1):  scripts\profil_schritt.ps1 -Karte 1 -Praezision mixed -Skript ..\api\test_referenz.py
Stufen (STUFEN): gold = alles fp32, auch die Attention (fp32 in Bloecken statt des fp16-Flash-Kernels) und der VAE;
alt = Stand 24.11. (Flash "alt", ohne Turbo, VAE alt); v6_w8a8_vaealt = Arbeitsstand 29.11.-01.12.; danach die heutigen
Modi mit VAE fp16. Saetze in dieser Reihenfolge (fortsetzbar, vorhandene Bilder werden uebersprungen):
  historie - alte Server-Auftraege vom 24./28.11. (Negativ-Prompt " " wie damals), alle Stufen, Vergleich mit den
             Originalen (damals rocBLAS mit Atomics, also nicht pixelgleich reproduzierbar)
  pruef    - ein Bild der Reihe Modi x Aufloesungen in-Prozess (muss pixelgleich zum Server-Bild sein)
  speicher - alle Stufen x Groessen mit 2 Schritten: Spitzen-Grafikspeicher (Entrauschen / VAE)
  reihe    - v4ext2-Endstand, Zauberer/Ritter/Frosch x 1024-1664 px, Stufen gold, alt, v6_w8a8_vaealt
             (die heutigen Modi liegen aus test_reihe_modi.py vor)
FT_SAETZE (Komma-Liste) waehlt Saetze aus. Ergebnisse: test_output\referenz\<satz>\*.png, ergebnisse_<praez>.jsonl"""
import gc
import glob
import json
import os
import sys
import time
from collections import OrderedDict

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
os.environ.setdefault("FT_QWEN3_TOKENIZER", r"C:\flux-train\models\qwen3-4b-tokenizer")
import torch  # noqa: E402

GOLD = not os.environ.get("FT_AUTOCAST")  # -Praezision fp32
ATTN = {"fp32": 0, "andere": 0}
if GOLD:
    _vorher = torch.nn.functional.scaled_dot_product_attention  # sitecustomize: Flash-Kernel (fp16)

    def sdpa_fp32(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        """Attention vollstaendig in fp32 (Bloecke: 4 Koepfe x 2048 Queries), ohne fp16-Umweg."""
        if attn_mask is not None or is_causal or dropout_p or kw or query.dim() != 4 or key.shape[1] != query.shape[1]:
            ATTN["andere"] += 1
            return _vorher(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                           scale=scale, **kw)
        ATTN["fp32"] += 1
        typ = query.dtype
        q, k, v = query.float(), key.float(), value.float()
        sk = scale if scale is not None else q.shape[-1] ** -0.5
        aus = torch.empty_like(q)
        with torch.autocast(device_type="cuda", enabled=False):
            for b in range(q.shape[0]):
                for h in range(0, q.shape[1], 4):
                    kt, vh = k[b, h:h + 4].transpose(-1, -2), v[b, h:h + 4]
                    for s in range(0, q.shape[2], 2048):
                        a = torch.softmax(torch.matmul(q[b, h:h + 4, s:s + 2048], kt) * sk, dim=-1)
                        aus[b, h:h + 4, s:s + 2048] = torch.matmul(a, vh)
        return aus.to(typ)

    torch.nn.functional.scaled_dot_product_attention = sdpa_fp32

import worker  # noqa: E402
import flash_gfx906  # noqa: E402
import vae_schnell  # noqa: E402
import w8a8  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

# config.json/state.json liegen nur im Hauptordner (Worktree-Lauf: dort nur lesen)
CONF = API if os.path.exists(os.path.join(API, "config.json")) else r"C:\flux-train\api"
AUS = os.environ.get("FT_AUS") or os.path.join(API, "test_output", "referenz")  # FT_AUS: anderer Zielordner
OUTPUTS = os.path.join(API, "outputs")
STUFEN = OrderedDict([  # Name -> (flash, turbo, vae); gold rechnet ohne Autocast in fp32
    ("gold", ("v6", None, "fp32")),
    ("alt", ("alt", None, "alt")),
    ("v6_w8a8_vaealt", ("v6", "w8a8", "alt")),
    ("v6_ohne", ("v6", None, "fp16")),
    ("v6_w8a8", ("v6", "w8a8", "fp16")),
    ("v6_voll", ("v6", "voll", "fp16")),
    ("v7_w8a8", ("v7", "w8a8", "fp16")),
    ("v7_voll", ("v7", "voll", "fp16")),
    # benannte Turbo-Stufen des Servers (02.12.2026); SmoothQuant-Satz wie im Server nur bei Bedarf
    ("hd", ("v7", "hd", "fp16")),
    ("hdfast", ("v7", "hdfast", "fp16")),  # seit 05.12.2026: hd mit LoRA-Merge und allen Fusionskerneln
    ("quality", ("v7", "quality", "fp16")),
    ("speed", ("v7", "speed", "fp16")),
    ("superspeed", ("v7", "superspeed", "fp16")),
])
STUFEN_SERVER = ("hd", "quality", "speed", "superspeed")
# FT_VARIANTE (z. B. "tausch_stueck", gesetzt von test_referenz_tausch.py): Bildnamen mit Endung, Feld "variante" im
# Protokoll; test_referenz_auswerten.py zieht solche Zeilen den Server-Zeiten vor.
VARIANTE = os.environ.get("FT_VARIANTE", "")
GROESSEN = [1024, 1280, 1536, 1664, 2048]  # 2048 seit 03.12.2026 (Reihe: nur gold und alt, Rest ueber den Server)
FIGUREN = {"zauberer": "an old wizard with a long white beard and a purple robe",
           "ritter": "a knight in silver armor with a red cape",
           "frosch": "a Frog wearing a black leather jacket, a stonewashed bluejeans and white hightop sneakers and sunglasses"}
VORLAGE = ("A pixel art spritesheet of {} on a solid magenta background. The spritesheet is a 3 by 3 grid of three rows "
           "of three frames - first row is 3 walking frames facing down, second row is 3 walking frames facing right, "
           "third row is 3 walking frames back view facing up.")
ENDSTAND = "endst__train_walk3x3dru_v4ext2_deosz_XL64_1024"
# alte Server-Auftraege: Name -> (Original-Bild-IDs (erste = Vorlage fuer Prompt/LoRA), fp32-Bild vom 28.11.)
# SmoothQuant-Reihe (03.12.2026): bringt die Glaettung bei vielen Motiven Rauschabstand zu Gold oder kostet sie welchen?
# 6 Lauf-Sheets mit der v4ext2-LoRA (neue Figuren, nicht in der Kalibrierung) + 6 Fotomotive ohne LoRA, 1024 und 1536 px.
# Stufen paarweise: speed <-> v7_w8a8, superspeed <-> v7_voll (gleiche Rechnung ohne SmoothQuant).
SQ_MOTIVE = OrderedDict([
    ("fuchs", ("sheet", "a red fox with a blue scarf", 101)),
    ("roboter", ("sheet", "a small robot with glowing green eyes", 102)),
    ("pirat", ("sheet", "a pirate captain with a wooden leg and a tricorn hat", 103)),
    ("maedchen", ("sheet", "a little girl in a yellow raincoat and red boots", 104)),
    ("skelett", ("sheet", "a skeleton warrior with a rusty sword and a round shield", 105)),
    ("katze", ("sheet", "a fat orange cat wearing a golden crown", 106)),
    ("fischer", ("foto", "portrait photo of an elderly fisherman with a weathered face, soft window light", 201)),
    ("ramen", ("foto", "a bowl of ramen on a wooden table, steam rising, shallow depth of field", 202)),
    ("tokio", ("foto", "a busy night street in Tokyo with neon signs reflecting on wet asphalt in the rain", 203)),
    ("berge", ("foto", "a snowy mountain landscape at sunrise with a frozen lake in the foreground", 204)),
    ("libelle", ("foto", "macro photo of a dragonfly on a reed covered in morning dew", 205)),
    ("bibliothek", ("foto", "the interior of an old library with tall wooden shelves and a spiral staircase", 206)),
    # ab hier 03.12.2026 nachmittags fuer den Satz sqgross (20 Motive)
    ("drache", ("sheet", "a small green dragon with tiny wings", 107)),
    ("ninja", ("sheet", "a ninja in a dark blue outfit with a katana", 108)),
    ("koch", ("sheet", "a chef with a tall white hat holding a frying pan", 109)),
    ("astronaut", ("sheet", "an astronaut in a white spacesuit with an orange visor", 110)),
    ("oldtimer", ("foto", "a red vintage car parked on a cobblestone street in Rome, afternoon sun", 207)),
    ("welpe", ("foto", "close-up photo of a golden retriever puppy lying in green grass", 208)),
    ("leuchtturm", ("foto", "a lighthouse on a rocky cliff during a storm, waves crashing against the rocks", 209)),
    ("wein", ("foto", "a glass of red wine on a marble kitchen counter, candle light, bokeh", 210)),
])
SQ_STUFEN = ["v7_w8a8", "speed", "v7_voll", "superspeed"]
# Satz lora11 (05.12.2026, Plan Ansatz 11): Stil-Trigger der Pipeline-Test-LoRA, ein Trainingsmotiv und drei neue
L11_PROMPTS = OrderedDict([
    ("objektiv", "vgflx style, product photo of a titanium 50mm f/1.4 camera lens with blue anodized rings on a dark "
                 "slate stone, studio lighting"),
    ("kamera", "vgflx style, product photo of a vintage camera on a dark slate stone, studio lighting"),
    ("teekanne", "vgflx style, a ceramic teapot on a wooden table by a window, soft morning light"),
    ("huette", "vgflx style, a small wooden mountain cabin in the snow at dusk, warm light in the windows"),
])
SQ_GROESSEN = [1024, 1536]
# Satz sqgross (03.12.2026): 20 Motive; 1024 px mit 5 Seeds (Basis + 1000*k), sonst 1 Seed; dazu hd und quality fuer
# die Uebersicht. Basis-Seed heisst wie in sqreihe (sq_<motiv>_<g>), vorhandene Bilder werden wiederverwendet.
# FT_GROESSEN (Komma-Liste) waehlt Groessen, FT_TEIL "k/n" nimmt jedes n-te Motiv ab k (Aufteilung auf die Karten).
SQG_SEEDS = {1024: 5}
SQG_STUFEN = ["v7_w8a8", "speed", "v7_voll", "superspeed", "hd", "quality"]
HISTORIE = OrderedDict([
    ("v4ext2ck900_1024_s11", (["0566f9a8bf1b4c47906143b9cc63d96f", "25ccac0afd484c54a8e91ca3b37db6d6"],
                              "b8f8776cb4bb4b04a164601e50c0d70f")),
    ("z35ck1700_512_s11", (["1cdd293d1bfc44acb4f0be62c992c737", "9eea464c4e5142fc92e0a2e1c588d7b9",
                            "7474ad2d9a2f4c788d3e8f789a8f9828", "5f01614c3b844abaa990abc5958cb404"],
                           "f6cfcfa7c34d491bbe3319e6229596ea")),
    ("z35ck1700_512_s22", (["735ae216054e45dc9c5f595ecf3561e2", "febe3f7e68794b3f91799880f528d67c",
                            "7cbf1191a42a4d8b800fd7ea550d6e4f"], "ca93a59ffdf240028ebc419045dd9805")),
])


class KeinServer:
    wid = 9

    def post(self, *a, **k):
        return {}


def original(bid):
    treffer = glob.glob(os.path.join(OUTPUTS, "*", bid + ".png"))
    return treffer[0] if treffer else None


def lora_aufloesen(lid):
    if not lid:
        return []
    if lid.endswith(".safetensors"):  # Datei direkt (musubi-Format, wie damals mit --lora_weight)
        return [{"id": os.path.basename(lid), "weight": 1.0, "path": lid, "format": "?",
                 "sig": f"{lid}:{os.path.getmtime(lid)}"}]
    with open(os.path.join(CONF, "state.json"), encoding="utf-8") as f:
        aufgaben = json.load(f)["tasks"].values()
    for t in aufgaben:
        for l in t.get("lora_resolved") or []:
            if l["id"] == lid and os.path.exists(l["path"]):
                return [dict(l, weight=1.0)]
    raise SystemExit(f"LoRA {lid} nicht gefunden")


def aktion_auftraege(n=None):
    """Aktions-Sheets (1024 px, ein Referenzbild) aus state.json: je Referenzbild der juengste fertige Auftrag mit
    vorhandener LoRA, die n (FT_AKT_N, Standard 4) haeufigsten Referenzbilder. Liefert [(motiv, Parameter)]."""
    n = n or int(os.environ.get("FT_AKT_N", "4"))
    with open(os.path.join(CONF, "state.json"), encoding="utf-8") as f:
        aufgaben = list(json.load(f)["tasks"].values())
    je_ref = OrderedDict()
    for t in aufgaben:
        p = t["params"]
        if (t.get("status") == "done" and len(t.get("ref_paths") or []) == 1 and p.get("width") == 1024
                and p.get("height") == 1024 and all(os.path.exists(r) for r in t["ref_paths"])
                and all(os.path.exists(l["path"]) for l in t.get("lora_resolved") or [])):
            je_ref.setdefault(os.path.basename(t["ref_paths"][0])[:6], []).append(t)
    wahl = sorted(je_ref.items(), key=lambda kv: -len(kv[1]))[:n]
    aus = []
    for ref, liste in sorted(wahl):
        t = liste[-1]
        p = t["params"]
        aus.append((ref, {"prompt": p["prompt"], "negative_prompt": p.get("negative_prompt", ""), "seed": int(p["seed"]),
                          "width": 1024, "height": 1024, "steps": int(p["steps"]), "guidance": float(p["guidance"]),
                          "lora": "", "loras_fest": t.get("lora_resolved") or [], "ref_images": t["ref_paths"],
                          "task_id": t["task_id"]}))
    return aus


def auftraege():
    """(satz, name, stufe, task-Parameter) in Rechenreihenfolge."""
    saetze = [s.strip() for s in os.environ.get("FT_SAETZE", "historie,pruef,speicher,reihe").split(",") if s.strip()]
    stufen = ["gold"] if GOLD else [s for s in STUFEN if s != "gold"]
    from PIL import Image
    liste = []
    for satz in saetze:
        if satz == "historie":
            for name, (ids, _) in HISTORIE.items():
                m = json.loads(Image.open(original(ids[0])).text["unsloth"])
                p = {"prompt": m["prompt"], "negative_prompt": " ", "seed": int(m["seed"]), "width": int(m["width"]),
                     "height": int(m["height"]), "steps": int(m["steps"]), "guidance": float(m["guidance"]),
                     "lora": m["loras"][0]["id"]}
                liste += [(satz, name, s, p) for s in stufen]
        elif satz == "pruef" and not GOLD:
            p = {"prompt": VORLAGE.format(FIGUREN["zauberer"]), "negative_prompt": "", "seed": 11, "width": 1024,
                 "height": 1024, "steps": 20, "guidance": 5.0, "lora": ENDSTAND}
            liste.append((satz, "v4ext2_zauberer_1024", "v6_ohne", p))
        elif satz == "speicher":
            for g in GROESSEN:
                p = {"prompt": VORLAGE.format(FIGUREN["zauberer"]), "negative_prompt": "", "seed": 11, "width": g,
                     "height": g, "steps": 2, "guidance": 5.0, "lora": ENDSTAND}
                liste += [(satz, f"zauberer_{g}", s, p) for s in stufen]
        elif satz == "samples":
            # Proben vom 23.11. (output\samples, scripts\gen_timed.ps1 / flux2_generate_image.py: Guidance 4,
            # Negativ-Prompt " "): Pavillon ohne LoRA 1024 px 5 Schritte (wie damals) und 20 Schritte; Kamera 512 px,
            # 28 Schritte mit der Test-LoRA der Pipeline
            pav = ("a minimalist concrete and glass pavilion on a still lake at blue hour, warm interior light, "
                   "reflection in the water, pine forest")
            kam = "vgflx style, product photo of a vintage camera on a dark slate stone, studio lighting"
            for name, prompt, seed, g, steps, lora in (
                    ("pavillon_s1234_5", pav, 1234, 1024, 5, ""), ("pavillon_s99_5", pav, 99, 1024, 5, ""),
                    ("pavillon_s1234_20", pav, 1234, 1024, 20, ""),
                    ("kamera_s1234_28", kam, 1234, 512, 28, r"C:\flux-train\output\pipeline_test_lora.safetensors")):
                p = {"prompt": prompt, "negative_prompt": " ", "seed": seed, "width": g, "height": g, "steps": steps,
                     "guidance": 4.0, "lora": lora}
                liste += [(satz, name, s, p) for s in stufen]
        elif satz == "sqgross":
            groessen = [int(x) for x in os.environ.get("FT_GROESSEN", "1024,1280,1536,1664,2048").split(",") if x.strip()]
            teil = os.environ.get("FT_TEIL", "0/1")
            k_teil, n_teil = (int(x) for x in teil.split("/"))
            # Auswahl (05.12.2026, Hook-Vergleich): FT_SQG_SEEDS (Seeds je Groesse), FT_SQG_STUFEN, FT_SQG_ART
            n_seeds = int(os.environ["FT_SQG_SEEDS"]) if os.environ.get("FT_SQG_SEEDS") else None
            sqg_stufen = [s.strip() for s in os.environ.get("FT_SQG_STUFEN", ",".join(SQG_STUFEN)).split(",") if s.strip()]
            nur_art = os.environ.get("FT_SQG_ART")
            nur_motive = [x.strip() for x in os.environ.get("FT_SQG_MOTIVE", "").split(",") if x.strip()]
            for g in groessen:
                for k in range(n_seeds or SQG_SEEDS.get(g, 1)):
                    for i, (motiv, (art, text, seed)) in enumerate(SQ_MOTIVE.items()):
                        if i % n_teil != k_teil or (nur_art and art != nur_art) or (nur_motive and motiv not in nur_motive):
                            continue
                        s = seed + 1000 * k
                        p = {"prompt": VORLAGE.format(text) if art == "sheet" else text, "negative_prompt": "",
                             "seed": s, "width": g, "height": g, "steps": 20, "guidance": 5.0 if art == "sheet" else 4.0,
                             "lora": ENDSTAND if art == "sheet" else ""}
                        name = f"sq_{motiv}_{g}" if k == 0 else f"sq_{motiv}_s{s}_{g}"
                        liste += [("sqreihe", name, st, p) for st in (["gold"] if GOLD else sqg_stufen)]
        elif satz == "sqreihe":
            for g in SQ_GROESSEN:
                for motiv, (art, text, seed) in list(SQ_MOTIVE.items())[:12]:
                    p = {"prompt": VORLAGE.format(text) if art == "sheet" else text, "negative_prompt": "", "seed": seed,
                         "width": g, "height": g, "steps": 20, "guidance": 5.0 if art == "sheet" else 4.0,
                         "lora": ENDSTAND if art == "sheet" else ""}
                    liste += [(satz, f"sq_{motiv}_{g}", s, p) for s in (["gold"] if GOLD else SQ_STUFEN)]
        elif satz == "reihe2048":
            # 03.12.2026: 2048 px in-Prozess fuer die Stufen mit und ohne SmoothQuant (FT_STUFEN, Komma-Liste)
            wahl = [s.strip() for s in os.environ.get("FT_STUFEN", "v7_voll,v7_w8a8,speed,superspeed").split(",") if s.strip()]
            for figur, text in FIGUREN.items():
                p = {"prompt": VORLAGE.format(text), "negative_prompt": "", "seed": 11, "width": 2048, "height": 2048,
                     "steps": 20, "guidance": 5.0, "lora": ENDSTAND}
                liste += [("reihe", f"v4ext2_{figur}_2048", s, p) for s in wahl]
        elif satz == "speicher2048":
            wahl = [s.strip() for s in os.environ.get("FT_STUFEN", "speed,superspeed").split(",") if s.strip()]
            p = {"prompt": VORLAGE.format(FIGUREN["zauberer"]), "negative_prompt": "", "seed": 11, "width": 2048,
                 "height": 2048, "steps": 2, "guidance": 5.0, "lora": ENDSTAND}
            liste += [("speicher", "zauberer_2048", s, p) for s in wahl]
        elif satz == "gesamt":
            # 06.12.2026 (docs\results\uebersicht_gesamt.png): Zauberer-Lauf-Sheet (v4ext2-Endstand, Seed 11) ueber
            # FT_GROESSEN (Standard 512,1024,1536,2048) in den Stufen FT_GES_STUFEN, gegen den Stand 24.11. ("alt";
            # fuer den damaligen Weg mit FT_LORA_HOOK=alt und FT_QK_ROPE/FT_GATE_RES/FT_SWIGLU/FT_LN_MOD=0 rechnen)
            groessen = [int(x) for x in os.environ.get("FT_GROESSEN", "512,1024,1536,2048").split(",") if x.strip()]
            ges = [x.strip() for x in os.environ.get("FT_GES_STUFEN", "hd,hdfast,quality,speed,superspeed").split(",")
                   if x.strip()]
            # FT_GES_SCHRITTE / FT_GES_GUIDANCE: distilled (FT_DIT_VERSION=klein-4b) ueblich 8 Schritte, Guidance wirkungslos
            schritte = int(os.environ.get("FT_GES_SCHRITTE", "20"))
            for g in groessen:
                p = {"prompt": VORLAGE.format(FIGUREN["zauberer"]), "negative_prompt": "", "seed": 11, "width": g,
                     "height": g, "steps": schritte, "guidance": float(os.environ.get("FT_GES_GUIDANCE", "5.0")),
                     "lora": ENDSTAND}
                liste += [(satz, f"ges_zauberer_{g}", s, p) for s in ges]
        elif satz == "hdneutral":
            # 05.12.2026 (docs\zusammenfassung_presets.md): hd "bitgleich" gegen hd "neutral zu Gold" (Merge + alle
            # Fusionskernel) und Gold. Varianten ueber FT_VARIANTE und die Schalter FT_LORA_HOOK / FT_QK_ROPE /
            # FT_GATE_RES / FT_SWIGLU / FT_LN_MOD. LoRA: Pipeline-Test 300 Schritte ohne int8 (vgflx-Stil).
            lora = os.path.join(API, "test_output", "training_11_300", "lora", "w8_aus_512.safetensors")
            # FT_HDN_KAMERA_SEEDS (Komma-Liste): statt Kamera/Fischer nur Kamera mit diesen Seeds (Name hdn_kamera_s<seed>)
            seeds = [int(x) for x in os.environ.get("FT_HDN_KAMERA_SEEDS", "").split(",") if x.strip()]
            motive = ([(f"kamera_s{s}", L11_PROMPTS["kamera"], s) for s in seeds] if seeds else
                      [("kamera", L11_PROMPTS["kamera"], 1234),
                       ("fischer", "vgflx style, portrait photo of an elderly fisherman with a weathered face, soft "
                                   "window light", 201)])
            hdn_stufen = [x.strip() for x in os.environ.get("FT_HDN_STUFEN", "hd").split(",") if x.strip()]
            for motiv, prompt, seed in motive:
                p = {"prompt": prompt, "negative_prompt": " ", "seed": seed, "width": 1024, "height": 1024,
                     "steps": 20, "guidance": 4.0, "lora": lora}
                liste += [(satz, f"hdn_{motiv}", s, p) for s in (["gold"] if GOLD else hdn_stufen)]
        elif satz == "lora11":
            # 05.12.2026, Plan Ansatz 11: Bilder mit den 30-Schritte-LoRAs des Pipeline-Tests (512 px; ohne int8, vor,
            # voll, ohne Flash, Seed 43) und ohne LoRA, gleiche Rechnung (Stufe FT_L11_STUFE, Standard hd).
            # FT_TEIL "k/n" verteilt die LoRA-Varianten auf die Karten.
            # FT_L11_LORA: Ordner der LoRAs (Standard training_11\lora; 300 Schritte: training_11_300\lora)
            ordner = os.environ.get("FT_L11_LORA") or os.path.join(API, "test_output", "training_11", "lora")
            varianten = ["ohne"] + [v for v in ("aus", "vor", "voll", "noflash", "fp32", "seed43")
                                    if os.path.exists(os.path.join(ordner, f"w8_{v}_512.safetensors"))]
            nur_v = [x.strip() for x in os.environ.get("FT_L11_VARIANTEN", "").split(",") if x.strip()]
            varianten = [v for v in varianten if not nur_v or v in nur_v]
            k_teil, n_teil = (int(x) for x in os.environ.get("FT_TEIL", "0/1").split("/"))
            stufe_l11 = os.environ.get("FT_L11_STUFE", "hd")
            for i, v in enumerate(varianten):
                if i % n_teil != k_teil:
                    continue
                lora = "" if v == "ohne" else os.path.join(ordner, f"w8_{v}_512.safetensors")
                for motiv, prompt in L11_PROMPTS.items():
                    p = {"prompt": prompt, "negative_prompt": " ", "seed": 1234, "width": 1024, "height": 1024,
                         "steps": 20, "guidance": 4.0, "lora": lora}
                    liste += [(satz, f"l11_{motiv}_{v}", s, p) for s in (["gold"] if GOLD else [stufe_l11])]
        elif satz == "aktion":
            # 05.12.2026, Plan Ansatz 9: Aktions-Sheets mit Referenzbild aus state.json, Referenz-K/V-Cache mit den
            # Intervallen FT_RC (Komma-Liste, 0 = aus; Gold nur ohne Cache), Stufen FT_AKT_STUFEN
            # Eintrag "N" oder "N@S": Intervall N, Cache erst ab Schritt S (davor voll)
            rcs = [x.strip() for x in os.environ.get("FT_RC", "0,4,20").split(",") if x.strip()]
            nur_motive = [x.strip() for x in os.environ.get("FT_AKT_MOTIVE", "").split(",") if x.strip()]
            akt_stufen = [s.strip() for s in os.environ.get("FT_AKT_STUFEN", ",".join(STUFEN_SERVER)).split(",") if s.strip()]
            k_teil, n_teil = (int(x) for x in os.environ.get("FT_TEIL", "0/1").split("/"))
            for i, (motiv, p) in enumerate(aktion_auftraege()):
                if i % n_teil != k_teil or (nur_motive and motiv not in nur_motive):
                    continue
                for rc in (["0"] if GOLD else rcs):
                    n_rc, _, ab = rc.partition("@")
                    name = f"akt_{motiv}" + (f"_rc{n_rc}" if int(n_rc) else "") + (f"_ab{ab}" if ab else "")
                    liste += [(satz, name, s, dict(p, ref_cache=int(n_rc), ref_cache_ab=int(ab or 0)))
                              for s in (["gold"] if GOLD else akt_stufen)]
        elif satz == "reihe":
            for g in GROESSEN:
                for figur, text in FIGUREN.items():
                    p = {"prompt": VORLAGE.format(text), "negative_prompt": "", "seed": 11, "width": g, "height": g,
                         "steps": 20, "guidance": 5.0, "lora": ENDSTAND}
                    liste += [(satz, f"v4ext2_{figur}_{g}", s, p) for s in stufen[:(1 if g == 2048 else 2) if not GOLD else 1]]
    return liste


def flops_je_durchlauf(params, s_img, s_txt, n_bloecke, hidden):
    """Rechnerische FLOPs eines DiT-Durchlaufs: Linear 2*Gewichte*Token, Attention 4*S^2*hidden je Block."""
    f = 0
    for name, n in params:
        if name.startswith("double_blocks."):
            f += 2 * n * (s_img if ".img_" in name else s_txt)
        elif name.startswith("single_blocks."):
            f += 2 * n * (s_img + s_txt)
        elif name.startswith(("img_in", "final_layer.linear")):
            f += 2 * n * s_img
        elif name.startswith("txt_in"):
            f += 2 * n * s_txt
        else:
            f += 2 * n  # Modulation, Zeit-Einbettung: ein Vektor
    return f + n_bloecke * 4 * (s_img + s_txt) ** 2 * hidden


def main():
    liste = auftraege()
    praez = "fp32" if GOLD else "mixed"
    print(f"{len(liste)} Auftraege ({praez}), Attention {'fp32 in Bloecken' if GOLD else 'Flash je Stufe'}", flush=True)
    with open(os.path.join(CONF, "config.json"), encoding="utf-8-sig") as f:
        m = json.load(f)["model"]
    # FT_DIT_VERSION (06.12.2026): anderes DiT aus model.alternativen, z. B. "klein-4b" (distilled, ohne CFG)
    if os.environ.get("FT_DIT_VERSION") and os.environ["FT_DIT_VERSION"] != m["model_version"]:
        v = os.environ["FT_DIT_VERSION"]
        alternativen = m.get("alternativen") or {
            "klein-4b": r"C:\vegaflux-studio2\models\black-forest-labs_FLUX.2-klein-4B\flux-2-klein-4b.safetensors"}  # Standard wie api\server.py STANDARD_CONFIG
        m = dict(m, model_version=v, dit=alternativen[v])
        print(f"DiT {v}: {m['dit']}", flush=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    info = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
    te = flux2_utils.load_text_embedder(info, m["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(m["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, m["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    params = [(n, p.numel()) for n, p in modell.named_parameters() if p.ndim == 2]
    n_bloecke, hidden = len(modell.double_blocks) + len(modell.single_blocks), modell.hidden_size
    if not GOLD:
        w8a8.einbauen(modell, danach_fp16=True)
        # wie im Server seit 05.12.2026: SmoothQuant aus; FT_SMOOTHQUANT=1 schaltet ihn fuer speed/superspeed ein
        # (Stand bis 04.12.2026, Satz nur bei Bedarf: worker.erzeuge legt ihn an bzw. gibt ihn frei)
        if os.environ.get("FT_SMOOTHQUANT") == "1":
            worker.SMOOTHQUANT_PFAD = os.path.join(API, worker.SMOOTHQUANT_STANDARD)
    schalter = worker.LoraSchalter(modell, torch.float32 if GOLD else torch.float16, device, 2, m["dit"])
    cache = OrderedDict()

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te
    loras = {}
    protokoll = os.path.join(AUS, f"ergebnisse_{praez}.jsonl")
    os.makedirs(AUS, exist_ok=True)
    for n, (satz, name, stufe, p) in enumerate(liste, 1):
        os.makedirs(os.path.join(AUS, satz), exist_ok=True)
        ziel = os.path.join(AUS, satz, f"{name}_{stufe}{'_' + VARIANTE if VARIANTE else ''}.png")
        if os.path.exists(ziel):
            continue
        if p["lora"] not in loras:
            loras[p["lora"]] = lora_aufloesen(p["lora"])
        flash, turbo, vae = STUFEN[stufe]
        if GOLD and p["width"] * p["height"] > 1664 * 1664:
            # 2048 px: VAE fp32 braucht 16 GB am Stueck und passt neben dem fp32-DiT nur in Kacheln (GroupNorm je
            # Kachel -> Farbstich). VAE fp16 liegt 72-75 dB an fp32 (MESSWERTE 3), weit ueber allen Vergleichen hier.
            vae = "fp16"
        t = {"task_id": f"{name}_{stufe}", "prompt": p["prompt"], "negative_prompt": p["negative_prompt"],
             "seed": p["seed"], "width": p["width"], "height": p["height"], "steps": p["steps"],
             "guidance": p["guidance"], "loras": p.get("loras_fest") or loras[p["lora"]],
             "ref_images": p.get("ref_images", []), "vae": vae, "flash": flash,
             "out_path": ziel, "meta": {"test": "referenz", "satz": satz, "stufe": stufe}}
        if turbo:
            t["turbo"] = turbo
        if p.get("ref_cache"):
            t["ref_cache"] = p["ref_cache"]
            t["ref_cache_ab"] = p.get("ref_cache_ab", 0)
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        grund = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        spitzen = {}
        fuer_orig = ae.fuer

        def fuer(modus):  # wird direkt vor dem VAE-Decode aufgerufen: Spitze des Entrauschens festhalten
            torch.cuda.synchronize(device)
            spitzen["entr"] = torch.cuda.max_memory_allocated(device)
            spitzen["entr_res"] = torch.cuda.max_memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            return fuer_orig(modus)

        ae.fuer = fuer
        attn0 = dict(ATTN)
        try:
            # mit Reserve wie im Server: reicht der Speicher nicht, Text-Encoder auslagern (gleiche Rechnung)
            erg = worker.erzeuge_mit_reserve(t, KeinServer(), schalter, kodiere, ae, modell, info, device, praez)
        finally:
            ae.fuer = fuer_orig
        torch.cuda.synchronize(device)
        z = erg["meta"]["timings"]
        s_img = (p["width"] // 16) * (p["height"] // 16)
        s_txt, s_neg = z.get("text_token") or (kodiere(p["prompt"]).shape[1], kodiere(p["negative_prompt"]).shape[1])
        fl = p["steps"] * (flops_je_durchlauf(params, s_img, s_txt, n_bloecke, hidden)
                           + (0 if info.guidance_distilled else flops_je_durchlauf(params, s_img, s_neg, n_bloecke, hidden)))
        gb = 2**30
        zeile = {"satz": satz, "name": name, "stufe": stufe, "groesse": p["width"], "seed": p["seed"],
                 "steps": p["steps"], "lora": p["lora"], "praezision": praez, "denoise_s": z["denoise_s"],
                 "decode_s": z["decode_s"], "total_s": z["total_s"], "vae": z.get("vae"), "vae_kacheln": z.get("vae_tiles"),
                 "grund_gb": round(grund / gb, 2), "spitze_entr_gb": round(spitzen.get("entr", 0) / gb, 2),
                 "reserviert_entr_gb": round(spitzen.get("entr_res", 0) / gb, 2),
                 "spitze_dec_gb": round(torch.cuda.max_memory_allocated(device) / gb, 2),
                 "token_bild": s_img, "token_text": s_txt, "flops": fl, "tflops_eff": round(fl / z["denoise_s"] / 1e12, 2),
                 "flash_kernel": erg["meta"].get("flash_kernel"),
                 "attn_fp32": ATTN["fp32"] - attn0["fp32"], "attn_andere": ATTN["andere"] - attn0["andere"],
                 "pfad": ziel, "variante": VARIANTE}
        with open(protokoll, "a", encoding="utf-8") as f:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(liste)}] {satz} {name} {stufe}: Entrauschen {z['denoise_s']:.1f} s, gesamt {z['total_s']:.1f} s, "
              f"Spitze {zeile['spitze_entr_gb']:.1f}/{zeile['spitze_dec_gb']:.1f} GB (Grund {zeile['grund_gb']:.1f}), "
              f"{zeile['tflops_eff']:.2f} TF, VAE {zeile['vae']}{' Kacheln ' + str(zeile['vae_kacheln']) if zeile['vae_kacheln'] else ''}",
              flush=True)
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
