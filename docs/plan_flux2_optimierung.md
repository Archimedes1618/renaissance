# Plan: FLUX.2-klein-spezifische Optimierungen (Auswertung „LoRA-Ranks bei FLUX.2-klein-4B“)

Erstellt 04.12.2026, überarbeitet 05.12.2026 nach Archis Entscheidungen und dem Ergebnis der SmoothQuant-Reihe
(MESSWERTE 4.7). Nur Analyse, nichts umgebaut, keine GPU benutzt. Quelle ist
`D:\rueckfrage_2026-11-28\LoRA-Ranks bei FLUX.2-klein-4B.md`. Der Text steht in den Zeilen 1–145, der Rest sind
eingebettete Bilder. Abgeglichen mit `api\worker.py`, `api\lora_formate.py`, `scripts\w8a8.py`,
`scripts\flash_gfx906.py`, `musubi-tuner\src\musubi_tuner\flux_2\*`, `scripts\train_pipeline_test.ps1`,
`README.md` und `MESSWERTE.md`.

**Stand 05.12.2026:**
- Der `sqgross`-Test ist fertig. SmoothQuant ist seit main `e8314b6` standardmäßig aus: speed = v7 + W8A8
  (~68 s bei 1024 px), superspeed = v7 voll (~65 s). Der 3,4-GB-Satz und der Einbruch bei 2048 px fallen weg
  (2048 px: speed 430 s, superspeed 375 s statt 805 / 749 s). Wieder einschaltbar nur mit Config `"smoothquant"`.
- Der Server ist aus, beide MI60 sind frei. GPU-Läufe beginnen erst, wenn Archi sie freigibt.
- Gestrichen hat Archi die Ansätze 2, 3, 6 und 10 sowie das Auflösungs-Curriculum aus 8 (Abschnitt 2a). Die
  übrigen Ansätze behalten ihre Nummern, damit Verweise gültig bleiben.
- Alle Grundmessungen laufen gegen den neuen Stand (speed/superspeed ohne SmoothQuant).

**Ergebnisse ab 05.12.2026 (GPU-Läufe nach Archis Freigabe, Details MESSWERTE 4.8):**
- *Grundmessung* (Schritt 1): Die LoRA kostet je Durchlauf ~200 ms bei 1024 px und ~500 ms bei 2048 px, in allen Stufen
  gleich (1024: hd +7,8 %, speed +13,4 %, superspeed +14,3 %). Die Schätzung aus 0.2 stimmt. Zeitaufteilung ohne LoRA
  gemessen (ersetzt 0.3): 1024 superspeed Attention 28 %, Linear 54 %, Rest 18 %; 2048 superspeed 59 / 32 / 9 %.
- *Ansatz 1 umgesetzt* (`worker.py`, `lora_hook` `"neu"`, jetzt Standard): LoRA-Kosten 200 → 152 ms je Durchlauf, ~2 s
  je Bild bei 1024 px (−1,3 % hd, −2,5 bis −2,8 % speed/superspeed), 2048 px ~5 s. Gegen Gold neutral.
- *Ansatz 4 umgesetzt* (`lora_hook` `"merge"`, fp16 und int8 neu aus W + ΔW in fp32, Zurücksetzen bitgleich, Wechsel
  ~3 s): LoRA-Kosten ~0. Bild 1024 px: hd −6,4 %, speed −11,4 %, superspeed −11,8 %; 1664 px −3,4 / −5,8 / −6,5 %;
  2048 px −20 s (−5 %). Qualität: hd neutral; int8 bei 1024 px über 50 Fälle neutral, bei 1280–2048 px (80 Fälle)
  −0,5 dB gegen Gold [−0,93; −0,04], also klein, aber belegt; Ursache nicht die Gewichtsquantisierung (MESSWERTE 4.8).
  **`"merge"` ist seit 05.12.2026 Standard in diesem Branch** (Archi). Die Server-Auftragswahl bevorzugt im
  Merge-Betrieb Aufträge mit genau den gemergten LoRAs. Mischform (merge für hd, Hook neu für int8) verworfen: merge bleibt für alle Stufen (Archi, 05.12.2026).
- *Ansatz 5 gemessen* (Gold fp32, 1024 px, Schalter `text_kurz`, Standard aus): Auf die echte Länge gekürzt sind die
  Bilder entstellt (10 Motive, Median 13 dB zu Gold, Fotos verzerrt); Pad-Zustände auf 0 ebenso. Mit 256 bzw. 128
  Positionen bleiben die Bilder sauber, sind aber andere Bilder (13–22 dB), bei −10 bzw. −13 % Entrauschzeit (fp32).
  Stufen mit 256/128 (Fischer, Ramen): Entrauschen −6 bis −8 % bzw. ~−10 % in allen Stufen inkl. quality;
  jede Stufe trifft ihr gekürztes Gold so gut wie heute ihr 512-Gold. Nutzen nur als bewusst anderes Bild.
  **Als Option eingebaut** (Archi, 05.12.2026): `"text_kurz": 256 | 128` je Auftrag, Standard aus, in
  `api/README.md` unter „Performance-Stellschrauben“.
- *Ansatz 7, erster Kernel* (05.12.2026): Rest-Profil gemessen (`api/test_rest_profil.py`): QK-Norm + RoPE ~150 ms
  je Durchlauf bei 1024 px, größter Posten außerhalb GEMM/Attention; danach int8-Dequant 57 ms, SwiGLU + cat 47 ms,
  Gate 17 ms, Quant 22 ms. Kernel `qk_norm_rope` (QK-Norm + RoPE + q/k/v-Verkettung, Config `qk_rope`, Standard an):
  Bild 1024 px hd −4,9 %, quality −6,6 %, speed −9,1 %, superspeed −9,3 %; 2048 px −5 bis −7 % je Durchlauf. hd
  pixelnah, gegen Gold neutral (MESSWERTE 4.10).
- *Ansatz 7, zweiter Kernel*: Dequant + Gate + Residual (Config `gate_res`, Standard an), bitgleich, aber nur ~−1 %
  (1024 px) bzw. ~−0,5 % (2048 px): der Dequant bleibt, das Profil überzeichnete die kleinen Kernel. Übrige
  Kandidaten (SwiGLU + cat + Quant, LayerNorm + Modulation) nach derselben Rechnung je ~1 %.
- *Ansatz 7, dritter Kernel*: SwiGLU + cat + int8-Quant (Config `swiglu`, Standard an), bitgleich, −2,5 % speed/
  superspeed, −0,6 % hd (1024 px). **Ansatz 7 zusammen:** Durchlauf 1024 px hd −5,5 %, speed −11,6 %, superspeed
  −12,5 %; 2048 px −5,7 / −8,8 / −8,0 %.
- *Ansatz 7, vierter Kernel*: LayerNorm + Modulation + int8-Quant (Config `ln_mod`, Standard an), **nicht bitgleich**
  (wie `qk_rope`), −2 % speed/superspeed, −1 % hd. **Alle vier zusammen**, Bild 1024 px: hd −5,5 %, quality −7,8 %,
  speed −10,6 %, superspeed −10,8 %; gegen Gold in quality und int8 neutral, hd ~−1 dB (bei 47 dB, unsichtbar).
  Für Nähe zu früheren Bildern: `qk_rope` und `ln_mod` abschaltbar, `gate_res`/`swiglu` sind bitgleich.
- *Ansatz 9* (05.12.2026, Referenz-K/V-Cache, `flux2_models.FtRefCache`): Durchlauf aus dem Cache −40 % (hd) bzw.
  −46 % (int8). Bilder (4 Aktions-Sheets gegen Gold, Figur getrennt vom Hintergrund gemessen): N=20 (nur Schritt 0)
  zerstört die Figur; N=2 −20 bis −23 % Entrauschen, int8-Stufen auf der Figur −0,7 bis −1,4 dB, hd −11 dB (dann
  etwa quality-Niveau); N=4 −31 bis −35 %, −3 bis −4 dB (hd −15). Nicht pixelgleich, nach Archis Sicht kaum
  wahrnehmbar. **Als Option eingebaut** (Archi, 05.12.2026): `"ref_cache": 2 | 4` je Auftrag (nur mit
  Referenzbild), Standard aus, GUI „Referenz-Cache“, in `api/README.md` unter „Performance-Stellschrauben“.
  Details MESSWERTE 4.11.
- *Trainingspunkt 8b* (05.12.2026, 512 px mixed, 30 Schritte, je zweimal): ohne Gradient Checkpointing
  **2,32 statt 3,38 s/Schritt (−31 %)**, VRAM-Spitze 27,9 statt 16,3 GB (von 32 GB). Loss-Verlauf und gelernte LoRA
  **bitgleich** (Checkpointing rechnet nur neu, ändert nichts). **Seit 05.12.2026 Standard** (Archi): `train_pipeline_test.ps1
  -Checkpointing auto` schaltet es bei <= 512 px, Batch 1 und mixed/bf16 ab, sonst an (`an`/`aus` erzwingen). 1024 px nicht versucht: schon 512 px braucht ohne Checkpointing ~11,6 GB mehr,
  bei vierfacher Tokenzahl reichen 32 GB nicht. 8a (Text-Kürzung im Training) entfällt mit Ansatz 5. Details
  MESSWERTE 8.
- *Ansatz 11* (05.12.2026, int8-Basis im Training, `scripts\w8a8_training.py`, Schalter
  `train_pipeline_test.ps1 -W8A8 vor|voll`, Standard aus): `vor` (vorwärts int8, Eingangsgradient fp16) 512 px
  −22 %, 1024 px −18 %; `voll` (auch der Eingangsgradient int8) −31 % bzw. −25 % je Schritt, dazu weniger VRAM
  (Block-Gewichte fp16). Loss-Verlauf gleich (±0,002). Gelernte LoRA-Änderung 0,56–0,59 rel. von der ohne int8,
  bei 0,44 für eine harmlose Rechenabweichung (ohne Flash) und 1,39 für einen anderen Seed. Bilder mit den
  30-Schritte-LoRAs (4 Prompts, 1024 px hd): keine Entstellung, `vor`/`voll` 18,8/20,6 dB zur LoRA ohne int8, so nah
  wie der harmlose Vergleichslauf (18,1). **300 Schritte (Freigabe Archi): keine Drift** – ΔW 0,46 zur LoRA ohne
  int8 (fp32-Rechnung 0,54, anderer Seed 1,08), Loss gleich, Bilder `vor`/`voll` 17,4/19,5 dB (fp32 18,2), gleicher
  Stil, keine Entstellung. Details MESSWERTE 8.

---

## 0. Grundlage: Wohin geht die Zeit heute?

### 0.1 Befund zur Referenz-LoRA (aus `api\state.json`, nur der Dateikopf gelesen)

Die LoRAs der Messreihen (v4ext2-Endstand, z35) liegen im **PEFT-Format**.

- **Rank 128**, 60 Paare. Ziele sind in den Double-Blocks `to_q`, `to_k`, `to_v` und `to_out.0`, in den
  Single-Blocks `to_qkv_mlp_proj` und `to_out`.
- Das entspricht dem „Minimal-Attention“-Preset des Dokuments, erweitert um den Single-Ausgang.
- Die Double-Stream-MLPs und der Textstrom sind nicht abgedeckt.
- `lora_formate.zuordnen` bildet `to_q`/`to_k`/`to_v` als **drei Drittel** von `img_attn.qkv` ab. Jedes Drittel
  läuft über ein eigenes `torch.cat` im Hook.

### 0.2 Kosten der ungemergten LoRA (abgeleitet, noch nicht isoliert gemessen)

Grundlage sind zwei Läufe aus MESSWERTE 4.5 mit gleicher Tokenzahl (S = 4608, 1024 px), einmal mit und einmal ohne
LoRA:

| Stufe | Lauf-Sheets mit LoRA (20 Schritte) | Pavillon ohne LoRA (50 Schritte) | Differenz je Schritt |
|---|---|---|---|
| v7 ohne (hd) | 111,8 s → 5,59 s/Schritt | 260 s → 5,20 s/Schritt | **0,39 s (≈ 7 %)** |
| v7 voll | 64,7 s → 3,24 s/Schritt | 141 s → 2,82 s/Schritt | **0,41 s (≈ 13 %)** |

Die LoRA kostet also in beiden Modi gleich viel, rund **0,2 s je DiT-Durchlauf** und **~8 s je Bild** bei 1024 px
mit 20 Schritten und CFG. Rechnerisch sind es nur 1,22 TFLOP je Durchlauf (3,5 % von 34,8 TFLOP). Die Wandzeit
ist höher, weil der Hook die volle Ausgabe mehrfach durch den Speicher schiebt: `d` schreiben, `out + d`, die
Multiplikation mit `skala` und die `torch.cat` für die qkv-Drittel. Die schmalen GEMMs mit r = 128 kommen dazu.
Genau das beschreibt das Dokument unter „Einfluss des LoRA-Ranks auf die Inferenz: Merged vs. Unmerged“
(+10–25 % bei Rank 128 an verwandten DiTs). Unser Wert liegt bei +7–13 %.

### 0.3 Zeitbudget je Durchlauf (Rechnung aus MESSWERTE 2 und 4, nicht profiliert)

| 1024 px (S = 4608) | hd (2,80 s/Durchlauf) | superspeed = v7 voll (1,65 s/Durchlauf) |
|---|---|---|
| Attention (25 × Kernel, v7 bzw. v7-Turbo) | 0,49 s (**18 %**) | 0,41 s (**25 %**) |
| Linear (fp16 bzw. int8 inkl. Quant/Dequant) | ~1,9 s (~68 %) | ~0,78 s (~47 %) |
| LoRA-Hook (Rank 128) | ~0,2 s (~7 %) | ~0,2 s (~12 %) |
| Rest (Normen, Modulation, RoPE, SwiGLU, cat, Gate in fp32, Residual) | ~0,2 s | ~0,25 s (~15 %) |

Die Werte für superspeed stammen aus den v7-voll-Läufen in MESSWERTE 4.5, also schon ohne SmoothQuant. Sie
entsprechen damit dem neuen Stand.

Bei 2048 px (S = 16896) braucht die Attention 25 × 204–253 ms. Das sind **~55 % der Durchlaufzeit** in
superspeed (375 s je Bild ohne SmoothQuant) und ~43 % in hd. Die „≈ 48 %“ aus MESSWERTE 7 stammen vom
Aktions-Sheet mit dem alten Kernel. Mit v7 liegt das Aktions-Sheet bei ~39 %, die Lauf-Sheets bei 1024 px bei
18–25 %.

**Folgerung:** Bei 1024 px sind LoRA-Hook und „Rest“ zusammen mit ~27 % (superspeed) inzwischen ein größerer Hebel
als die Attention. Ab 1536 px dominiert wieder die Attention.

---

## 1. Rangliste nach Nutzen / Aufwand

| Nr. | Ansatz | Status bei uns | Bildzeit (1024 px, 20 Schritte) | Gold-Abstand | Aufwand | Risiko |
|---|---|---|---|---|---|---|
| 1 | LoRA-Hook verschlanken (addmm in die Ausgabe, Skala in B, qkv-Drittel und mehrere LoRAs bündeln) | neu | −3 bis −7 % | praktisch gleich | S | gering |
| 4 | LoRA in die Gewichte mergen (fp16 für hd, int8-Neuquantisierung für W8A8) | neu (Worker rechnet bewusst ungemergt) | −7 % (hd) bis −13 % (superspeed) | hd gleich, W8A8 offen | M | mittel bei int8 |
| 5 | Text-Padding (512 Token) auf die echte Länge kürzen | neu (Hinweis Issue #59 im Dokument) | −10 bis −14 %, Training 512 px bis −30 % | offen, evtl. groß | S (Versuch) | hoch |
| 7 | Elementweise Schichtfusion (Norm+Modulation+Quant, SwiGLU+cat+Quant, Gate+Residual im Dequant, QK-Norm+RoPE) | neu | −3 bis −5 % | praktisch gleich | M–L | gering–mittel |
| 8 | Training: Gradient Checkpointing bei 512 px aus, Text-Kürzung | neu | Trainingszeit −20 bis −45 % | – | S | mittel (LoRA-Qualität) |
| 9 | Referenz-Token einmal rechnen (K/V-Cache über Schritte) | neu, nicht im Dokument | Aktions-Sheet −30 bis −40 % | Näherung, offen | L | hoch |
| 11 | int8-Basis im Training (W8A8 vorwärts und für den Eingangsgradienten) | neu | Training −25 bis −35 % | – | L | hoch |
| – | Kleinkram: Modulation je Zeitschritt cachen, fp32-Nicht-Block-Gewichte in fp16, CFG als Batch 2 | neu | je < 1–3 % | gleich | S | gering |

Die Nummern 2, 3, 6 und 10 fehlen absichtlich: Archi hat diese Ansätze am 05.12.2026 gestrichen (Abschnitt 2a).
Überholt oder bei uns nicht anwendbar sind VAE-Tiling, FP32-VAE-Falle, SDPA/Attention-Slicing,
FP8/NVFP4/GGUF, torch.compile/Hotswap, FlashAttention-3 und Rank 256 (Abschnitt 3).

---

## 2. Die Ansätze im Einzelnen

### 1 · LoRA-Hook verschlanken (LoRA-Projektionen fusionieren)

- **Was / wo im Dokument:** Teil „Einfluss des LoRA-Ranks auf die Inferenz: Merged vs. Unmerged“: Im ungemergten
  Betrieb kosten die 160–200 kleinen Zusatz-GEMMs und das Hin- und Herschieben der Zwischenwerte mehr als die
  FLOPs. Dazu das „BFL/AI-Toolkit Fused (80 Targets)“-Preset in der Tabelle „Exakte Parameter- und
  Dateigrößenskalierung“: fusionierte Ziele statt getrennter q/k/v-Adapter.
- **Status:** neu. `LoraSchalter._hook` rechnet heute so:
  - `d = F.linear(F.linear(x, A), B)`,
  - danach `d * skala`, wenn die Skala ≠ 1 ist,
  - danach `out + d` oder, bei Dritteln, `torch.cat` über die ganze Ausgabe.

  Bei der PEFT-LoRA sind das je Double-Block drei `cat` über `img_attn.qkv` (N×9216). In jedem Single-Block wird
  die Ausgabe von `linear1` (N×27648, 255 MB fp16 bei 1024 px) mehrfach geschrieben und gelesen.
- **Umbau:**
  1. Skala beim Laden in B einrechnen (`setze`/`_lade`).
  2. Statt `d` zu erzeugen: `out2d[:, a:b].addmm_(xa, B.T)`. Das ist ein GEMM mit β = 1 direkt in die Ausgabe
     bzw. ihr Spalten-Teilstück, ohne `cat` und ohne Zwischentensor.
  3. Die A-Matrizen der drei qkv-Drittel zu einer [3r × 3072]-Matrix stapeln: ein GEMM für `xa`, danach drei
     `addmm_` (oder ein `addmm_` mit blockdiagonalem B).
  4. Mehrere gleichzeitig aktive LoRAs zu einem Paar mit Rank Σr zusammenfassen (A untereinander, B nebeneinander,
     Gewichte in B).

  Optional (1b) für hd: A als zusätzliche Zeilen an das Basisgewicht hängen. Ein GEMM liefert dann `y` und `xa`
  zusammen, `x` wird nur einmal gelesen.
- **Wirkung:**
  - *Bildzeit:* Die Speicherwege des Hooks schrumpfen auf etwa die Hälfte. Erwartet sind 0,15–0,25 s je Schritt,
    also −3 bis −4 % (hd) bzw. −5 bis −7 % (speed/superspeed) bei 1024 px. Bei 2048 px skaliert der LoRA-Anteil
    linear mit den Token, die Attention quadratisch, daher dort ~−2 bis −3 %.
  - *Speicher:* gleich oder etwas weniger Spitzenbedarf, weil `d` und die `cat`-Kopien wegfallen.
  - *Gold:* Rechnung gleich bis auf eine fp16-Rundung weniger. Erwartet ist pixelnah zum heutigen Stand (> 40 dB)
    und unveränderter Abstand zu Gold.
  - *Training:* keine Wirkung (musubi rechnet die LoRA selbst).
- **Aufwand / Risiko:** S, etwa 40–60 Zeilen in `worker.py`. Gering. Zu prüfen ist, dass `addmm_` auf dem
  Spalten-View unter ZLUDA ohne interne Kopie läuft (Zeilenabstand = volle Breite).
- **Messen:**
  1. Grundmessung gegen den neuen Stand (speed/superspeed ohne SmoothQuant): dieselben Prompts mit und ohne LoRA
     in hd, speed und superspeed, damit die geschätzten 0,4 s/Schritt direkt belegt sind.
  2. Nach dem Umbau `api\test_turbo_stufen.py` laufen lassen (Zeit, Spitze) und PSNR gegen den alten Hook sowie
     gegen Gold mit `test_referenz.py`/`test_referenz_auswerten.py` auf den drei Lauf-Sheets bei 1024 und 1664 px.
  3. Zusätzlich ein Fall mit zwei LoRAs gleichzeitig.

### 4 · LoRA in die Gewichte mergen

- **Was / wo:** „Einfluss des LoRA-Ranks auf die Inferenz: Merged vs. Unmerged“. Gemergt kostet die LoRA 0 %
  Zeit und 0 Byte. Bei quantisierten Basen (INT8/FP8/GGUF) verschlechtert Mergen die Abweichung laut zitierter
  Messung auf mehr als das Doppelte. Moderne Loader mergen dort deshalb nicht.
- **Status:** neu. Der Worker rechnet bewusst ungemergt („schneller Wechsel, keine Rundungsdrift“, Kopf von
  `worker.py`). Die Server-Auftragswahl bevorzugt schon Aufträge, deren LoRAs im Cache liegen (`_waehle_task`).
  Ein Merge je LoRA-Satz würde also selten neu gerechnet.
- **Umbau:**
  - (a) **hd/fp16:** Je Block-Linear `W16 = fp16(W_orig + Σ s·B·A)`, gerechnet in fp32.
  - (b) **W8A8-Stufen:** `_w8/_sw` aus `W_orig + ΔW` neu quantisieren. Seit SmoothQuant standardmäßig aus ist,
    gibt es nur diesen einen int8-Satz. Ein geglätteter Satz müsste nur noch mit Config `"smoothquant"` mitgezogen
    werden.
  - Originale: Die Block-Gewichte stehen in bf16 in der DiT-Datei und lassen sich exakt wiederherstellen (bf16 →
    fp32/fp16 verlustfrei). Zurücksetzen heißt also nachladen oder eine CPU-Kopie halten (7,2 GB je Worker).
  - Ein Wechsel kostet geschätzt 2–5 s: Merge in fp32, Upload und Neuquantisierung. Einen int8-Satz aus den
    fp16-Gewichten neu anzulegen dauerte im Tausch-Test 0,6–0,7 s (MESSWERTE 4.5).
  - Die Stufe quality braucht beide Sätze gemergt.
- **Wirkung:**
  - *Bildzeit:* −0,4 s/Schritt, also **−7 % (hd), −12 bis −13 % (speed/superspeed)** bei 1024 px und ~−8 % bei
    2048 px. Nach Ansatz 1 bleibt der Restgewinn kleiner, etwa die Hälfte davon.
  - *Speicher:* −0,27 GB je gecachter Rank-128-LoRA auf der Karte.
  - *Gold:* Bei hd ist es eine einzige fp16-Rundung von W+ΔW statt getrennter Rundungen, erwartet ist kein
    messbarer Unterschied (hd heute 41–45 dB, MESSWERTE 4.7). Bei W8A8 ist es offen: ΔW geht in die int8-Rundung je
    Ausgangskanal ein. Das Dokument warnt genau davor. Unsere W8A8-Stufen liegen ohne SmoothQuant bei 23–25 dB
    (Median über 20 Motive, 4.7), weil schon int8-Gewichte allein (W8A16) auf ~29 dB führen. Gemessen wird deshalb
    nicht nur der Abstand zu Gold, sondern auch, ob dasselbe Bild entsteht: v7 ohne SmoothQuant zeigt heute fast
    immer dasselbe Bild wie Gold, das soll der Merge nicht verlieren.
- **Aufwand / Risiko:** M. Gering bei hd, mittel bei int8 (Qualität). Zusätzlich muss eine Zustandsverwaltung
  sicherstellen, dass nie ein falscher Satz gemergt bleibt (Abbruch, OOM-Notfallweg, DiT-Wechsel).
- **Messen:**
  1. Pixel- und PSNR-Vergleich gemergt gegen ungemergt je Stufe, dazu Gold-Abstand. Als Satz die Sheets mit
     v4ext2-LoRA aus `sqgross` (10 Motive, 1024 px mit mehreren Seeds, 1664 px), damit der Vergleich so belastbar
     ist wie in 4.7.
  2. Bildbogen auf LoRA-Merkmale prüfen: Erhält int8-gemergt das Raster und den Stil?
  3. Wechselzeit LoRA A → B → A messen und prüfen, dass A danach pixelgleich ist.

### 5 · Text-Padding kürzen (512 → echte Länge)

- **Was / wo:**
  - „Architektonische Besonderheiten …“, zweiter Punkt: Qwen3-Zustände werden auf 512 Token gepaddet, die
    Pipeline gibt keine Padding-Maske weiter (Issue #59), alle 512 Positionen nehmen an jeder Attention teil.
  - „Auflösungsskalierung“: N_tot = N_img + 512, konstant je Schritt.
- **Status:** neu. musubi paddet auf `MAX_LENGTH = 512` (`flux2_utils`). Der Worker übernimmt das für Prompt und
  Negativ-Prompt "". Auch die gecachten Text-Embeddings im Training haben 512 Token.
- **Umbau:** Nur echte Token behalten. Dabei die Original-Positionen in `ctx_ids` (l-Koordinate) behalten, damit
  RoPE gleich bleibt (Padding links/rechts beachten). Keine Maske nötig.
- **Wirkung:**
  - *Bildzeit:* Bei 1024 px fallen ~410 von 4608 Token weg (Lauf-Sheet-Prompt ~100 Token, "" ~10). Linear −9 %,
    Attention −17 %, zusammen **~−10 bis −11 %** (hd und superspeed). Aktions-Sheet ~−6 %, 2048 px ~−4 %.
  - *Training:* Bei 512 px (N 1536 → ~1124) **~−28 bis −30 % je Schritt**, bei 1024 px ~−10 %.
  - *Speicher:* Aktivierungen −10 %.
  - *Gold:* Das Modell sieht etwas anderes als im Pretraining. Die Pad-Token wirken wahrscheinlich als
    Attention-Senke bzw. Register. Erwartet ist eine Verschiebung von Komposition oder Details, möglicherweise stark.
- **Aufwand / Risiko:** S für einen Versuch, ein Schalter im Worker. Hohes Qualitätsrisiko.
- **Messen:** Erst nur Inferenz, wie in 4.4: Gold mit 512 gegen Gold mit gekürztem Text (beide fp32). So ist der
  Modelleffekt von der Quantisierung getrennt. Danach hd und superspeed gekürzt. Nur wenn Gold-gekürzt gegen Gold
  ≥ 35 dB und das Layout gleich ist, einen Trainingsversuch erwägen (LoRA mit gekürzten Embeddings, 30 Schritte
  wie vorgegeben).

### 7 · Elementweise Schichtfusion („torch.compile von Hand“)

- **Was / wo:** Die Entscheidungsmatrix und der Hotswap-Absatz nennen torch.compile (Fusion) als großen Hebel
  (> 2× auf FLUX.1 mit Hotswap). Unter ZLUDA ohne Triton geht das nicht, die Fusion wäre von Hand zu schreiben. Die
  Architekturdaten liefert „Architektonische Besonderheiten“: keine Bias-Terme, geteilte Modulation, fusionierte
  `linear1` 3072 → 27648 und `linear2` 12288 → 3072.
- **Status:** neu. musubi rechnet pro Block viele Einzel-Kernels:
  - RMSNorm in fp32 (4–5 Kernels), Modulation,
  - `rearrange`-Kopien, QK-Norm, RoPE in fp32 (`apply_rope` mit `.float()`), Transpose,
  - SwiGLU, `torch.cat((attn, mlp))`,
  - `_ft_gp` (`gate.float() * out.float()`) und die Residual-Addition.

  Der Rest-Anteil liegt geschätzt bei ~13–15 % je Durchlauf (0.3), nicht profiliert.
- **Kandidaten** (je ein hipRTC-Kernel über die vorhandene `_fa.compila`-Infrastruktur):
  1. RMSNorm + Modulation + int8-Quant der Linear-Eingänge, plus fp16-Kopie für die LoRA.
  2. SwiGLU + `cat` + int8-Quant vor `linear2`/`mlp.2`.
  3. Gate × Ausgabe + Residual direkt im `w8_dequant`-Epilog (fp32-Residual in-place).
  4. QK-Norm + RoPE + Layout für den Flash-Kernel; im Turbo-Modus mit der int8-Quantisierung von Q/K.
- **Wirkung:** Grob 60–80 ms je Durchlauf, also **−3 bis −5 %** (superspeed) bzw. −2 bis −3 % (hd) bei 1024 px.
  Speicher: weniger Zwischentensoren. Gold: alles in fp32 gerechnet, erwartet gleich oder minimal besser, aber
  nicht pixelgleich. Training nur, wenn die Kernel auch Rückwärts bekommen (nicht vorgesehen).
- **Aufwand / Risiko:** M–L, vier Kernel plus Patch in `flux2_models.py` (lokale Erweiterung, `third_party\`
  bleibt unberührt). Gering bis mittel.
- **Messen:** Zuerst `scripts\profil_schritt.py` mit superspeed (ohne SmoothQuant) bei 1024 und 2048 px, um den
  Rest-Anteil wirklich zu messen (MESSWERTE 7 ist vom 29.11. mit Flash „alt“). Danach jeden Kernel einzeln gegen die
  PyTorch-Rechnung (max. Fehler), dann `test_turbo_stufen.py` und Gold-PSNR.

### 8 · Training: Gradient Checkpointing bei 512 px aus, Text-Kürzung

Das Auflösungs-Curriculum (früher Teilpunkt b) hat Archi am 05.12.2026 gestrichen.

- **Was / wo:**
  - „Trainings-VRAM nach Auflösung gegenüber LoRA-Rank“: Die Auflösung dominiert den Speicher, der Rank kaum. Bei
    512 px bleibt daher Platz, um das Gradient Checkpointing abzuschalten.
  - Parametertabelle: Der Rank kostet im Training nur Adapter- und Optimizer-Speicher (+0,2–1,8 GiB).
  - „Optimierungsdynamik“: r = 32 / α = 32 als Start, α = r/2 ab 64, rsLoRA bei großen Rängen.
- **Status:** `train_pipeline_test.ps1` nutzt `lora_flux_2` mit dim 16 und α 16 auf allen Linears der Double- und
  Single-Blöcke. Das sind fusionierte BFL-Ziele, also schon das günstige „80-Targets“-Layout. Eingeschaltet sind
  Gradient Checkpointing, `adamw` (ohne 8 Bit, bitsandbytes läuft nicht) und gecachte Latents und Text-Embeddings.
  Gemessen: 512 px bf16 8,27 s/Schritt, 1024 px mixed 12,2 s/Schritt bei 18,7 GB. Die Produktions-LoRAs
  (Rank 128) entstehen auf der RTX (Unsloth), nicht hier.
- **Teilpunkte:**
  - (a) **Text-Kürzung** wie Ansatz 5: bei 512 px ~−30 % je Schritt, nur wenn Ansatz 5 qualitativ besteht.
  - (b) **Gradient Checkpointing bei 512 px aus:** Bei 8,6–16,6 GB Spitze ist Platz, der Forward wird nicht doppelt
    gerechnet. Erwartet ~−20 bis −25 % je Schritt. Bei 1024 px reicht der Speicher vermutlich nicht.
    **Gemessen 05.12.2026:** −31 % (2,32 statt 3,38 s/Schritt), 27,9 GB Spitze, LoRA bitgleich (MESSWERTE 8).
  - (c) **Rank:** Für die Trainingszeit egal. Für die Inferenz zählt der Rank nur ungemergt (Ansatz 1/4).
    Empfehlung aus dem Dokument für neue LoRAs: r = 32 (α = 32), Rank 128 nur bei Textur-/Kornstil, dann α = 64.
- **Aufwand / Risiko:** (b) ist S, (a) hängt an Ansatz 5. Risiko mittel: Die LoRA-Qualität muss mit
  Bildern belegt werden, Loss allein reicht nicht (BFL-Hinweis im Dokument).
- **Messen:** Pipeline-Test mit höchstens 30 Schritten (Vorgabe): Zeit je Schritt, VRAM-Spitze und Loss-Verlauf
  für (b), mit und ohne Checkpointing. Für die Qualität braucht es einen längeren Lauf, dessen Länge der Nutzer
  freigeben muss.

### 9 · Referenz-Token nur einmal rechnen (K/V-Cache)

- **Was / wo:** nicht im Dokument. Abgeleitet aus dem „Multi-Reference-Multiplikator“: Referenz-Token laufen in
  jedem Schritt durch alle 25 Blöcke, obwohl sich das Referenzbild nicht ändert.
- **Status:** neu. Im Worker werden die Referenz-Token je Schritt und je CFG-Durchlauf voll mitgerechnet.
- **Idee:** K/V der Referenz-Token je Block aus dem ersten Schritt (oder alle k Schritte) behalten. In den übrigen
  Schritten nur Bild- und Text-Token als Queries rechnen und die Referenz-Linears überspringen. Das ist eine
  Näherung: Die Referenz-Token hängen über Modulation (t) und Joint-Attention vom Schritt ab.
- **Wirkung:**
  - *Bildzeit:* Aktions-Sheet (8704 Token, davon 4096 Referenz) Linear −47 %, Attention −47 %, zusammen **~−30 bis
    −40 %** (heute v7 voll 142 s).
  - *Speicher:* +~2,5 GB Cache (K/V × 25 Blöcke × cond/uncond).
  - *Gold:* offen, vermutlich spürbar.
- **Aufwand / Risiko:** L (Eingriff in `Flux2.forward` und die Blöcke). Hohes Risiko.
- **Messen:** Aktions-Sheets gegen Gold mit Cache-Intervall 1 (= exakt), 4 und 20 Schritten. Grob-PSNR und Bogen.

### 11 · int8-Basis im Training

- **Was / wo:** Entscheidungsmatrix, Zeile 8–12 GB: „FP8/INT8-Basis“ im Training, dort aus Speichergründen. Bei uns
  ginge es um Tempo, weil int8 auf gfx906 ~2× fp16 liefert (MESSWERTE 1).
- **Status:** neu. `w8a8` greift nur ohne Gradienten (`not torch.is_grad_enabled()`).
- **Umbau:** eine autograd-Funktion. Vorwärts W8A8, rückwärts der Eingangsgradient `dY·W` ebenfalls int8 mit
  Quantisierung je Token. Die Basisgewichte bekommen keinen Gewichtsgradienten (eingefroren), die LoRA bleibt
  fp16/fp32.
- **Wirkung:** Linear-Anteil (vorwärts, Neuberechnung durch Checkpointing, Eingangsgradient) etwa halbiert,
  geschätzt **−25 bis −35 %** je Trainingsschritt. Die Qualität der gelernten LoRA ist offen: int8-Rauschen in den
  Gradienten, W8A16 allein liegt schon bei ~29 dB.
- **Aufwand / Risiko:** L. Hohes Risiko.
- **Messen:** 30-Schritte-Pipeline-Test (Zeit, Loss-Verlauf gegen mixed, LoRA-Norm wie in README „Gemischte
  Präzision“), danach ein längerer Lauf nur mit Freigabe.

### Kleinkram (je < 1–3 %)

- **Modulation je Zeitschritt cachen** („geteilte Modulationsschichten“ im Dokument):
  - `double_stream_modulation_img/txt` und `single_stream_modulation` hängen nur von t ab, sind also für cond und
    uncond gleich.
  - Die Gewichte (141 M Parameter) liegen in fp32 und werden unter Autocast je Aufruf nach fp16 gewandelt, denn
    ohne `requires_grad` gibt es keinen Autocast-Cache.
  - Kosten ~1–2 ms je Durchlauf, Gewinn < 0,2 %. Nur nebenbei mitnehmen, z. B. die Nicht-Block-Gewichte in fp16
    ablegen.
- **CFG als Batch 2** (nicht im Dokument): cond und uncond in einem Durchlauf. GEMMs mit M = 4608 sind auf rocBLAS
  schon ausgelastet. Gewinn vor allem bei den Text-GEMMs (M = 512) und den Hook-Starts, geschätzt 1–3 %.
  Aktivierungsspeicher etwa doppelt. Nicht pixelgleich (andere GEMM-Kacheln möglich). Erst nach 1/4 prüfen.
- **Geprüft und verworfen: Gewichte in fp32-Register hochcasten, um Bandbreite zu sparen** (Idee des Nutzers,
  04.12.2026):
  - *Bandbreite:* Die Bandbreite hängt allein am Speicherformat. Ein fp16-Gewicht kostet beim Laden 2 Byte, egal
    ob es danach im Register zu fp32 erweitert wird. Sparen lässt sich nur mit einem schmaleren Speicherformat, und
    das ist schon umgesetzt: fp16-Gewichte (hd) bzw. int8 (W8A8).
  - *Register:* Die VGPRs von gfx906 sind 32 Bit breit und werden schon voll genutzt: 2 × fp16 gepackt
    (`v_dot2_f32_f16`, `v_pk_fma_f16`, 21,8 TF) bzw. 4 × int8 (`sdot4`, 43,5 TOPS). Gerechnet wird mit
    fp32-Akkumulator. Hochcasten hieße fp32-FMA mit 10,9 TF, also halbe Rechenrate, und doppelt so viele VGPRs je
    Kachel (v7 liegt mit 124 VGPR schon an der Grenze).
  - *Gewichte als Engpass:* Die großen GEMMs sind rechen-, nicht gewichtsgebunden. `linear1` hat bei 1024 px
    ~783 GFLOP auf 85–170 MB Gewicht. Der ganze DiT liest je Durchlauf einmal 3,9 GB (int8) bzw. 7,7 GB (fp16)
    Gewichte, das sind ~4–8 ms von 1,65–2,8 s (< 0,5 %). rocBLAS erreicht schon 80–91 % der Spitze (MESSWERTE 1).
  - *Wo der Grundsatz greift* („schmal im Speicher, breit im Register“): bei den bandbreitengebundenen
    Aktivierungen, nicht bei den Gewichten. In `flux2_models.py` werden heute fp32-Kopien im Speicher angelegt:
    `_ft_gp` (`gate.float() * out.float()`), RMSNorm (`x.float()`) und `apply_rope` (`xq/xk.float()`). Genau diese
    fp32-Zwischentensoren würden die Kernel aus Ansatz 7 vermeiden: fp16/int8 laden, im Register fp32 rechnen,
    schmal speichern. Der Residual-Strom selbst muss fp32 bleiben (Werte bis ~86.600 > fp16-Maximum).
  - *Einziger gewichtsgebundener Teil:* die Modulations-, `txt_in`- und `img_in`-GEMVs mit fp32-Gewichten, die je
    Aufruf nach fp16 gewandelt werden. Fällt unter „Modulation je Zeitschritt cachen“ oben, < 0,2 %.
- **QKV-/MLP-Projektionen fusionieren** (wie im Dokument gefragt): Das ist durch die BFL-Struktur schon erledigt.
  Double-Blöcke haben `qkv` fusioniert, Single-Blöcke `linear1` = qkv+MLP-Eingang und `linear2` = Attention-Ausgang
  + MLP-Ausgang. Bild- und Textstrom haben verschiedene Gewichte und lassen sich nicht in ein GEMM legen. Für die
  LoRA-Seite siehe Ansatz 1.

---

## 2a. Gestrichen (Entscheidung Archi, 05.12.2026)

Diese Ansätze werden nicht weiter verfolgt. Die Herleitung steht in der Fassung vom 04.12.2026 (Commit `fa23577`).

| Nr. | Ansatz | Kurz, was es gewesen wäre |
|---|---|---|
| 2 | Referenzbild auf 1024² begrenzen (diffusers `max_area`) | heute bis 2024² bei einem Referenzbild. Nur große Referenzen wären billiger geworden (bis −60 %) |
| 3 | Distilled-Modell mit 4 Schritten als Schnellstufe | ~−85 bis −90 % Bildzeit, eigenes Gold und LoRA-Übertrag nötig |
| 6 | SmoothQuant-Division verschmelzen oder einfalten | hat sich erledigt: SmoothQuant ist seit `e8314b6` standardmäßig aus (MESSWERTE 4.7: Median −0,5 bis −1 dB, wirkt wie ein anderer Seed). Damit fallen Division, 3,4-GB-Satz und 2048-px-Einbruch weg |
| 8 (alt b) | Auflösungs-Curriculum im Training (512 → 1024 px) | ~−45 bis −50 % Trainingszeit, Qualität offen |
| 10 | 1 MP + Upscale/gekacheltes Refine bzw. DyPE statt nativ 2048 px | 2048 px ~−50 %, anderes Verfahren, Upscale-Modell nötig |

---

## 3. Überholt oder nicht anwendbar

| Ratschlag im Dokument | Abschnitt | Stand bei uns |
|---|---|---|
| VAE-Tiling bei 1536–2048 px | „FP32-VAE-Falle …“, Entscheidungsmatrix | **überholt:** `vae_schnell.py` mit fp16 und Shift-Faltung dekodiert 2048 px am Stück (5,4–7,0 s, 8 GB). Der Speichertreiber war der im2col-Workspace (MESSWERTE 3). Kacheln nur als Notfallweg |
| VAE in FP32 als OOM-Ursache | dto. | **erledigt:** VAE fp16 Standard, 60–75 dB zu fp32, Rückfall auf fp32 bei NaN |
| SDPA/FlashAttention, Attention-Slicing ab 1664 px | dto. | **erledigt:** eigene gfx906-Kernel v6/v7 plus int8-Q·Kᵀ |
| FP8 / NVFP4 / GGUF-Basis | „Auflösung widersprüchlicher VRAM-Angaben“, Matrix | **nicht anwendbar** (gfx906 ohne FP8). int4/W4A4 gemessen und verworfen, W8A8 ist unser Gegenstück |
| torch.compile, `enable_lora_hotswap(target_rank)` | Merged vs. Unmerged, Matrix | **nicht anwendbar** unter ZLUDA. Hook-Wechsel ist schon sofort. Ersatz: Ansatz 1 und 7 |
| FlashAttention-3 (H100) | Matrix | nicht anwendbar |
| CPU-Offloading des Text-Encoders | VRAM-Angaben | **teilweise vorhanden:** Notfallweg bei OOM (`erzeuge_mit_reserve`, Decode). Dauerhaft auslagern bringt nur Speicher, kein Tempo |
| Timestep-Shift `compute_empirical_mu` (Grenze 4300 Token) | Auflösungsskalierung | **identisch** in `flux2_utils.get_schedule` |
| DOP (Differential Output Preservation) | Optimierungsdynamik | kostet drei Vorwärtsläufe je Schritt. Ein Qualitätswerkzeug, kein Tempo-Hebel |
| Rank 256 / Full Fine-Tuning | Rank 256, Alternativen | für unsere Datensätze nicht sinnvoll. Kein Tempo-Hebel |
| AdamW8bit | Parametertabelle, Matrix | **nicht möglich:** bitsandbytes läuft nicht unter ZLUDA (README) |
| INT8-Basis mit Glättung (SmoothQuant) | – (unsere Ergänzung) | **verworfen:** 180 Fälle gegen Gold, kein Gewinn (MESSWERTE 4.7). Seit 05.12.2026 standardmäßig aus |

---

## 4. Vorgeschlagene Reihenfolge (ab Archis Freigabe für die GPU-Läufe)

1. **Grundmessung** gegen den neuen Stand (main `e8314b6`, SmoothQuant aus), ohne Umbau, ~1 h je Karte:
   - LoRA an/aus bei hd, speed und superspeed für 1024 und 2048 px,
   - `profil_schritt.py` mit superspeed bei 1024 und 2048 px.

   Danach ersetzen echte Werte die Schätzungen aus 0.2 und 0.3.
2. **Ansatz 1** (Hook verschlanken) umsetzen und gegen Gold und gegen den alten Hook messen.
3. **Ansatz 4a** (hd-Merge), danach Versuch **4b** (int8-Merge, nur der normale int8-Satz) mit Bildprüfung.
4. **Ansatz 5** als reiner Gold-Versuch (fp32, mit und ohne Kürzung). Nur bei Erfolg weiter Richtung 8a.
5. **Ansatz 7** nach dem Profil, Kernel für Kernel.
6. Trainingspunkt **8b** (Gradient Checkpointing bei 512 px aus) im 30-Schritte-Pipeline-Test.
7. **9 und 11** nur nach eigener Entscheidung.

Messwerte jeweils in `MESSWERTE.md` mit Datum und Quelle eintragen (Abschnitte 4.4–4.7 bzw. neuer Abschnitt
„LoRA-Kosten“).
