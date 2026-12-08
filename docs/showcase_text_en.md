# Sprechtext Showcase-Video (Englisch)

Stand 08.12.2026, für die Sprachausgabe. Etwa 170 Wörter, gesprochen ≈ 65–70 s.

**Renderzeit:**

- Jede weitere Sekunde Text kostet beim Avatar-Modell Renderzeit (je 3,2 s Video ein Abschnitt).
- Die echte Zeit je Abschnitt messe ich gerade; danach steht hier, was 70 s ungefähr kosten.

**Platzhalter:** `[X]` ersetze ich nach einem Probelauf gleicher Länge durch die tatsächliche Generierungszeit des
finalen Videos.

---

Hi! What you're watching right now isn't a recording. This video was generated from a single photo and an audio
track, on two AMD Instinct MI50-class cards.

That's a data-center GPU from 2018 that the AI world has pretty much written off. No tensor cores, no FP8, and on
Windows, none of the usual frameworks officially support it.

So I wrote my own kernels: a FlashAttention implementation tuned for the gfx906 chip, an attention mode that
computes the query-key products in eight-bit integers, matrix multiplications with eight-bit weights and activations,
and fused kernels that merge normalization, rotary embeddings and residual updates into single passes.

The results: image generation with FLUX.2 now runs about two and a half times faster. Video generation with Wan 2.2
is about four and a half times faster. A five-second clip in 720p now takes around twenty-six minutes on two cards.

And this video? It took about [X] minutes to generate, on the same two cards.

Not bad for hardware that was supposed to be obsolete.

---

**Hinweise zu den Zahlen (nicht sprechen):**

- **FLUX.2:** superspeed gegen den Ausgangsstand vom 24.11.2026 ergibt 2,5–2,6× (`docs\zusammenfassung_presets.md`).
- **Wan 2.2-TI2V-5B:**
  - 4,43× gilt für superspeed auf zwei Karten gegen den Ausgangsstand auf einer Karte (`docs\wan5b_messung.md`).
  - 5 s in 720p (121 Frames) dauern mit superspeed auf zwei Karten ≈ 26 min gesamt.
- **Karten:** Gemessen wurde auf MI60. Das ist derselbe gfx906-Chip wie bei der MI50, mit 32 GB statt 16 GB. Wenn das
  Video „MI60“ sagen soll, ersetze „MI50-class“.
- **Wortwahl:** „none of the usual frameworks officially support it“ bezieht sich auf ROCm/PyTorch unter Windows für
  gfx906. Unser Stack läuft über ZLUDA und HIP 5.7.
