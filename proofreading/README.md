# Proofreading & Hyphenation Benchmark (`proofreading/`)

- `inputs/` — 6 raw OCR test snippets:
  - `sa.md` — Sanskrit commentary (*Sarvārtha-siddhi*) with a `<details><summary>मूलम्</summary>` block that must remain verbatim (12-error checklist).
  - `kn_deva.md` — Kannada commentary in Devanāgarī with embedded Sanskrit & stray running headers (8-error checklist).
  - `ta_deva.md` — Tamil commentary in Devanāgarī with embedded Sanskrit ślokas (5 embedded-Sanskrit errors; Tamil phonology must not be rewritten).
  - `kn.md` — Kannada-script raw Drive OCR (*Haṃsasandeśa* `xi` + *Rahasyatrayasāra* ślokas; tests `Louie was.` → `ವೆಂಬುದೇ ಭಾವನೆ.`, `ಮಹಾವಿರ್ದ್ಯಾ` → `ಮಹಾವಿದ್ವಾನ್`, broken Sanskrit ślokas in Kannada script; 10-item checklist).
  - `te.md` — Telugu-script raw Drive OCR (*Pañcakālaprakāśa* preface + *Campū-Rāmāyaṇa* commentary; tests `అథచాస్యాద ర్శా౯` → `అథచాస్యాదర్శాన్`, `అస్మిక్` → `అస్మిన్`, `పుత్త్రియ౯` → `పుత్రీయన్`, `కారస్సక్` → `కారస్సన్`; 10-item checklist).
  - `kane.md` — Hard Kane *History of Dharmaśāstra* raw OCR (English + IAST + smudged Devanāgarī footnotes + BORI stamp garbage `Irof`, `diw. Bodo`, `ISO OZI`; 10-item checklist).
- `prompts/` — `Sanskrit_devanAgarI_markdown.md` (mirror of `sanskrit/content/lekhanam/proofreader/llm/prompt/Sanskrit_devanAgarI_markdown.md`).
- `outputs/` — raw outputs from Gemini 4 (Hydrogen & Neon), Muse Spark 1.3, and live Kaggle `Qwen3-14B` LoRA (`vishvasvasuki/qwen3-14b-sanskrit-proofreader-infer`).
- `run_eval.py`, `score_eval.py` — runner & checklist + `validate_proofread_markdown(..., strict_markers=True)` validator.

## Score

```bash
~/gitland/python_venv/bin/python proofreading/score_eval.py
```
