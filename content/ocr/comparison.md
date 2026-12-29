+++
title = "Vision OCR model comparison"
+++

Benchmarks for **Sanskrit, Vedic-accented, mixed English+Indic, Tamil, Kannada, old Telugu (curled nakāra-pollu), and Kane *History of Dharmaśāstra*** scans, measured head-to-head on **15 hard pages** (test data below). Use this page to *choose* a model; for *how to run* each one (Kaggle kernels, `datalab_ocr`, Drive OCR, Gemini paragraph repair) see the `text-extraction-ocr` skill: [SKILL.md](https://github.com/sanskrit-coders/doc_curation/blob/master/doc_curation/llm/configurer/data/opencode/skills/text-extraction-ocr/SKILL.md).

- **CER** = character error rate after Unicode/whitespace normalisation (lower is better).
- **IAST** / **Svara** / **Pollu** = % of Roman-IAST diacritics / Vedic accent marks / archaic Telugu+Kannada curled nakāra-pollu (`౯`/`೯`-like `న్`/`ನ್`, e.g. `అథచాస్యాదర్శాన్`, `ಮಹಾವಿದ್ವಾನ್`) preserved.
- Script columns: **Pure Deva** (pure Devanāgarī + Hindi), **Mixed** (English + IAST + inline Devanāgarī), **Inline Deva** (Devanāgarī inside English prose), **Tamil**, **Kannada** (3 pp), **Telugu** (2 pp), **Kane** (3 hard *History of Dharmaśāstra* pages).
- **`s/pg`** = wall-clock seconds per page (`T4` GPU for open weights, API latency for paid).
- Numbers are our own measurements unless marked *vendor* / *Sarvam*; `-` means the model has not been run on that subset yet.
- Rows are ordered by usefulness (open weights) and by `All9` CER (paid, where the grid's row numbers are the ranks).

## Open-weights & self-hosted

Includes the Google Drive OCR baseline (`15/15` pages), our full **15-page Kaggle `2×T4` runs** (`indic_ocr_eval_open.jsonl` across `krutrim-ai-labs/Chitrapathak-2`, `datalab-to/surya-ocr-2.5`, `buddhist-nlp/mitra-sanskrit-ocr`, `zai-org/GLM-OCR`, and `bharatgen_ocr_eval.jsonl` across `bharatgenai/Patram1.5-7B` and `bharatgenai/patram-7b-instruct@patram1.2`), plus the 7-page `hf_eval` and `qwen3vl_eval` baselines.

<div class="spreadsheet" src="../open-weight-models.toml" fullHeightWithRowsPerScreen=9> </div>

- **`krutrim-ai-labs/Chitrapathak-2`** (`3B`, Qwen2.5-VL Indic SFT) is the **#1 measured open-weights OCR model across every single script** (`3.62%` All15, `2.67%` All7, `2.77%` All9, `0` loops, `109 s/pg` on T4): `2.34%` pure Devanāgarī, `2.17%` inline Devanāgarī, `2.86%` Tamil (beating even `tadeva-maNipravALa-ocr` on `sub_p087`), `2.96%` Kannada (3 pp), `7.94%` Telugu (2 pp), and `3.64%` Kane (all 3 pp incl. 2-col index `p1312` at `4.35%`, zero copyright blocks). Research-only license (Qwen2.5-VL); still drops svaras (`0%`) and misreads archaic Telugu `౯` nakāra-pollu (`అథచాస్యాదర్భాక్`).
- **`datalab-to/surya-ocr-2.5`** (`0.7B`, OpenRAIL-M) leads open-weights on **pure Devanāgarī (`2.09%`)** and clean Kannada (`2.04%` on `kn_hamsa_p030`), beating Drive OCR overall (`8.29%` vs `9.38%` All15, `0` loops) — **note** it emits `<|BlockLabel|><|x0|><|y0|><|x1|><|y1|>` special tokens that must be stripped before plain-text scoring, and it **regresses badly on inline Tamil (`100%` Tamil — turns Tamil lines on `sub_p087` into Devanāgarī gibberish)**; prefer **`surya-ocr-2`** (`3.44%` All7, `8.57%` Tamil) or **`Chitrapathak-2`** (`2.86%` Tamil) for Tamil/Maṇipravāḷa.
- **`buddhist-nlp/mitra-sanskrit-ocr`** (`0.7B`, `max_new_tokens=3072`) achieved the **best single-page pure Devanāgarī (`1.51%` on `charu_p011_pas`) and best open-weights `kn_hamsa_p030` (`1.24%`)**, plus strong `sub_p082` (`1.71%`), `sub_p086` (`2.29%`), and `kane_v4_p058` (`3.03%`) — **but still enters a repeat loop on `sub_p088_vedic` (`129.8%`) and truncates 2-col `kane_v2p2_p1312` (`51.2%`)**, dragging All15 to `19.06%`. Best restricted to clean pure Sanskrit/IAST pages with loop guards.
- **`datalab-to/chandra-ocr-2`** (`5.3B`) remains #1 open-weights for **Roman IAST (`85%` recall)** + Devanāgarī + layout — needs `chandra-ocr`/`vllm` or bbox dedup to avoid wrap-around duplication.
- **`tadeva-maNipravALa-ocr`** (CPU, `~5 s/page`) remains the best zero-GPU bulk pipeline for intra-word Devanāgarī↔Tamil Maṇipravāḷa (`0.37%` CER on *Lakṣmy-upāyatva-dīpa*, `0.112` block CER / `0.67%` diplomatic CER on *Rahasya-traya-sāra* Vol. 1, `7.62%` on `sub_p087`).
- **`MuseMesh/sansar-ocr-2b`** (`2.2B`, `~115–130 s/pg` on T4): `2.61%` CER on Charudev pure Devanāgarī Sanskrit+Hindi (`1.05%` median letter CER on 54 Archive.org pages) — **pure printed Devanāgarī only** (`270%` CER on mixed/IAST/Tamil; frequently drops running heads, page numbers, footnotes, and svaras).
- **`Qwen3-VL`** is for English + IAST diacritics (`82–92%` recall) and footnote/layout QA — never quantize below `Q4_K_M` on Indic scans.
- **`bharatgenai/Patram1.5-7B` & `patram-7b-instruct@patram1.2`** (`7.8B`/`7B`, Apache-2.0, `2×T4`): `Patram1.5-7B` achieves **`91%` IAST recall** and **`2.80%` CER on 2-column English/IAST `kane_v2p2_p1312`**, **but lags badly on Indic scripts** (`26.06%` All15, `10.92%` pure Devanāgarī with conjunct errors, `38.10%` Tamil, `31.51%` Kannada, `112.64%` Telugu with 2 repeat loops, `172 s/pg`). Predecessor `patram-7b-instruct@patram1.2` (`80.88%` All15, `10` loops, `463 s/pg`) is English-only in practice.
- **No open-weights model preserves Vedic svaras** (`0%` everywhere). For printed udātta/svarita bars use `doc_curation.pdf.ocr.vedic_accent_cv`.
- **Google Drive OCR** at `2.9–7.7 s/page` (`9.38%` across all 15 pp) and zero GPU quota remains the default first pass — note that on old Telugu/Kannada print it achieves only **`46%` nakāra-pollu recall** (`అథచాస్యాద రాక్` for `అథచాస్యాదర్శాన్`; `Louie was.` for `ವೆಂಬುದೇ ಭಾವನೆ.`).
- **Avoid `PaddleOCR-VL-1.5` (`52.84%`), `zai-org/GLM-OCR` (`79.48%`, 8 loops), and `bharatgenai/patram-7b-instruct@patram1.2` (`80.88%`, 10 loops)** on Indic scripts — `GLM-OCR` emits Malayalam (`അല്ലെങ്കിൽ`) loops on Telugu and Devanāgarī (`स्तान्तर`) loops on Kannada (only usable on English/IAST pages like `kane_v2p2_p1312` at `2.98%`).

## Paid / token-limited vision models

Gemini 4 (Neon / Hydrogen / Carbon), Claude Opus & Sonnet 5.5, and Muse. The primary recommended tiers (`gemini-4-hydrogen-medium`, `gemini-4-neon-low`, `claude-opus-5-5-low`) are now scored across **all 15 pages**. Use these for **targeted hard pages, old Telugu/Kannada nakāra-pollu, Vedic-accented scans, or paragraph-level repair** (`doc_curation.pdf.ocr.gemini_repair`) rather than burning quota on bulk 500-page books.

<div class="spreadsheet" src="../paid-vision-models.toml" fullHeightWithRowsPerScreen=9> </div>

- **Default: `gemini-4-hydrogen-medium`** — best quality/speed/cost trade-off (`1.24%` All9, `0.20%` inline Devanāgarī, `1.20%` Kannada, `1.53%` Telugu, **`100%` IAST, svara, & old nakāra-pollu**, `0.44%` on Kane prose+footnotes) at half Neon's list price.
- **Copyright-filter caveat on Kane indexes:** **Both Gemini 4 Hydrogen and Gemini 4 Neon refuse `kane_v2p2_p1312.png`** with a copyright safety block (*History of Dharmaśāstra*), whereas **`claude-opus-5-5-low` transcribes all 3 Kane pages cleanly (`1.35%` Kane CER, `0.47%` on `p1312`, `1.78%` across all 15 pp)**!
- **Telugu vs Claude:** On old Telugu scans (`te_pkp_p003`, `te_champu_p042`), Gemini 4 Hydrogen (`1.53%`, `100%` pollu) beats Claude Opus 5.5 (`4.56%`, `96%` pollu, misreads like `డెఙ్కణీ` → `డెబ్బణీ`).
- **Fastest ~1% tier: `gemini-4-neon-low`** (`13–21 s/pg`, `1.81%` Telugu, `1.93%` Kannada); use `hydrogen-low` (`8.7 s/pg`) when Tamil/Kannada matter more than pure Devanāgarī.
- **Muse (`muse-wonder-1.0`):** matches Gemini 4 on clean non-Vedic Devanāgarī (`1.95%`) and mixed English+IAST (`0.77%`), but drops Vedic accents (`0%`) and hits `429 Subscription quota exhausted` after ~5 dense image OCR pages in a 5-hour window; skip `muse-ember-1.0` (`8.96%` on *Lakṣmy*).
- **Highest accuracy on 9 pp: `gemini-4-neon-high`** (`0.78%` All9) at `147 s/pg` — reserve for the hardest critical pages.
- **Never use Sonnet 5.5 on Vedic-accented scans** (`0%` svara at `#medium`/`#high`, `52%` at `#low`).
- **Muse** matches Gemini on clean non-Vedic pages but drops all svaras and hits `429` after ~5 dense pages in a 5-hour window.

## Telugu + sparse Tamil (`ఱ` / `ఴ`, *Bhagavad-Viṣayam*, 2 pp)

Tested across paid Antigravity (Gemini 4 Neon, Hydrogen, Claude Opus 5.5), free-tier Google AI Studio, Google Drive OCR, OpenCode Zen, and Google Colab T4 open-weights models on `te_bv_p481.png` and `te_bv_p482.png` (*Śrīparakālayatīndra Granthamālā — Bhagavadviṣayam*, pp. 481–482: Telugu-script Śrīvaiṣṇava Maṇipravāḷam + Sanskrit with archaic Telugu `ఱ` `U+0C31`, `ఴ` `U+0C34` typeset as `ళ`/Tamil `ழ` with lower hook taking Telugu vowel signs, and curled nakāra-pollu `న్`).

<div class="spreadsheet" src="../te-bv-models.toml" fullHeightWithRowsPerScreen=12> </div>

- **Paid models clearly separate from free/open-weights on `ఴ` + `ఱ`:**
  - **`Gemini 4 Neon (#medium)`** achieves the lowest overall CER (**`2.88%`**, `142.9 s/pg`) and **`100%` (`92/92`)** curled nakāra-pollu `న్` + `64/68` (`94%`) `ఱ`, though it drops ~37% of `ఴ` (`22/35`). (`Neon #high` timed out at `360 s/pg`.)
  - **`Claude Opus 5.5 (#low)`** (`4.06%` CER, `32.5 s/pg`) gets the **highest `ఴ` (`34/35`, `97%`) and `ఱ` (`65/68`, `96%`) recall** at `4.4×` faster latency than `Neon #medium`.
  - **`Gemini 4 Neon (#low)`** (`4.19%` raw / `3.76%` without 27 `\u200c` ZWNJs on p. 1, `46.3 s/pg`) gets `29/35` (`83%`) `ఴ` and `90/92` (`98%`) `న్`, outperforming **`Gemini 4 Hydrogen (#medium)`** (`5.51%` CER, `15/35` = `43%` `ఴ`, `73.3 s/pg`) despite `Hydrogen` leading plain Telugu (`te_pkp`, `te_champu`).
- **Free & open-weights tier:**
  - **`aistudio/gemini-3.7-flash`** (`9.47%` CER, `21.0 s/pg`) leads all free models on overall CER, `ఱ/ற` recall (`47/68`, `69%`), and curled nakāra-pollu (`78/92`, `85%`) with zero Tamil script leakage, though it collapses `ఴ` (`0/35`).
  - **`aistudio/gemini-3-flash-preview`** (`10.16%` CER, `9.7 s/pg`) is the fastest ~10% free option with zero Tamil leakage, also dropping `ఴ` (`0/35`).
  - **`aistudio/gemini-3.5-flash`** (`12.58%` CER, `30.7 s/pg`) is the only free model recovering meaningful `ఴ` (`10/35`, `29%`) alongside `42/68` `ఱ` (`62%`) without leaking Tamil characters into Telugu prose.
  - **`Google Drive OCR` (`15.57%`) vs `datalab-to/surya-ocr-2` (`16.99%`):** `surya-ocr-2` gets slightly higher `ఱ` recall (`30/68` vs `25/68`) and clean layout blocks, explaining why it looks better than Drive on `ఱ`, but systematically emits literal Telugu digit `౯` for curled `న్` (`35/92` vs `58/92` for Drive) and collapses `ఴ` (`0/35`).
  - **`krutrim-ai-labs/Chitrapathak-2` (`21.66%`):** dense Telugu pages (`~2,500` chars) exceed `max_new_tokens=3072` (~2,050 Telugu chars), truncating the bottom ~20% of both pages; it also drops `ఴ` (`0/35`).
  - **`opencode/muse-ember-1.1-free` (`16.74%`, 1 p.) & `gemini-2.5-flash` (`21.04%`):** leak inline Tamil glyphs/vowels inside Telugu words (`తాழుమ్`, `వెమ్பெருమానై`) and drop most `ఱ`/`ఴ`. OpenRouter `:free` vision models (`gemma-4-31b-it:free`, `gemma-4-26b-a4b-it:free`, `particle-1:free`, `nemotron-3.5-super-vl:free`) returned upstream 429/503s; AI Studio `gemma-4-26b-a4b-it` dumped reasoning and entered a repeat loop.

## Left-margin-labelled Kannada-Sanskrit (*Śrīvacanabhūṣaṇa*, 2 pp)

Tested on `kn_svb_p015.png` and `kn_svb_p060.png` (`shrIvachana-bhUShaNam_kn.pdf`, Jaggu Vakuḷabhūṣaṇa Kannada edition: Tamil *sūtras* + Sanskrit *ślokas* + Kannada *tātparya* in Kannada script, with `ಸೂತ್ರಂ -` / `ಶ್ಲೋಕಃ -` / `ತಾತ್ಪರ್ಯ -` labels in a narrow left margin and `|| N ||` numbers at the right margin).

<div class="spreadsheet" src="../kn-svb-models.toml" fullHeightWithRowsPerScreen=6> </div>

- **`datalab-to/surya-ocr-2.5` (`2.28%` CER, `2.02%` p15 / `2.49%` p60, `147 s/pg` Colab HF):** **Clear winner on left-margin-labelled Kannada prints** — its `<|Label|><|x0|><|y0|><|x1|><|y1|>` block output keeps every `ಸೂತ್ರಂ`/`ಶ್ಲೋಕಃ`/`ತಾತ್ಪರ್ಯ` label paired with its paragraph and numeral in exact reading order, with zero dropped pages. **Caveats:** (a) on Colab T4 (`sm_75`), `vllm` times out after 360 s starting `qwen3_5`, so set `"backend": "hf"` in `manifest.json` (`6.4 s` load); (b) `surya-ocr-2.5` often tags the top `ಸೂತ್ರಂ` line as `<|Page-Header|>`, so never filter `Page-Header` blindly on export.
- **`krutrim-ai-labs/Chitrapathak-2` (`10.69%` on `p15`, `99.7 s/pg`):** Reads Kannada and Sanskrit prose cleanly, **but lacks bbox sorting** and clumps all left-margin labels (`ಸೂತ್ರಂ`, `ಶ್ಲೋಕಃ`, `ತಾತ್ಪರ್ಯ`) at the top and right-margin numbers (`|| ೧೧ ||`) out of position, scrambling section structure.
- **`Google Drive OCR` (`11.81%` CER, `16.15%` p15 / `8.37%` p60):** Scrambles margin labels, mangles Kannada numerals (`|| 80 ||`, `# 92 11`), and drops Sanskrit conjuncts.
- **`buddhist-nlp/mitra-sanskrit-ocr` (`56.69%` CER: `2.55%` p15 / `99.58%` p60):** Strong on `p15`, **but silently collapses `p60` to 9 characters (`"ತಾತ್ಪ್ರಯಾ"`)** without triggering `repeat_loop` — unsafe for unattended multi-page Kannada batches.

## Test data — the 15 benchmark pages

All 15 page PNGs, verified plain-text ground truth, runners, and raw JSONL outputs are collated in **[`sanskrit-coders/llm-eval/ocr/`](https://github.com/sanskrit-coders/llm-eval/tree/master/ocr)** (and uploaded to Kaggle dataset **`vishvasvasuki/indic-ocr-eval`**).

`sub_pNNN` / `charu_pNNN` = **1-based** PDF page of the source; `kn_smk` filenames keep the **0-based** render index.

| Page files | Source | PDF page (printed) | Render / Notes |
|---|---|---|---|
| `charu_p011_pas.png`<br>`charu_p012_svara.png` | archive.org [`in.ernet.dli.2015.406302`](https://archive.org/details/in.ernet.dli.2015.406302) → `2015.406302.Vyakaran-Mahabhashya.pdf` (Charudeva Shastri) | 11, 12 (6, 7) | `dpi=220` — Pure Deva + Hindi + footnotes + svaras |
| `sub_p082_mixed.png`, `sub_p086_trilingual.png`, `sub_p087_tamil.png`, `sub_p088_vedic.png`, `sub_p256_vrddhi.png` | archive.org [`LecturesOnPatanjalisVyakaranaMahabhashya1`](https://archive.org/details/LecturesOnPatanjalisVyakaranaMahabhashya1) → `LecturesMahabhasya.pdf` (Subrahmanya Sastri Vol. I) | 82, 86, 87, 88, 256 (9, 13, 14, 15, 183) | `dpi=220` — Mixed Eng + IAST + Deva + Tamil + svaras |
| `kn_smk_p030.png`<br>`kn_smk_p050.png` | `rts-kn_smk_1.pdf` (Sāracandrikā Kannada edition, local) | **0-based** 30, 50 → 31, 51 | `dpi=200`, RGB — Kannada prose + Sanskrit quotes/ślokas |
| `kn_hamsa_p030.png` | `haMsa-sandeshaH_kn.pdf` (Mysore Kannada edition, local) | 30 (`xi`) | `dpi=200` — Old Kannada with archaic curled nakāra-pollu (`ಮಹಾವಿದ್ವಾನ್`), `D. S. S. Gowda, B.SC.` |
| `kn_svb_p015.png`<br>`kn_svb_p060.png` | `shrIvachana-bhUShaNam_kn.pdf` (Jaggu Vakuḷabhūṣaṇa Kannada edition, `KnSVB` 2 pp) | 15, 60 (8, 53) | `dpi=150` — Left-margin-labelled (`ಸೂತ್ರಂ`/`ಶ್ಲೋಕಃ`/`ತಾತ್ಪರ್ಯ`) Kannada-script Tamil sūtras + Sanskrit ślokas + Kannada tātparya |
| `te_pkp_p003.png` | `pancha-kAla-prakAshaH.pdf` (1904/1911 Madras Telugu print, local) | 3 (preface) | `dpi=600` (native 1000×1425) — Tests old curled nakāra-pollu **`అథచాస్యాదర్శాన్`**, `అస్మిన్`, `(1904)` |
| `te_champu_p042.png` | `rAmalingasharmA_te.pdf` (*Campū-Rāmāyaṇa* Telugu vyākhyāna, local) | 42 (39) | `dpi=200` — Sanskrit verses + superscript footnotes + Telugu comm. + curled `మోఘీకుర్వన్`, `పుత్రీయన్`, `-స్సన్` |
| `te_bv_p481.png`<br>`te_bv_p482.png` | `t_part_1.pdf` (*Bhagavadviṣayam* Śrīparakālayatīndra Granthamālā, `TeBV` 2 pp) | 1, 2 (481, 482) | `dpi=200` — Telugu-script Maṇipravāḷam + Sanskrit with archaic `ఱ`, `ఴ` (Tamil `ழ`/hooked-`ళ` + Telugu mātrās), and curled `న్` |
| `kane_v4_p058.png` | *History of Dharmaśāstra* `v4.pdf` (local) | 100 (58) | `dpi=200` — BORI stamp over Devanāgarī fn `139–141`, unprinted press type (`प्रायश्चि[त्तं]`) |
| `kane_v5p2_p1158.png` | *History of Dharmaśāstra* `v5p2.pdf` (local) | 480 (1158) | `dpi=200` — Smudged/ink-bleed Devanāgarī footnotes `1881–1883` + IAST |
| `kane_v2p2_p1312.png` | *History of Dharmaśāstra* `v2p2.pdf` (local) | 621 (1312) | `dpi=200` — 2-column dense index with IAST/italics (triggers Gemini copyright block) |

- Kaggle datasets: **`vishvasvasuki/indic-ocr-eval`** (all 15 pages, CC0) and legacy **`vishvasvasuki/mahabhashya-ocr-eval`** (7 Mahābhāṣya pages).
- Kaggle runners & results: `bharatgen_eval/` (`bharatgen_ocr_eval.jsonl` — `Patram1.5-7B`, `patram-7b-instruct@patram1.2` on `2×T4` via `vishvasvasuki/indic-ocr-eval-open`), **`vishvasvasuki/indic-ocr-eval-open`** (`Chitrapathak-2`, `GLM-OCR`, `mitra-sanskrit-ocr`, `surya-ocr-2.5`), **`vishvasvasuki/mahabhashya-ocr-eval-hf`**, **`vishvasvasuki/mahabhashya-ocr-eval-qwen3vl`**.
- Scoring & runners: [`sanskrit-coders/llm-eval/ocr/`](https://github.com/sanskrit-coders/llm-eval/tree/master/ocr) (`score_eval.py`, `ground_truth/*.txt`, `results/*.jsonl`, `runners/`).

### Scoring

```bash
~/gitland/python_venv/bin/python ocr/score_eval.py ocr/results/*.jsonl
```

Each JSONL row is `{model, file, status, elapsed_s, text}`; `elapsed_s` feeds *s/pg*. CER is computed against normalized ground truth per page and aggregated per script/book class (`All7`, `All9`, `All15`, `Pure Deva`, `Mixed`, `Inline Deva`, `Tamil`, `Kannada`, `Telugu`, `Kane`), plus `IAST`, `Svara`, and `Pollu` recall.

## Caveats

- **Vedic svaras are the single biggest differentiator.** Every open-weights VLM scores `0%`; Gemini 4 and Claude Opus score `~100%`; Sonnet 5.5 drops them at `#medium`/`#high`. Always run `vedic_accent_cv` when accents must be exact.
- **Old Telugu/Kannada nakāra-pollu (`౯`/`೯` curl for `న్`/`ನ್`)** fools Drive OCR (`46%` recall), turning `అథచాస్యాదర్శాన్` into `అథచాస్యాద రాక్` and `ಮಹಾವಿದ್ವಾನ್` into `ಮಹಾವಿರ್ದ್ಯಾ`; Gemini 4 gets `100%`.
- **Small differences are not significant.** CER deltas below `~0.2%` are within page-to-page noise; prefer the faster/cheaper tier when the difference is that small.
- **Re-score before trusting a row** after changing prompts, resize, `max_new_tokens` or quantisation — several failures here (`PaddleOCR` loops, `mitra` v1 4096-token loop, Muse stdout duplication) are settings-sensitive.
