# Vision OCR Benchmark (`ocr/`)

- `pages/` — 15 benchmark PNGs:
  - **Mahābhāṣya (7 pp, `All7`)**: `charu_p011_pas.png`, `charu_p012_svara.png` (pure Devanāgarī + Hindi + svaras); `sub_p082_mixed.png`, `sub_p086_trilingual.png`, `sub_p087_tamil.png`, `sub_p088_vedic.png`, `sub_p256_vrddhi.png` (English + IAST + Devanāgarī + Tamil + svaras).
  - **Kannada (3 pp + `KnSVB` 2 pp)**: `kn_smk_p030.png`, `kn_smk_p050.png` (*Sāracandrikā*, incl. in `All9`); `kn_hamsa_p030.png` (*Haṃsasandeśa*, old Kannada print with archaic curled nakāra-pollu `ಮಹಾವಿದ್ವಾನ್` + English `D. S. S. Gowda, B.SC.`); `kn_svb_p015.png`, `kn_svb_p060.png` (*Śrīvacanabhūṣaṇa*, left-margin-labelled `ಸೂತ್ರಂ`/`ಶ್ಲೋಕಃ`/`ತಾತ್ಪರ್ಯ` Kannada-Sanskrit print).
  - **Telugu (2 pp)**: `te_pkp_p003.png` (*Pañcakālaprakāśa* 1904/1911 preface at native 600 dpi, testing curled nakāra-pollu `అథచాస్యాదర్శాన్`, `అస్మిన్`); `te_champu_p042.png` (*Campū-Rāmāyaṇa* with Telugu vyākhyāna, superscript footnotes, Pāṇini sūtras, and `మోఘీకుర్వన్`, `పుత్రీయన్`, `గృహీతమానవాకారస్సన్`).
  - **Telugu + sparse Tamil (`ఱ`/`ఴ`, 2 pp, `TeBV`)**: `te_bv_p481.png`, `te_bv_p482.png` (*Śrīparakālayatīndra Granthamālā — Bhagavadviṣayam* pp. 481–482, Telugu-script Śrīvaiṣṇava Maṇipravāḷam + Sanskrit with archaic `ఱ` `U+0C31`, `ఴ` `U+0C34`, and curled nakāra-pollu `న్`).
  - **Kane *History of Dharmaśāstra* (3 pp)**: `kane_v4_p058.png` (Vol. IV p. 58, BORI stamp over Devanāgarī footnotes + unprinted press type `प्रायश्चि[त्तं]`); `kane_v5p2_p1158.png` (Vol. V pt. 2 p. 1158, smudged ink-bleed Devanāgarī footnotes); `kane_v2p2_p1312.png` (Vol. II pt. 2 p. 1312, 2-column dense index — triggers Gemini copyright block while Claude Opus 5.5 transcribes at `0.47%` CER).
- `ground_truth/` — verified plain-text ground truth (`<stem>.txt`) for all 15 core pages + `te_bv_p481.txt`, `te_bv_p482.txt`, `kn_svb_p015.txt`, `kn_svb_p060.txt`.
- `runners/` — Kaggle & API runners:
  - `indic_ocr_eval/` (`vishvasvasuki/indic-ocr-eval-open`, T4, 15 pp: `Chitrapathak-2`, `GLM-OCR`, `mitra-sanskrit-ocr`, `surya-ocr-2.5`)
  - `bharatgen_eval/` (2×T4, 15 pp: `bharatgenai/Patram1.5-7B`, `bharatgenai/patram-7b-instruct@patram1.2`)
  - `hf_eval/`, `qwen3vl_eval/`, `mitra_eval/`, `eval_paid_models.py`
  - Kaggle dataset: `vishvasvasuki/indic-ocr-eval` (15 pp) and legacy `vishvasvasuki/mahabhashya-ocr-eval` (7 pp).
- `results/` — raw per-page JSONL outputs (`indic_ocr_eval_open.jsonl`, `bharatgen_ocr_eval.jsonl`, `hf_ocr_eval.jsonl`, `qwen3vl_ocr_eval.jsonl`, `mitra_eval_v1.jsonl`, `ocr_eval_paid_all.jsonl`, `ocr_eval_paid_new6.jsonl`, `ocr_eval_drive_7pp.jsonl`, `ocr_eval_drive_kn.jsonl`, `ocr_eval_drive_new6.jsonl`, `ocr_eval_te_bv_free.jsonl`, `ocr_eval_te_bv_paid.jsonl`, `ocr_eval_kn_svb.jsonl`).

## Score

```bash
~/gitland/python_venv/bin/python ocr/score_eval.py
```
