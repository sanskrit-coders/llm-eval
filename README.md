# sanskrit-coders/llm-eval

Collated test data, ground truth, runners, scoring scripts, and raw outputs for the Indic/Sanskrit OCR and proofreading benchmarks.

## Directories

- [`ocr/`](ocr/): **15-page Vision OCR benchmark** across Devanāgarī, mixed English+IAST+Devanāgarī+Tamil+Vedic svaras, Kannada (incl. old Mysore print with archaic nakāra-pollu), Telugu (incl. 1904/old press print with curled nakāra-pollu like `అథచాస్యాదర్శాన్`), and hard Kane *History of Dharmaśāstra* pages (BORI watermark stamps, damaged type, smudged Devanāgarī footnotes, 2-column index).
  - Rendered comparison page: <https://sanskrit-coders.github.io/llm-eval/ocr/comparison/> (source [`content/ocr/comparison.md`](content/ocr/comparison.md))
  - Skill docs: [`text-extraction-ocr/SKILL.md`](https://github.com/sanskrit-coders/doc_curation/blob/master/doc_curation/llm/configurer/data/opencode/skills/text-extraction-ocr/SKILL.md)
- [`proofreading/`](proofreading/): **6-snippet LLM Proofreading & Hyphenation benchmark** across Sanskrit (`sa`), Kannada-in-Devanāgarī (`kn_deva`), Tamil-in-Devanāgarī (`ta_deva`), Kannada script (`kn`), Telugu script (`te`, testing `అథచాస్యాద ర్శా౯` → `అథచాస్యాదర్శాన్`), and hard Kane (`kane`).
  - Rendered comparison page: <https://sanskrit-coders.github.io/llm-eval/proofreading/llm-comparison/> (source [`content/proofreading/llm-comparison.md`](content/proofreading/llm-comparison.md))
  - Skill docs: [`proofreader-hyphenator/SKILL.md`](https://github.com/sanskrit-coders/doc_curation/blob/master/doc_curation/llm/configurer/data/opencode/skills/proofreader-hyphenator/SKILL.md)

## Scoring locally

```bash
~/gitland/python_venv/bin/python ocr/score_eval.py
~/gitland/python_venv/bin/python proofreading/score_eval.py
```
