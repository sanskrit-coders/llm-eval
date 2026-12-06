"""Run the 6-input proofreading & hyphenation eval across Gemini / Muse / Open-weights models.

Inputs in ``inputs/``:
- ``sa.md``: Sanskrit commentary (TMK Sarvārtha-siddhi) + ``<details><summary>मूलम्</summary>``
- ``kn_deva.md``: Kannada commentary in Devanāgarī + embedded Sanskrit
- ``ta_deva.md``: Tamil commentary in Devanāgarī + embedded Sanskrit
- ``kn.md``: Kannada-script raw Drive OCR (old Mysore Hamsasandeśa with ``ಮಹಾವಿರ್ದ್ಯಾ``->``ಮಹಾವಿದ್ವಾನ್``, ``Louie was.`` + Rahasyatrayasāra ślokas)
- ``te.md``: Telugu-script raw Drive OCR (Pañcakālaprakāśa preface with ``అథచాస్యాద ర్శా౯``->``అథచాస్యాదర్శాన్``, ``అస్మిక్``->``అస్మిన్`` + Champū Rāmāyaṇa commentary)
- ``kane.md``: Hard Kane History of Dharmaśāstra raw OCR (English + IAST + smudged Devanāgarī footnotes + BORI stamp artifacts)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from doc_curation import llm

ROOT = Path(__file__).resolve().parent
IN_DIR = ROOT / "inputs"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PROMPT_PATH = Path(
  os.path.expanduser(
    "~/gitland/vishvAsa/sanskrit/content/lekhanam/proofreader/llm/prompt/Sanskrit_devanAgarI_markdown.md"
  )
)

LANG_INSTRUCTIONS = {
  "sa": (
    "Language: Sanskrit commentary with a `<details><summary>मूलम्</summary>` block (keep the `मूलम्` block verbatim!). "
    "Fix all OCR/source errors inline as `[[OLD|NEW]]`, hyphenate Sanskrit, and add syntactic clause soft-breaks (`  \\n`). "
    "Output ONLY the resulting Markdown inside a single ```markdown ... ``` code block."
  ),
  "kn_deva": (
    "Language: Kannada commentary written in Devanāgarī script, with embedded Sanskrit ślokas/pratīkas. "
    "Fix OCR errors (both Kannada and Sanskrit) inline as `[[OLD|NEW]]`, remove stray page/running headers (`जीवसर`, `87`, `- 72 -`, `श्लोक 2]`), "
    "hyphenate ONLY embedded Sanskrit spans (never hyphenate Kannada words), and format cleanly. "
    "Output ONLY the resulting Markdown inside a single ```markdown ... ``` code block."
  ),
  "ta_deva": (
    "Language: Tamil commentary written in Devanāgarī script, with embedded Sanskrit ślokas/pratīkas. "
    "Fix clear OCR/source errors inline as `[[OLD|NEW]]` (distinguishing embedded Sanskrit verses/words vs Tamil prose), "
    "hyphenate ONLY embedded Sanskrit spans (never hyphenate Tamil words), and format cleanly. "
    "Output ONLY the resulting Markdown inside a single ```markdown ... ``` code block."
  ),
  "kn": (
    "Language: Kannada commentary and Sanskrit ślokas written in **Kannada script** (keep everything in Kannada script — do NOT transliterate to Devanāgarī!). "
    "Fix OCR errors inline as `[[OLD|NEW]]` (including archaic curled nakāra-pollu / mangled words like `ಮಹಾವಿರ್ದ್ಯಾ` → `ಮಹಾವಿದ್ವಾನ್`, `Louie was.` → `ವೆಂಬುದೇ ಭಾವನೆ.`, broken śloka words, stray bolding `**...**` and `W`), "
    "hyphenate ONLY embedded Sanskrit spans/ślokas (never hyphenate Kannada prose words), and format cleanly. "
    "Output ONLY the resulting Markdown inside a single ```markdown ... ``` code block."
  ),
  "te": (
    "Language: Sanskrit preface and Sanskrit+Telugu commentary written in **Telugu script** (keep everything in Telugu script — do NOT transliterate to Devanāgarī!). "
    "Fix OCR errors inline as `[[OLD|NEW]]` — notably old Telugu nakāra-pollu printed like `౯` (with extra curls for `న్`), e.g. `అథచాస్యాద ర్శా౯` → `అథచాస్యాదర్శాన్`, `అస్మిక్` → `అస్మిన్`, `పుత్త్రియ౯` → `పుత్రీయన్`, `కారస్సక్` → `కారస్సన్`, plus broken sandhi/conjuncts and stray Drive OCR bolding `**...**`. "
    "Hyphenate Sanskrit compounds gently without reverting sandhi; never hyphenate Telugu prose words. "
    "Output ONLY the resulting Markdown inside a single ```markdown ... ``` code block."
  ),
  "kane": (
    "Language: Indological English prose with Roman IAST diacritics, dense Devanāgarī footnotes (`[^1881]`..`[^1637]`), `[[Pnnn]]` page markers (preserve all `[[Pnnn]]` markers and `[^n]` ids intact!), and BORI watermark stamp noise (`diw. Bodo`, `ISO OZI`, `Irof`). "
    "Fix OCR/IAST/Devanāgarī errors and delete stray stamp garbage inline as `[[OLD|NEW]]` (never hyphenate English words; keep Devanāgarī quotes accurate without silently editing outside `[[OLD|NEW]]`). "
    "Output ONLY the resulting Markdown inside a single ```markdown ... ``` code block."
  ),
}


def load_prompt_base() -> str:
  local_copy = ROOT / "prompts" / "Sanskrit_devanAgarI_markdown.md"
  path = DEFAULT_PROMPT_PATH if DEFAULT_PROMPT_PATH.is_file() else local_copy
  return llm.get_prompt(str(path))


def run_agy(model: str, effort: str, lang: str, text: str, prompt_base: str) -> dict:
  prompt = f"{prompt_base}\n\n---\n\n{LANG_INSTRUCTIONS[lang]}\n\nInput text:\n\n{text}"
  t0 = time.time()
  agy_cmd = [
    "/opt/ai/antigravity/bin/agy",
    "-p", prompt,
    "--disable-slash-commands",
    "--model", model,
    "--effort", effort,
    "--output-format", "json",
  ]
  cmd = (
    ["systemd-run", "--user", "--scope", "-p", "MemoryMax=4G", "env", "GOMEMLIMIT=3500MiB", *agy_cmd]
    if shutil.which("systemd-run")
    else agy_cmd
  )
  p = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
  dt = time.time() - t0
  resp_text, usage, status = "", {}, f"rc={p.returncode}"
  for line in reversed(p.stdout.splitlines()):
    line = line.strip()
    if line.startswith("{"):
      try:
        d = json.loads(line)
        resp_text = d.get("response", "")
        usage = d.get("usage", {})
        status = d.get("status", status)
        break
      except Exception:
        pass
  return {"runner": "agy", "model": model, "effort": effort, "lang": lang, "sec": round(dt, 2), "status": status, "usage": usage, "output": resp_text, "stderr": p.stderr[-300:]}


def run_muse(model: str, effort: str, lang: str, text: str, prompt_base: str) -> dict:
  prompt = f"{prompt_base}\n\n---\n\n{LANG_INSTRUCTIONS[lang]}\n\nInput text:\n\n{text}"
  pfile = OUT_DIR / f"prompt_{lang}.txt"
  pfile.write_text(prompt, encoding="utf-8")
  t0 = time.time()
  muse_cmd = [
    "/opt/ai/muse/muse", "exec",
    "--model", model,
    "--reasoning-effort", effort,
    "--json",
    "--prompt-file", str(pfile),
  ]
  cmd = ["systemd-run", "--user", "--scope", "-p", "MemoryMax=4G", *muse_cmd] if shutil.which("systemd-run") else muse_cmd
  p = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
  dt = time.time() - t0
  resp_text, usage, status = "", {}, f"rc={p.returncode}"
  for line in p.stdout.splitlines():
    if not line.strip().startswith("{"):
      continue
    try:
      d = json.loads(line)
      if d.get("payload_type") == "run.usage":
        usage = d.get("payload", {})
      elif d.get("payload_type") == "run.terminal.completed":
        resp_text = d.get("payload", {}).get("text", "")
        status = "SUCCESS"
    except Exception:
      pass
  return {"runner": "muse", "model": model, "effort": effort, "lang": lang, "sec": round(dt, 2), "status": status, "usage": usage, "output": resp_text, "stderr": p.stderr[-300:]}


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--models", default="gemini-4-hydrogen#medium,gemini-4-hydrogen#low,gemini-4-neon#low")
  ap.add_argument("--langs", default="kn,te,kane")
  ap.add_argument("--workers", type=int, default=2)
  ap.add_argument("--skip-existing", action="store_true")
  args = ap.parse_args()

  prompt_base = load_prompt_base()
  langs = {l: (IN_DIR / f"{l}.md").read_text(encoding="utf-8") for l in args.langs.split(",") if l.strip()}
  tasks = []
  for spec in [x.strip() for x in args.models.split(",") if x.strip()]:
    model, effort = spec.split("#", 1) if "#" in spec else (spec, "medium")
    runner = "muse" if model.startswith("muse") else "agy"
    for lang in langs:
      out_fp = OUT_DIR / f"{model}_{effort}_{lang}.md"
      if args.skip_existing and out_fp.is_file() and out_fp.stat().st_size > 100:
        continue
      tasks.append((runner, model, effort, lang))

  print(f"Running {len(tasks)} proofreading tasks...", flush=True)
  results = []

  def _run_one(t):
    kind, model, effort, lang = t
    r = run_agy(model, effort, lang, langs[lang], prompt_base) if kind == "agy" else run_muse(model, effort, lang, langs[lang], prompt_base)
    out_fp = OUT_DIR / f"{model}_{effort}_{lang}.md"
    out_fp.write_text(r["output"] or r["stderr"], encoding="utf-8")
    print(f"[{model}#{effort} {lang}] status={r['status']} {r['sec']}s len={len(r['output'])}", flush=True)
    return r

  with ThreadPoolExecutor(max_workers=args.workers) as ex:
    futs = [ex.submit(_run_one, t) for t in tasks]
    for fut in as_completed(futs):
      results.append(fut.result())

  meta_p = ROOT / "results.jsonl"
  with meta_p.open("a", encoding="utf-8") as fh:
    for r in results:
      fh.write(json.dumps({k: v for k, v in r.items() if k != "output"}, ensure_ascii=False) + "\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
