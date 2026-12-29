"""Quantitative OCR evaluator for the 15-page Indic & Indological Vision OCR benchmark.

Loads verified ground truth from ``ground_truth/*.txt`` alongside ``pages/*.png``:
- Mahābhāṣya (7 pp, ``All7``): ``charu_*`` (2 pure Devanāgarī) + ``sub_*`` (5 mixed Eng/IAST/Deva/Tamil/Svara)
- Kannada (3 pp): ``kn_smk_p030``, ``kn_smk_p050`` (included in ``All9``), plus ``kn_hamsa_p030`` (old Kannada + archaic nakāra-pollu)
- Telugu (2 pp): ``te_pkp_p003`` (``అథచాస్యాదర్శాన్`` + old curled nakāra-pollu), ``te_champu_p042`` (Telugu vyākhyāna + footnotes + nakāra-pollu)
- Kane History of Dharmaśāstra (3 pp): ``kane_v4_p058`` (BORI stamp + damaged type), ``kane_v5p2_p1158`` (smudged Deva fn), ``kane_v2p2_p1312`` (2-col index)

Reports CER per group + IAST diacritic recall, Vedic svara recall, and old Telugu/Kannada nakāra-pollu (``న్``/``ನ್``) recall.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GT_DIR = ROOT / "ground_truth"

ALL7_FILES = {
  "charu_p011_pas.png",
  "charu_p012_svara.png",
  "sub_p082_mixed.png",
  "sub_p086_trilingual.png",
  "sub_p087_tamil.png",
  "sub_p088_vedic.png",
  "sub_p256_vrddhi.png",
}
ALL9_FILES = ALL7_FILES | {"kn_smk_p030.png", "kn_smk_p050.png"}
TE_BV_FILES = {"te_bv_p481.png", "te_bv_p482.png"}
KN_SVB_FILES = {"kn_svb_p015.png", "kn_svb_p060.png"}
ALL15_FILES = ALL9_FILES | {
  "kn_hamsa_p030.png",
  "te_pkp_p003.png",
  "te_champu_p042.png",
  "kane_v4_p058.png",
  "kane_v5p2_p1158.png",
  "kane_v2p2_p1312.png",
}

IAST_CHARS = set("āīūṛṝḷḹṅñṭḍṇśṣḥṃṁēōĀĪŪṚṜḶḸṄÑṬḌṆŚṢḤṂṀĒŌ")


def load_ground_truth(gt_dir: Path = GT_DIR) -> dict[str, str]:
  out: dict[str, str] = {}
  for p in sorted(gt_dir.glob("*.txt")):
    out[p.stem + ".png"] = p.read_text(encoding="utf-8").strip()
  return out


def norm_text(s: str) -> str:
  s = unicodedata.normalize("NFC", s)
  # Strip running headers & page numbers so models that omit headers aren't unfairly penalized
  s = re.sub(
    r"(?m)^\s*(?:PASPAS['’`AĀ]?H?NIKA|LECTURES ON PAT.*|VRDDHY.*|व्याकरणमहाभाष्य|प्रथम आह्निकं?|[xvi]{1,4}|\d{1,3}|[०-९]{1,3})\s*$",
    "",
    s,
  )
  # Strip markdown bold/italic escaping from Drive OCR
  s = s.replace("\\-", "-").replace("\\.", ".").replace("\\=", "=").replace("\\|", "|").replace("\\*", "*")
  s = s.replace("**", "").replace("*", "")
  # De-hyphenate line breaks like "Mahā-\nbhāṣyakāra"
  s = re.sub(r"-\s*\n\s*", "", s)
  s = re.sub(r"\s+", " ", s).strip()
  return s


def strip_svaras(s: str) -> str:
  return re.sub(r"[\u0951-\u0954\u1cd0-\u1cff]", "", s)


def extract_script(s: str, lo: int, hi: int) -> str:
  return re.sub(r"\s+", " ", "".join(ch if (lo <= ord(ch) <= hi or ch.isspace()) else " " for ch in s)).strip()


def levenshtein(a: str, b: str) -> int:
  try:
    import editdistance  # type: ignore
    return int(editdistance.eval(a, b))
  except ImportError:
    pass
  if a == b:
    return 0
  la, lb = len(a), len(b)
  if la == 0:
    return lb
  if lb == 0:
    return la
  if la < lb:
    a, b = b, a
    la, lb = lb, la
  prev = list(range(lb + 1))
  for i, ca in enumerate(a, 1):
    cur = [i] + [0] * lb
    for j, cb in enumerate(b, 1):
      cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
    prev = cur
  return prev[lb]


def has_repeat_loop(text: str) -> bool:
  if len(text) > 12000:
    return True
  for m in re.finditer(r"(\S.{9,59}?)\1{4,}", text):
    if m:
      return True
  return False


def _cer(dist: int, length: int) -> float | None:
  return (100.0 * dist / length) if length else None


def _fmt(v: float | None, width: int = 6) -> str:
  if v is None:
    return f"{'—':>{width}s}"
  return f"{v:{width - 1}.2f}%"


def score_records(records: list[dict], gt_map: dict[str, str] | None = None) -> None:
  if gt_map is None:
    gt_map = load_ground_truth()

  by_model: dict[str, dict[str, dict]] = defaultdict(dict)
  for r in records:
    if r.get("status") == "ok" and r.get("file") in gt_map:
      by_model[r["model"]][r["file"]] = r

  print(
    f"{'Model':46s} | {'All7':>6s} | {'All9':>6s} | {'All15':>6s} | {'Charu':>6s} | {'Sub':>6s} | "
    f"{'InlDeva':>7s} | {'Tamil':>6s} | {'Kannada':>7s} | {'Telugu':>6s} | {'Kane':>6s} | "
    f"{'IAST%':>5s} | {'Svara':>5s} | {'Pollu':>5s} | {'s/pg':>5s} | {'Loop':>4s}"
  )
  print("-" * 184)

  rows = []
  for model, fmap in by_model.items():
    d7 = l7 = d9 = l9 = d15 = l15 = 0
    ch_d = ch_l = sub_d = sub_l = id_d = id_l = 0
    tam_d = tam_l = kn_d = kn_l = te_d = te_l = ka_d = ka_l = 0
    iast_h = iast_t = sv_h = sv_t = pol_h = pol_t = 0
    times = []
    loops = 0

    for fname, gt_raw in gt_map.items():
      rec = fmap.get(fname)
      if not rec:
        continue
      hyp_raw = rec.get("text", "")
      if has_repeat_loop(hyp_raw):
        loops += 1
      if rec.get("elapsed_s") is not None:
        times.append(float(rec["elapsed_s"]))

      gt = strip_svaras(norm_text(gt_raw))
      hyp = strip_svaras(norm_text(hyp_raw))
      d = levenshtein(gt, hyp)
      if fname in ALL15_FILES:
        d15 += d
        l15 += len(gt)
      if fname in ALL9_FILES:
        d9 += d
        l9 += len(gt)
      if fname in ALL7_FILES:
        d7 += d
        l7 += len(gt)

      if fname.startswith("charu_"):
        ch_d += d
        ch_l += len(gt)
      elif fname.startswith("kn_") and fname not in KN_SVB_FILES:
        kn_d += d
        kn_l += len(gt)
      elif fname.startswith("te_") and fname not in TE_BV_FILES:
        te_d += d
        te_l += len(gt)
      elif fname.startswith("kane_"):
        ka_d += d
        ka_l += len(gt)
      elif fname.startswith("sub_"):
        sub_d += d
        sub_l += len(gt)
        gt_dev = extract_script(gt, 0x0900, 0x0963)
        hy_dev = extract_script(hyp, 0x0900, 0x0963)
        id_d += levenshtein(gt_dev, hy_dev)
        id_l += len(gt_dev)

      gt_iast = [c for c in gt if c in IAST_CHARS]
      hy_iast = [c for c in hyp if c in IAST_CHARS]
      iast_t += len(gt_iast)
      iast_h += min(len(gt_iast), len(hy_iast))

      if fname == "sub_p087_tamil.png":
        gt_t = extract_script(gt_raw, 0x0B80, 0x0BFF)
        hy_t = extract_script(hyp_raw, 0x0B80, 0x0BFF)
        tam_d += levenshtein(gt_t, hy_t)
        tam_l += len(gt_t)

      gt_sv = len(re.findall(r"[\u0951-\u0954]", gt_raw))
      hy_sv = len(re.findall(r"[\u0951-\u0954]", hyp_raw))
      sv_t += gt_sv
      sv_h += min(gt_sv, hy_sv)

      # Old Telugu/Kannada nakAra-pollu (word-final / halant న/ನ: న్ / ನ್) on the pages that print archaic curled glyph
      if fname in {"te_pkp_p003.png", "te_champu_p042.png", "kn_hamsa_p030.png"}:
        gt_pol_toks = re.findall(r"\S*(?:న్|ನ್)\S*", gt)
        hy_pol_toks = re.findall(r"\S*(?:న్|ನ್)\S*", hyp)
        pol_t += len(gt_pol_toks)
        pol_h += min(len(gt_pol_toks), len(hy_pol_toks))

    all7 = _cer(d7, l7)
    all9 = _cer(d9, l9)
    all15 = _cer(d15, l15)
    if l15 == 0:
      continue
    n_15 = sum(1 for f in fmap if f in ALL15_FILES)
    sort_k = all15 if n_15 == len(ALL15_FILES) else (all9 if l9 and n_15 >= 9 else (all7 if l7 else 999.0))
    rows.append((
      sort_k, model, n_15, len(ALL15_FILES),
      all7, all9, all15,
      _cer(ch_d, ch_l), _cer(sub_d, sub_l), _cer(id_d, id_l),
      _cer(tam_d, tam_l), _cer(kn_d, kn_l), _cer(te_d, te_l), _cer(ka_d, ka_l),
      (100.0 * iast_h / iast_t) if iast_t else None,
      (100.0 * sv_h / sv_t) if sv_t else None,
      (100.0 * pol_h / pol_t) if pol_t else None,
      (sum(times) / len(times)) if times else 0.0,
      loops,
    ))

  for (
    _, model, n_pg, n_tot,
    all7, all9, all15, ch, sub, idc, tam, kn, te, ka,
    iast_p, sv_p, pol_p, avg_t, loops,
  ) in sorted(rows):
    lbl = f"{model} ({n_pg}/{n_tot})" if n_pg != n_tot else model
    iast_s = f"{iast_p:4.0f}%" if iast_p is not None else "   — "
    sv_s = f"{sv_p:4.0f}%" if sv_p is not None else "   — "
    pol_s = f"{pol_p:4.0f}%" if pol_p is not None else "   — "
    print(
      f"{lbl:46s} | {_fmt(all7)} | {_fmt(all9)} | {_fmt(all15)} | {_fmt(ch)} | {_fmt(sub)} | "
      f"{_fmt(idc, 7)} | {_fmt(tam)} | {_fmt(kn, 7)} | {_fmt(te)} | {_fmt(ka)} | "
      f"{iast_s} | {sv_s} | {pol_s} | {avg_t:5.1f} | {loops:4d}"
    )

  # Separate summary for Telugu + sparse Tamil (te_bv_p481, te_bv_p482)
  bv_rows = []
  for model, fmap in by_model.items():
    bv_files = sorted(f for f in fmap if f in TE_BV_FILES and f in gt_map)
    if not bv_files:
      continue
    tot_d = tot_l = z_h = z_t = r_h = r_t = p_h = p_t = tam_leak = 0
    bv_times = []
    for fname in bv_files:
      rec = fmap[fname]
      gt = re.sub(r"^(?:481|482|ప—61|\d+\-\d+)\s*", "", norm_text(gt_map[fname]))
      hyp_raw = rec.get("text", "")
      hyp = re.sub(r"^(?:481|482|ప—61|\d+\-\d+)\s*", "", norm_text(hyp_raw))
      tot_d += levenshtein(gt, hyp)
      tot_l += len(gt)
      if rec.get("elapsed_s") is not None:
        bv_times.append(float(rec["elapsed_s"]))
      gt_z = gt.count("ఴ")
      z_t += gt_z
      z_h += min(gt_z, hyp.count("ఴ") + hyp.count("ழ"))
      gt_r = gt.count("ఱ")
      r_t += gt_r
      r_h += min(gt_r, hyp.count("ఱ") + hyp.count("ற"))
      gt_p = gt.count("న్")
      p_t += gt_p
      p_h += min(gt_p, hyp.count("న్"))
      tam_leak += len(re.findall(r"[\u0B80-\u0BFF]", hyp_raw))
    bv_cer = _cer(tot_d, tot_l) or 999.0
    bv_rows.append((bv_cer, model, len(bv_files), z_h, z_t, r_h, r_t, p_h, p_t, tam_leak, sum(bv_times) / len(bv_times) if bv_times else 0.0))

  if bv_rows:
    print("\n=== Telugu + sparse Tamil (te_bv_p481, te_bv_p482) ===")
    print(f"{'Model':46s} | {'TeBV':>6s} | {'ఴ/ழ':>6s} | {'ఱ/ற':>6s} | {'న్':>6s} | {'TaLeak':>6s} | {'s/pg':>5s}")
    print("-" * 98)
    for bv_cer, model, n_bv, z_h, z_t, r_h, r_t, p_h, p_t, tam_leak, avg_t in sorted(bv_rows):
      lbl = f"{model} ({n_bv}/2)" if n_bv != 2 else model
      print(
        f"{lbl:46s} | {_fmt(bv_cer)} | {f'{z_h}/{z_t}':>6s} | {f'{r_h}/{r_t}':>6s} | {f'{p_h}/{p_t}':>6s} | {tam_leak:6d} | {avg_t:5.1f}"
      )

  # Separate summary for left-margin-labelled Kannada-Sanskrit (kn_svb_p015, kn_svb_p060)
  svb_rows = []
  for model, fmap in by_model.items():
    svb_files = sorted(f for f in fmap if f in KN_SVB_FILES and f in gt_map)
    if not svb_files:
      continue
    tot_d = tot_l = 0
    per_p = {}
    svb_times = []
    for fname in svb_files:
      rec = fmap[fname]
      gt = norm_text(gt_map[fname])
      hyp_raw = re.sub(r"<\|[^|>]*\|>", " ", rec.get("text", ""))
      hyp_raw = re.sub(r"(?m)^\s*(?:ಶ್ರೀ\s*ವಚನಭೂಷಣಂ(?:\s*[೦-೯]+)?|[೦-೯]+\s*ಶ್ರೀ\s*ವಚನಭೂಷಣಂ|[೦-೯]+)\s*$", "", hyp_raw)
      hyp = norm_text(hyp_raw).replace("ಶ್ರೀ ವಚನಭೂಷಣಂ ೮", "").replace("ಶ್ರೀ ವಚನಭೂಷಣಂ", "").strip()
      d = levenshtein(gt, hyp)
      tot_d += d
      tot_l += len(gt)
      per_p[fname] = _cer(d, len(gt))
      if rec.get("elapsed_s") is not None:
        svb_times.append(float(rec["elapsed_s"]))
    svb_cer = _cer(tot_d, tot_l) or 999.0
    svb_rows.append((
      svb_cer, model, len(svb_files),
      per_p.get("kn_svb_p015.png"), per_p.get("kn_svb_p060.png"),
      sum(svb_times) / len(svb_times) if svb_times else 0.0,
    ))

  if svb_rows:
    print("\n=== Left-margin-labelled Kannada-Sanskrit (kn_svb_p015, kn_svb_p060) ===")
    print(f"{'Model':46s} | {'KnSVB':>6s} | {'p015':>6s} | {'p060':>6s} | {'s/pg':>5s}")
    print("-" * 80)
    for svb_cer, model, n_svb, c15, c60, avg_t in sorted(svb_rows):
      lbl = f"{model} ({n_svb}/2)" if n_svb != 2 else model
      print(f"{lbl:46s} | {_fmt(svb_cer)} | {_fmt(c15)} | {_fmt(c60)} | {avg_t:5.1f}")


def main(argv: list[str] | None = None) -> int:
  args = sys.argv[1:] if argv is None else argv
  if not args:
    files = sorted((ROOT / "results").glob("*.jsonl"))
  else:
    files = [Path(a) for a in args]
  recs: list[dict] = []
  for p in files:
    if p.is_file():
      for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
          recs.append(json.loads(ln))
  score_records(recs)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
