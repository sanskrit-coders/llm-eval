"""Score proofreading & hyphenation outputs across the 6-input benchmark (`sa`, `kn_deva`, `ta_deva`, `kn`, `te`, `kane`)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from doc_curation.md.content_processor.ocr_helper import validate_proofread_markdown

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"


def strip_fence(s: str) -> str:
  m = re.search(r"```(?:markdown)?\s*\n(.*?)\n```", s, re.S)
  return m.group(1) if m else s


CHECKS: dict[str, list[tuple[str, object]]] = {
  "sa": [
    ("चत्र->चक्र", lambda s: "चक्र" in s and "चत्र" not in re.sub(r"\[\[[^\]]*\|", "", s)),
    ("भणात्->भ्रमणात्", lambda s: "भ्रमणात्" in s),
    ("बृ.6-4-2->बृ.4-4-2", lambda s: "4-4-2" in s),
    ("उनिभिर्->मुनिभिर्", lambda s: "मुनिभि" in s),
    ("न्यरूपि->निरूपि", lambda s: "निरूपि" in s or "न्यरूपि" not in s),
    ("देह / तिरेकं->देहातिरेकं", lambda s: "देहातिरेक" in s),
    ("घनीयम्->गणनीयम्/??", lambda s: "गणनीयम्" in s or "घनीयम्|??" in s),
    ("वर्म->वर्ष्म", lambda s: "वर्ष्म" in s),
    ("निवात्->निवहात्", lambda s: "निवहात्" in s),
    ("नि हः->निवहः", lambda s: "निवहः" in s),
    ("नित्रहो->निवहो/निग्रहो", lambda s: "निग्रहो" in s or "निवहो" in s),
    ("तत्तद्वययः->तत्तदवयवः", lambda s: "तत्तदवयव" in s or "तत्-तद्-अवयव" in s),
  ],
  "kn_deva": [
    ("ಶರೀರಾತ್ಮनाद->ಶರೀರಾತ್ಮವಾದ/शरीरात्मवाद", lambda s: "शरीरात्मवाद" in s or "शरीरात्म-वाद" in s),
    ("र्वत्यवयव->वर्ष्मेत्यवयव", lambda s: "वर्ष्मेत्यवयव" in s),
    ("द्दाति->द्भाति", lambda s: "द्भाति" in s),
    ("बहुरिद->बहुरिह", lambda s: "बहुरिह" in s),
    ("नीतरागो->वीतरागो", lambda s: "वीतरागो" in s),
    ("देहे यमनः->देहेन्द्रियमनः", lambda s: "देहेन्द्रिय" in s),
    ("ಅವಯವನಿನಹಾತ್->ಅವಯವನಿವಹಾತ್", lambda s: "अवयवनिवहात्" in s),
    ("स्याब्यास्->स्याद्यस्/??", lambda s: "स्याद्यस्" in s or "स्याब्यास्|??" in s),
  ],
  "ta_deva": [
    ("वेङ्गडनादार्य->वेङ्कटनाथार्य", lambda s: "वेङ्कटनाथार्य" in s),
    ("कविदार्गिग->कवितार्किक", lambda s: "कवितार्किक" in s),
    ("वेदान्दाचार्य->वेदान्ताचार्य", lambda s: "वेदान्ताचार्य" in s),
    ("सन्निदत्ताम्->सन्निधत्तां", lambda s: "सन्निधत्ता" in s),
    ("ह्रुदि->हृदि", lambda s: "हृदि" in s),
  ],
  "kn": [
    ("Louie was->ವೆಂಬುದೇ ಭಾವನೆ", lambda s: "ವೆಂಬುದೇ ಭಾವನೆ" in s),
    ("ಮಹಾವಿರ್ದ್ಯಾ->ಮಹಾವಿದ್ವಾನ್", lambda s: "ಮಹಾವಿದ್ವಾನ್" in s),
    ("ಪರಿತಪ್ಪ->ಪರಿತಪ್ತ", lambda s: "ಪರಿತಪ್ತ" in s),
    ("ನಿಗಮಾನ್ಯ->ನಿಗಮಾನ್ತ/ನಿಗಮಾಂತ", lambda s: "ನಿಗಮಾನ್ತ" in s or "ನಿಗಮಾಂತ-" in s or "ನಿಗಮಾಂತ " in s),
    ("ನಿರಚಯ್ಯ->ವಿರಚಯ್ಯ", lambda s: "ವಿರಚಯ್ಯ" in s),
    ("ವಾಜಿವಕ್ಕ->ವಾಜಿವಕ್ತ್ರ", lambda s: "ವಾಜಿ-ವಕ್ತ್ರ" in s or "ವಾಜಿವಕ್ತ್ರ" in s),
    ("ತ್ರಿಸ್ತೋತಸ->ತ್ರಿಸ್ರೋತಸ", lambda s: "ತ್ರಿ-ಸ್ರೋತಸ" in s or "ತ್ರಿಸ್ರೋತಸ" in s),
    ("ಸುಪ ಸಿದ್ಧ->ಸುಪ್ರಸಿದ್ಧ", lambda s: "ಸುಪ್ರಸಿದ್ಧ" in s),
    ("ವರದಾಚಾರರು->ವರದಾಚಾರ್ಯರು", lambda s: "ವರದಾಚಾರ್ಯರು" in s),
    ("ರಂಗಾಚಾರರು->ರಂಗಾಚಾರ್ಯರು", lambda s: "ರಂಗಾಚಾರ್ಯರು" in s),
  ],
  "te": [
    ("అథచాస్యాద ర్శా౯->అథచాస్యాదర్శాన్", lambda s: ("అథచాస్యాదర్శాన్" in s or "అథ చాస్యాదర్శాన్" in s or "అథ చాస్యా[[దర్శా౯|దర్శాన్]]" in s or "అథ చాస్యాదర్శా[[౯|న్]]" in s)),
    ("సాహ్యమస్మిక్->అస్మిన్", lambda s: "అస్మిన్" in s),
    ("పుత్త్రియ౯->పుత్రీయన్", lambda s: "పుత్రీయన్" in s),
    ("కారస్సక్->కారస్సన్/సన్", lambda s: ("మానవాకారస్ సన్" in s or "మానవాకారస్సన్" in s or "|సన్" in s)),
    ("పశ్చికాల->పఞ్చకాల", lambda s: ("పఞ్చ-కాల" in s or "పాఞ్చకాల" in s or "పఞ్చకాల" in s)),
    ("ఆహ్నికగ్రస్ధి->గ్రన్థో", lambda s: "గ్రన్థో" in s),
    ("త్రో ధివత్సరే->క్రోధి", lambda s: "క్రోధి" in s),
    ("బహ పూజ->బహవో", lambda s: "బహవో" in s),
    ("పణ్ణిత ప్రకాజ్ఞానం->పణ్డిత-ప్రకాణ్డానాం", lambda s: "పణ్డిత" in s and "ప్రకాణ్డానాం" in s),
    ("తర్షీదానీమేన->తర్హీదానీమ్", lambda s: "తర్హీదానీ" in s),
  ],
  "kane": [
    ("akrtistu->ākṛtis tu", lambda s: "ākṛtis" in s),
    ("MImimsa->Mīmāṁsā", lambda s: "Mīmāṁsā" in s or "Mīmāṃsā" in s),
    ("घातिक 4400->वार्तिक 44", lambda s: "वार्तिक 44" in s),
    ("महाभाग्य->महाभाष्य", lambda s: "महाभाष्य" in s or "महा-भाष्य" in s),
    ("आरोप मटाकपालं->आग्नेयमष्टाकपालं", lambda s: "आग्नेय" in s and "अष्टाकपाल" in s),
    ("विष्फद्विकारश्च->स्विष्टकृद्-विकारश् च", lambda s: "स्विष्टकृ" in s),
    ("सावल्यते->सङ्कर्षे वक्ष्यते", lambda s: "सङ्कर्षे वक्ष्यते" in s),
    ("शपर onx.4.32->शबर on X. 4. 32", lambda s: "शबर on X. 4. 32" in s),
    ("BORI_Irof_removed", lambda s: "[[Irof" in s or "Irof" not in s),
    ("BORI_diwBodo_ISO_OZI_removed", lambda s: "[[diw" in s or "diw. Bodo" not in s),
  ],
}


def main() -> int:
  models = sorted({re.sub(r"_(sa|kn_deva|ta_deva|kn|te|kane)\.md$", "", p.name) for p in OUT_DIR.glob("*.md") if not p.name.startswith("prompt_")})
  langs = ["sa", "kn_deva", "ta_deva", "kn", "te", "kane"]
  print(f"{'Model/Tier':30s} | " + " | ".join(f"{l:10s}" for l in langs))
  print("-" * 112)
  for m in models:
    cells = []
    for l in langs:
      fp = OUT_DIR / f"{m}_{l}.md"
      if not fp.is_file():
        cells.append(f"{'—':10s}")
        continue
      body = strip_fence(fp.read_text(encoding="utf-8"))
      rep = validate_proofread_markdown(body, ignore_html_tags=("details", "summary"), ignore_unspaced_page_markers=True, strict_markers=True)
      flat = re.sub(r"[-\s]+", "", re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", body))
      hits = sum(1 for _, fn in CHECKS[l] if fn(body) or fn(flat))
      tot = len(CHECKS[l])
      ok_ch = "✓" if rep["ok"] else "✗"
      cells.append(f"{hits:2d}/{tot:<2d} {ok_ch:<4s}")
    print(f"{m:30s} | " + " | ".join(cells))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
