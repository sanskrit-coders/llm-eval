"""Kaggle T4 GPU benchmark for open-weights Indic & multi-script OCR models (15 pages).

Evaluates sequentially on T4 (freeing VRAM between models, flushing per page):
  1. krutrim-ai-labs/Chitrapathak-2 (3B, Qwen2.5-VL Indic OCR)
  2. zai-org/GLM-OCR (0.9B, MIT)
  3. buddhist-nlp/mitra-sanskrit-ocr (0.7B, Surya-OCR-2 Sanskrit/IAST fine-tune)
  4. datalab-to/surya-ocr-2.5 (0.7B, Surya 2.5)
"""
from __future__ import annotations

import gc
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

subprocess.check_call([
  sys.executable, "-m", "pip", "install", "-q", "-U",
  "transformers>=5.18", "accelerate", "huggingface_hub", "pillow", "numpy", "beautifulsoup4",
])

import torch
from bs4 import BeautifulSoup
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "gpus:", torch.cuda.device_count(), flush=True)
for gi in range(torch.cuda.device_count()):
  print(f"  GPU {gi}: {torch.cuda.get_device_name(gi)} cap={torch.cuda.get_device_capability(gi)}", flush=True)

DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 7) else torch.float16
IN_DIR = Path("/kaggle/input")
IMGS = sorted(IN_DIR.rglob("*.png"))
print("Found images:", [p.name for p in IMGS], flush=True)
OUT_JSONL = Path("/kaggle/working/indic_ocr_eval.jsonl")


def log_row(fh, rec: dict) -> None:
  fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
  fh.flush()


def resize_max_pixels(im: Image.Image, max_pixels: int = 1_800_000, mult: int = 32) -> Image.Image:
  w, h = im.size
  if w * h > max_pixels:
    scale = (max_pixels / float(w * h)) ** 0.5
    nw = max(mult, int(round(w * scale / mult)) * mult)
    nh = max(mult, int(round(h * scale / mult)) * mult)
    return im.resize((nw, nh), Image.Resampling.LANCZOS)
  return im


def clean_plain(text: str) -> str:
  text = "".join(ch for ch in text if ord(ch) >= 32 or ch in "\n\r\t")
  text = re.sub(r"(&#x[0-9A-Fa-f]+;?\s*){4,}", " ", text)
  return re.sub(r"\n{3,}", "\n\n", text).strip()


def html_to_plain(html_str: str) -> str:
  # Strip Surya 2.5 special layout/bbox tokens like <|Text|><|38|><|57|><|933|><|118|>
  cleaned_html = re.sub(r"<\|[^|>]*\|>", "\n", html_str)
  soup = BeautifulSoup(cleaned_html, "html.parser")
  blocks = soup.find_all("div")
  if blocks:
    lines = [b.get_text(" ", strip=True) for b in blocks if b.get_text(" ", strip=True)]
    text = "\n\n".join(lines)
  else:
    text = soup.get_text("\n", strip=True)
  return clean_plain(text)


def run_chitrapathak2(fh) -> None:
  model_id = "krutrim-ai-labs/Chitrapathak-2"
  print(f"\n=== [{model_id}] ===", flush=True)
  t_load = time.monotonic()
  model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()
  processor = AutoProcessor.from_pretrained(model_id)
  load_s = time.monotonic() - t_load
  print(f"[{model_id}] Loaded in {load_s:.1f}s", flush=True)
  prompt = "Perform OCR on this image and transcribe all visible text exactly as it appears."
  for img_p in IMGS:
    t0 = time.monotonic()
    try:
      im = resize_max_pixels(Image.open(img_p).convert("RGB"), max_pixels=1_600_000, mult=28)
      msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]},
      ]
      text_in = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
      inputs = processor(text=[text_in], images=[im], padding=True, return_tensors="pt").to(model.device)
      with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=3072, do_sample=False)
      raw = processor.batch_decode([o[len(inp):] for inp, o in zip(inputs.input_ids, out)], skip_special_tokens=True)[0]
      txt = clean_plain(raw)
      dt = time.monotonic() - t0
      print(f"  {img_p.name}: {dt:.1f}s, len={len(txt)}", flush=True)
      log_row(fh, {"model": model_id, "file": img_p.name, "status": "ok", "load_s": round(load_s, 1), "elapsed_s": round(dt, 1), "text": txt, "raw": raw})
    except Exception as e:
      dt = time.monotonic() - t0
      print(f"  {img_p.name}: ERR {e}", flush=True)
      log_row(fh, {"model": model_id, "file": img_p.name, "status": "error", "elapsed_s": round(dt, 1), "error": traceback.format_exc()})
    gc.collect()
    torch.cuda.empty_cache()
  del model, processor
  gc.collect()
  torch.cuda.empty_cache()


def run_glm_ocr(fh) -> None:
  model_id = "zai-org/GLM-OCR"
  print(f"\n=== [{model_id}] ===", flush=True)
  t_load = time.monotonic()
  model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=DTYPE, device_map="auto").eval()
  processor = AutoProcessor.from_pretrained(model_id)
  load_s = time.monotonic() - t_load
  print(f"[{model_id}] Loaded in {load_s:.1f}s", flush=True)
  for img_p in IMGS:
    t0 = time.monotonic()
    try:
      im = resize_max_pixels(Image.open(img_p).convert("RGB"), max_pixels=1_600_000, mult=28)
      msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "Text Recognition:"}]}]
      inputs = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
      inputs.pop("token_type_ids", None)
      with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=3072, do_sample=False)
      raw = processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
      txt = clean_plain(raw)
      dt = time.monotonic() - t0
      print(f"  {img_p.name}: {dt:.1f}s, len={len(txt)}", flush=True)
      log_row(fh, {"model": model_id, "file": img_p.name, "status": "ok", "load_s": round(load_s, 1), "elapsed_s": round(dt, 1), "text": txt, "raw": raw})
    except Exception as e:
      dt = time.monotonic() - t0
      print(f"  {img_p.name}: ERR {e}", flush=True)
      log_row(fh, {"model": model_id, "file": img_p.name, "status": "error", "elapsed_s": round(dt, 1), "error": traceback.format_exc()})
    gc.collect()
    torch.cuda.empty_cache()
  del model, processor
  gc.collect()
  torch.cuda.empty_cache()


def run_surya_family(fh, model_id: str, max_new_tokens: int = 3072) -> None:
  print(f"\n=== [{model_id}] ===", flush=True)
  t_load = time.monotonic()
  model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=DTYPE).to("cuda:0").eval()
  processor = AutoProcessor.from_pretrained(model_id)
  load_s = time.monotonic() - t_load
  print(f"[{model_id}] Loaded in {load_s:.1f}s", flush=True)
  prompt = "OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000)."
  for img_p in IMGS:
    t0 = time.monotonic()
    try:
      im = resize_max_pixels(Image.open(img_p).convert("RGB"), max_pixels=1_800_000, mult=32)
      msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
      try:
        inputs = processor.apply_chat_template(
          msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False
        ).to("cuda:0")
      except TypeError:
        inputs = processor.apply_chat_template(
          msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to("cuda:0")
      with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
      raw = processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
      txt = html_to_plain(raw)
      dt = time.monotonic() - t0
      print(f"  {img_p.name}: {dt:.1f}s, len={len(txt)} (raw={len(raw)})", flush=True)
      log_row(fh, {"model": model_id, "file": img_p.name, "status": "ok", "load_s": round(load_s, 1), "elapsed_s": round(dt, 1), "text": txt, "raw": raw})
    except Exception as e:
      dt = time.monotonic() - t0
      print(f"  {img_p.name}: ERR {e}", flush=True)
      log_row(fh, {"model": model_id, "file": img_p.name, "status": "error", "elapsed_s": round(dt, 1), "error": traceback.format_exc()})
    gc.collect()
    torch.cuda.empty_cache()
  del model, processor
  gc.collect()
  torch.cuda.empty_cache()


def main() -> None:
  with OUT_JSONL.open("w", encoding="utf-8") as fh:
    for fn in (
      lambda: run_chitrapathak2(fh),
      lambda: run_glm_ocr(fh),
      lambda: run_surya_family(fh, "buddhist-nlp/mitra-sanskrit-ocr", max_new_tokens=3072),
      lambda: run_surya_family(fh, "datalab-to/surya-ocr-2.5", max_new_tokens=3072),
    ):
      try:
        fn()
      except Exception:
        traceback.print_exc()


if __name__ == "__main__":
  main()
