"""Kaggle GPU benchmark for BharatGen Patram vision/OCR models on the 15-page Indic OCR suite.

Evaluates sequentially (in isolated child subprocesses with pinned transformers versions):
  1. bharatgenai/Patram1.5-7B (7.8B, Apache-2.0, transformers==4.57.6)
  2. bharatgenai/patram-7b-instruct@patram1.2 (7B, Apache-2.0, transformers==4.50.3)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

OUT_JSONL = Path("/kaggle/working/bharatgen_ocr_eval.jsonl")
TOKEN_PATH = Path("/kaggle/working/.hf_token")
IN_DIR = Path("/kaggle/input")


def load_hf_token() -> str | None:
  if TOKEN_PATH.is_file():
    tok = TOKEN_PATH.read_text(encoding="utf-8").strip()
    if tok:
      return tok
  return os.environ.get("HF_TOKEN") or None


def clean_plain(text: str) -> str:
  text = "".join(ch for ch in text if ord(ch) >= 32 or ch in "\n\r\t")
  return re.sub(r"\n{3,}", "\n\n", text).strip()


def log_row(fh, rec: dict) -> None:
  fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
  fh.flush()


def get_done_pairs(out_jsonl: Path) -> set[tuple[str, str]]:
  done: set[tuple[str, str]] = set()
  if not out_jsonl.is_file():
    return done
  for line in out_jsonl.read_text(encoding="utf-8").splitlines():
    if not line.strip():
      continue
    try:
      r = json.loads(line)
      if r.get("status") == "ok" and r.get("model") and r.get("file"):
        done.add((r["model"], r["file"]))
    except Exception:
      pass
  return done


def load_patram15_processor(model_id: str, hf_token: str | None):
  import transformers
  from huggingface_hub import hf_hub_download
  from transformers import AutoTokenizer
  from transformers.dynamic_module_utils import get_class_from_dynamic_module

  print(f"[{model_id}] transformers={transformers.__version__}", flush=True)
  proc_cls = get_class_from_dynamic_module("processing_patram15.Patram15Processor", model_id, token=hf_token)
  img_proc_cls = get_class_from_dynamic_module("image_processing_patram15.Patram15ImageProcessor", model_id, token=hf_token)
  vid_proc_cls = get_class_from_dynamic_module("video_processing_patram15.Patram15VideoProcessor", model_id, token=hf_token)
  tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=hf_token)
  img_proc = img_proc_cls.from_pretrained(model_id, trust_remote_code=True, token=hf_token)
  vid_proc = vid_proc_cls.from_pretrained(model_id, trust_remote_code=True, token=hf_token)
  cfg_path = hf_hub_download(model_id, "processor_config.json", token=hf_token)
  cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
  kwargs = {
    k: cfg[k]
    for k in (
      "image_use_col_tokens",
      "use_single_crop_col_tokens",
      "use_single_crop_start_token",
      "video_use_col_tokens",
      "use_frame_special_tokens",
    )
    if k in cfg
  }
  if tok.chat_template is None:
    try:
      ct_path = hf_hub_download(model_id, "chat_template.jinja", token=hf_token)
      tok.chat_template = Path(ct_path).read_text(encoding="utf-8")
    except Exception:
      pass
  processor = proc_cls(image_processor=img_proc, video_processor=vid_proc, tokenizer=tok, chat_template=tok.chat_template, **kwargs)
  print(f"[{model_id}] Processor loaded: {type(processor).__name__}", flush=True)
  return processor


def load_patram12_processor(repo_id: str, revision: str, hf_token: str | None):
  import transformers
  from transformers import AutoTokenizer
  from transformers.dynamic_module_utils import get_class_from_dynamic_module

  print(f"[{repo_id}@{revision}] transformers={transformers.__version__}", flush=True)
  proc_cls = get_class_from_dynamic_module("preprocessing_patram1_1.Patram1_1Processor", repo_id, revision=revision, token=hf_token)
  img_proc_cls = get_class_from_dynamic_module("image_preprocessing_patram1_1.Patram1_1ImageProcessor", repo_id, revision=revision, token=hf_token)
  tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, trust_remote_code=True, token=hf_token)
  img_proc = img_proc_cls.from_pretrained(repo_id, revision=revision, trust_remote_code=True, token=hf_token)
  processor = proc_cls(image_processor=img_proc, tokenizer=tok)
  print(f"[{repo_id}@{revision}] Processor loaded: {type(processor).__name__}", flush=True)
  return processor


def run_patram15_worker() -> None:
  import torch
  from PIL import Image
  from transformers import AutoModelForImageTextToText

  model_id = "bharatgenai/Patram1.5-7B"
  hf_token = load_hf_token()
  imgs = sorted(IN_DIR.rglob("*.png"))
  print(f"[{model_id}] Found {len(imgs)} images; GPUs={torch.cuda.device_count()}", flush=True)
  for gi in range(torch.cuda.device_count()):
    print(f"  GPU {gi}: {torch.cuda.get_device_name(gi)} cap={torch.cuda.get_device_capability(gi)}", flush=True)

  dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
  print(f"[{model_id}] Loading with dtype={dtype} ...", flush=True)
  t_load = time.monotonic()
  processor = load_patram15_processor(model_id, hf_token)
  model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    trust_remote_code=True,
    torch_dtype=dtype,
    device_map="auto",
    offload_folder="/tmp/offload_p15",
    token=hf_token,
  ).eval()
  load_s = time.monotonic() - t_load
  print(f"[{model_id}] Loaded in {load_s:.1f}s", flush=True)

  done = get_done_pairs(OUT_JSONL)
  prompt = "Extract all text from this page."
  first_dev = next(model.parameters()).device

  with OUT_JSONL.open("a", encoding="utf-8") as fh:
    for img_p in imgs:
      if (model_id, img_p.name) in done:
        print(f"  {img_p.name}: already done, skipping", flush=True)
        continue
      t0 = time.monotonic()
      try:
        im = Image.open(img_p).convert("RGB")
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        text_in = processor.tokenizer.apply_chat_template(
          [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=text_in, images=[im], return_tensors="pt").to(first_dev)
        with torch.inference_mode():
          out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
        raw = processor.post_process_image_text_to_text(out[:, inputs["input_ids"].shape[1]:])[0].strip()
        txt = clean_plain(raw)
        dt = time.monotonic() - t0
        print(f"  {img_p.name}: {dt:.1f}s, len={len(txt)}", flush=True)
        log_row(fh, {
          "model": model_id,
          "file": img_p.name,
          "status": "ok",
          "load_s": round(load_s, 1),
          "elapsed_s": round(dt, 1),
          "text": txt,
          "raw": raw,
        })
      except Exception as e:
        dt = time.monotonic() - t0
        print(f"  {img_p.name}: ERR {e}", flush=True)
        log_row(fh, {
          "model": model_id,
          "file": img_p.name,
          "status": "error",
          "elapsed_s": round(dt, 1),
          "error": traceback.format_exc(),
        })
      gc.collect()
      if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_patram12_worker() -> None:
  import torch
  from PIL import Image
  from transformers import AutoModelForCausalLM, GenerationConfig

  repo_id = "bharatgenai/patram-7b-instruct"
  revision = "patram1.2"
  model_label = f"{repo_id}@{revision}"
  hf_token = load_hf_token()
  imgs = sorted(IN_DIR.rglob("*.png"))
  print(f"[{model_label}] Found {len(imgs)} images; GPUs={torch.cuda.device_count()}", flush=True)

  dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
  print(f"[{model_label}] Loading with dtype={dtype} ...", flush=True)
  t_load = time.monotonic()
  processor = load_patram12_processor(repo_id, revision, hf_token)
  model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    revision=revision,
    trust_remote_code=True,
    torch_dtype=dtype,
    device_map="auto",
    offload_folder="/tmp/offload_p12",
    token=hf_token,
  ).eval()
  load_s = time.monotonic() - t_load
  print(f"[{model_label}] Loaded in {load_s:.1f}s", flush=True)

  done = get_done_pairs(OUT_JSONL)
  prompt = "Question: Extract all text from this page verbatim. Answer based on the image."
  first_dev = next(model.parameters()).device

  with OUT_JSONL.open("a", encoding="utf-8") as fh:
    for img_p in imgs:
      if (model_label, img_p.name) in done:
        print(f"  {img_p.name}: already done, skipping", flush=True)
        continue
      t0 = time.monotonic()
      try:
        im = Image.open(img_p).convert("RGB")
        inputs = processor.process(images=[im], text=prompt)
        inputs = {
          k: (v.to(first_dev).to(model.dtype) if torch.is_floating_point(v) else v.to(first_dev)).unsqueeze(0)
          for k, v in inputs.items()
        }
        in_len = int(inputs["input_ids"].size(1))
        max_new = max(256, min(2048, 4096 - in_len - 32))
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=True, dtype=dtype):
          output = model.generate_from_batch(
            inputs,
            GenerationConfig(max_new_tokens=max_new, do_sample=False, stop_strings="<|endoftext|>"),
            tokenizer=processor.tokenizer,
          )
        generated = output[0, in_len:]
        raw = processor.tokenizer.decode(generated, skip_special_tokens=True)
        txt = clean_plain(raw)
        dt = time.monotonic() - t0
        print(f"  {img_p.name}: {dt:.1f}s, len={len(txt)}", flush=True)
        log_row(fh, {
          "model": model_label,
          "file": img_p.name,
          "status": "ok",
          "load_s": round(load_s, 1),
          "elapsed_s": round(dt, 1),
          "text": txt,
          "raw": raw,
        })
      except Exception as e:
        dt = time.monotonic() - t0
        print(f"  {img_p.name}: ERR {e}", flush=True)
        log_row(fh, {
          "model": model_label,
          "file": img_p.name,
          "status": "error",
          "elapsed_s": round(dt, 1),
          "error": traceback.format_exc(),
        })
      gc.collect()
      if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--worker", choices=["patram15", "patram12"], default=None)
  args = ap.parse_args()

  if args.worker == "patram15":
    run_patram15_worker()
    return
  if args.worker == "patram12":
    run_patram12_worker()
    return

  try:
    subprocess.check_call(["nvidia-smi"])
    print("\n=== Phase 1: bharatgenai/Patram1.5-7B ===", flush=True)
    subprocess.check_call([
      sys.executable, "-m", "pip", "install", "-q", "-U",
      "transformers==4.57.6", "accelerate", "einops", "pillow", "huggingface_hub",
    ])
    subprocess.run([sys.executable, __file__, "--worker", "patram15"], check=False)

    print("\n=== Phase 2: bharatgenai/patram-7b-instruct@patram1.2 ===", flush=True)
    subprocess.check_call([
      sys.executable, "-m", "pip", "install", "-q", "-U",
      "transformers==4.50.3", "accelerate", "einops", "pillow", "huggingface_hub",
    ])
    subprocess.run([sys.executable, __file__, "--worker", "patram12"], check=False)
  finally:
    if TOKEN_PATH.is_file():
      try:
        TOKEN_PATH.unlink()
      except Exception:
        pass


if __name__ == "__main__":
  main()
