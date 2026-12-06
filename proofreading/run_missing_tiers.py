import json, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OUT_DIR = Path("/tmp/opencode/model_eval/outputs")
langs = {l: Path(f"/tmp/opencode/model_eval/{l}.md").read_text() for l in ("sa", "kn", "ta")}

tasks = [
    ("gemini-4-hydrogen", "xhigh", "sa"),
    ("gemini-4-hydrogen", "xhigh", "kn"),
    ("gemini-4-hydrogen", "xhigh", "ta"),
    ("gemini-4-neon", "high", "sa"),
    ("gemini-4-neon", "high", "kn"),
    ("gemini-4-neon", "high", "ta"),
    ("gemini-4-neon", "xhigh", "sa"),
    ("gemini-4-neon", "xhigh", "kn"),
    ("gemini-4-neon", "xhigh", "ta"),
]

def run_one(t):
    model, effort, lang = t
    prompt = (OUT_DIR / f"prompt_{lang}.txt").read_text()
    t0 = time.time()
    cmd = [
        "systemd-run", "--user", "--scope", "-p", "MemoryMax=4G",
        "env", "GOMEMLIMIT=3500MiB",
        "/opt/ai/antigravity/bin/agy",
        "-p", prompt,
        "--disable-slash-commands",
        "--model", model,
        "--effort", effort,
        "--output-format", "json",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    dt = time.time() - t0
    resp, usage, status = "", {}, f"rc={p.returncode}"
    for line in reversed(p.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{"):
            try:
                d = json.loads(s)
                resp = d.get("response", "")
                usage = d.get("usage", {})
                status = d.get("status", status)
                break
            except Exception:
                pass
    (OUT_DIR / f"{model}_{effort}_{lang}.md").write_text(resp or p.stderr[-400:])
    print(f"[{model}#{effort} {lang}] status={status} {dt:.1f}s len={len(resp)} usage={usage}", flush=True)
    return {"model": model, "effort": effort, "lang": lang, "sec": round(dt, 2), "status": status, "usage": usage, "len": len(resp)}

results = []
with ThreadPoolExecutor(max_workers=2) as ex:
    for fut in as_completed([ex.submit(run_one, t) for t in tasks]):
        results.append(fut.result())

Path("/tmp/opencode/model_eval/missing_tiers_results.json").write_text(json.dumps(results, indent=2))
print("COMPLETED ALL 9 MISSING TIERS")
