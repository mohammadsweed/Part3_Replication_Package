"""
CCSW 325 - Part #3: Automated Multi-LLM Experiment Runner (v2)
Features:
  - Live per-call progress printing
  - Incremental CSV saving after every single call (never loses progress)
  - Auto-resume: skips already completed (id, model, prompt) rows
  - Free-tier rate-limit pacing (--delay 4.5s default) & 30s timeout

Usage (Windows PowerShell):
  $env:GEMINI_API_KEY="YOUR_KEY"
  python scripts/run_llm_experiments.py --models gemini-3.5-flash-lite --limit 60
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

P1_ZERO_SHOT = (
    "Generate a concise, accurate one-sentence Python docstring summarizing "
    "the functionality and purpose of the following function. Return only the "
    "comment text:\n\n{code}"
)

P2_FEW_SHOT_HEADER = """Here are three Python function-docstring examples:

Example 1:
def parse_port(value):
    port = int(value)
    if not (1 <= port <= 65535):
        raise ValueError("Invalid port")
    return port
Docstring: Parse and validate a TCP/UDP network port number from a string or integer.

Example 2:
def chunk_list(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]
Docstring: Split a sequence into consecutive fixed-size chunks.

Example 3:
def safe_read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return default
Docstring: Load JSON data from a file path, returning a fallback value on I/O or parse errors.

Following the same style, write a concise docstring for:
{code}
Docstring:"""

P3_STRUCTURED_PEP257 = (
    "Analyze the inputs, core logic, edge cases, and return value of the "
    "function below, then output only a PEP 257 docstring with a one-sentence "
    "summary followed by concise Args: and Returns: lines:\n\n{code}"
)

PROMPTS = {
    "P1_ZeroShot": P1_ZERO_SHOT,
    "P2_FewShot": P2_FEW_SHOT_HEADER,
    "P3_PEP257": P3_STRUCTURED_PEP257,
}

FIELDNAMES = [
    "id", "complexity_tier", "model", "prompt",
    "latency_ms", "reference_summary", "generated_comment", "error",
]

_GEMINI_CLIENT = None
_OPENAI_CLIENT = None

def call_openai(model: str, prompt: str) -> str:
    global _OPENAI_CLIENT
    if _OPENAI_CLIENT is None:
        from openai import OpenAI
        _OPENAI_CLIENT = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=30.0)
    resp = _OPENAI_CLIENT.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        top_p=0.95,
        max_tokens=150,
    )
    return resp.choices[0].message.content.strip()

def call_gemini(model: str, prompt: str) -> str:
    global _GEMINI_CLIENT
    from google import genai
    from google.genai import types
    if _GEMINI_CLIENT is None:
        _GEMINI_CLIENT = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(timeout=30000),
        )
    resp = _GEMINI_CLIENT.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1, top_p=0.95, max_output_tokens=150
        ),
    )
    return (resp.text or "").strip()

def call_ollama(model: str, prompt: str) -> str:
    import urllib.request
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "top_p": 0.95, "num_predict": 150},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8")).get("response", "").strip()

def dispatch(model: str, prompt: str) -> str:
    if model.startswith("gpt-"):
        return call_openai(model, prompt)
    if model.startswith("gemini-"):
        return call_gemini(model, prompt)
    return call_ollama(model, prompt)

def load_completed(out_path: Path):
    done = set()
    if not out_path.exists():
        return done
    with open(out_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("generated_comment") and not row.get("error"):
                done.add((row["id"], row["model"], row["prompt"]))
    return done

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gemini-3.5-flash-lite"])
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--delay", type=float, default=4.5, help="Seconds to wait between API calls")
    ap.add_argument("--out", default=str(BASE / "results/llm_experiment_results.csv"))
    ap.add_argument("--fresh", action="store_true", help="Overwrite CSV instead of resuming")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(BASE / "dataset/csn_python_60.json", encoding="utf-8") as f:
        dataset = json.load(f)[:args.limit]

    if args.fresh and out_path.exists():
        out_path.unlink()

    completed = load_completed(out_path)
    write_header = not out_path.exists() or out_path.stat().st_size == 0

    total = len(dataset) * len(args.models) * len(PROMPTS)
    step = 0
    print(f"Starting run: {total} total calls ({len(completed)} already completed, skipping them).")

    with open(out_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
            f.flush()

        for item in dataset:
            for model in args.models:
                for pname, template in PROMPTS.items():
                    step += 1
                    key = (item["id"], model, pname)
                    if key in completed:
                        print(f"[{step}/{total}] {item['id']} | {pname} -> SKIP (already saved)")
                        continue

                    prompt = template.format(code=item["code_without_comments"])
                    t0 = time.perf_counter()
                    try:
                        output = dispatch(model, prompt)
                        err = ""
                        status = "OK"
                    except Exception as exc:
                        output = ""
                        err = str(exc)
                        status = f"ERR: {err[:70]}"
                    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

                    writer.writerow({
                        "id": item["id"],
                        "complexity_tier": item["complexity_tier"],
                        "model": model,
                        "prompt": pname,
                        "latency_ms": latency_ms,
                        "reference_summary": item["reference_summary"],
                        "generated_comment": output,
                        "error": err,
                    })
                    f.flush()
                    print(f"[{step}/{total}] {item['id']} | {pname} -> {status} ({latency_ms}ms)", flush=True)

                    if args.delay > 0 and step < total:
                        time.sleep(args.delay)

    print(f"Done! Results saved to {out_path}")

if __name__ == "__main__":
    main()