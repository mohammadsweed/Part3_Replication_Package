"""
CCSW 325 - Part #3: Dataset Curation & Cleaning Script
Fetches real Python functions from the official CodeXGLUE CodeSearchNet-Python
benchmark via Hugging Face Datasets Server, validates syntax via Python AST,
strips comments/docstrings from input code, and stratifies 60 clean functions
across Short (5-15 LOC), Medium (16-35 LOC), and Complex (36-70 LOC) tiers.
"""
import ast
import csv
import io
import json
import re
import tokenize
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
BASE_URL = "https://datasets-server.huggingface.co/rows"

def fetch_rows(split: str, offset: int, length: int = 100):
    url = f"{BASE_URL}?dataset=google/code_x_glue_ct_code_to_text&config=python&split={split}&offset={offset}&length={length}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [r["row"] for r in data.get("rows", [])]

def strip_docstring_and_comments(code: str) -> str:
    """Remove the function's docstring and inline comments while keeping valid Python."""
    tree = ast.parse(code)
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ""
    fn = tree.body[0]
    if (fn.body and isinstance(fn.body[0], ast.Expr)
            and isinstance(fn.body[0].value, ast.Constant)
            and isinstance(fn.body[0].value.value, str)):
        fn.body = fn.body[1:]
    if not fn.body:
        return ""
    return ast.unparse(tree)

def clean_first_sentence(doc: str) -> str:
    doc = re.sub(r"\s+", " ", (doc or "").strip())
    # Remove leading type hints like "str->list"
    doc = re.sub(r"^[a-zA-Z0-9_\[\],\s]+->\s*[a-zA-Z0-9_\[\],\s]+\s+", "", doc)
    # Extract first sentence
    m = re.split(r"(?<=[.!?])\s+", doc)
    first = m[0].strip() if m else doc
    return first

def is_clean_english(text: str) -> bool:
    if not text or len(text.split()) < 5 or len(text.split()) > 45:
        return False
    # Mostly ASCII printable
    ascii_ratio = sum(32 <= ord(c) < 127 for c in text) / max(1, len(text))
    if ascii_ratio < 0.95:
        return False
    if any(tok in text.lower() for tok in ["todo", "fixme", "http://", "https://", ">>>"]):
        return False
    return True

def main():
    out_dir = Path("artifacts/file_generation/ttl=63d/intermediate/rep_pkg/dataset")
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets = {"Short": [], "Medium": [], "Complex": []}
    seen_funcs = set()

    for offset in range(0, 1200, 100):
        if all(len(v) >= 20 for v in buckets.values()):
            break
        rows = fetch_rows("test", offset, 100)
        for row in rows:
            fname = row.get("func_name", "")
            if not fname or "test" in fname.lower() or fname in seen_funcs:
                continue
            raw_code = row.get("code", "")
            raw_doc = row.get("docstring", "")
            first_doc = clean_first_sentence(raw_doc)
            if not is_clean_english(first_doc):
                continue
            try:
                clean_code = strip_docstring_and_comments(raw_code)
                if not clean_code:
                    continue
                ast.parse(clean_code)
            except Exception:
                continue

            loc = len([ln for ln in clean_code.splitlines() if ln.strip()])
            if 5 <= loc <= 15:
                tier = "Short"
            elif 16 <= loc <= 35:
                tier = "Medium"
            elif 36 <= loc <= 70:
                tier = "Complex"
            else:
                continue

            if len(buckets[tier]) < 20:
                seen_funcs.add(fname)
                buckets[tier].append({
                    "id": f"PY-{tier[0]}-{len(buckets[tier])+1:02d}",
                    "repo": row.get("repo", ""),
                    "func_name": fname,
                    "url": row.get("url", ""),
                    "complexity_tier": tier,
                    "loc": loc,
                    "code_without_comments": clean_code,
                    "reference_summary": first_doc,
                    "reference_full_docstring": raw_doc.strip(),
                })

    dataset = buckets["Short"] + buckets["Medium"] + buckets["Complex"]
    print("Curated counts:", {k: len(v) for k, v in buckets.items()}, "Total:", len(dataset))
    assert len(dataset) == 60, f"Expected 60 functions, got {len(dataset)}"

    with open(out_dir / "csn_python_60.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    with open(out_dir / "csn_python_60.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dataset[0].keys()))
        writer.writeheader()
        writer.writerows(dataset)

    # Also fetch 150 clean training functions for the IR retrieval baseline (no test leakage)
    train_pool = []
    for offset in [0, 100, 200]:
        for row in fetch_rows("train", offset, 100):
            if len(train_pool) >= 150:
                break
            raw_code = row.get("code", "")
            first_doc = clean_first_sentence(row.get("docstring", ""))
            if not is_clean_english(first_doc):
                continue
            try:
                clean_code = strip_docstring_and_comments(raw_code)
                if clean_code:
                    train_pool.append({
                        "func_name": row.get("func_name", ""),
                        "code_without_comments": clean_code,
                        "reference_summary": first_doc,
                    })
            except Exception:
                continue
    with open(out_dir / "csn_python_train_pool_150.json", "w", encoding="utf-8") as f:
        json.dump(train_pool, f, indent=2, ensure_ascii=False)
    print("Saved training pool:", len(train_pool))

if __name__ == "__main__":
    main()
