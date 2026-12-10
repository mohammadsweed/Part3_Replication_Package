"""
CCSW 325 - Part #3: Local Automated Code Comment Generation & Evaluation
Runs three distinct automated Python comment generators on all 60 curated
CodeXGLUE CSN-Python functions:
  1. B1_SignatureTemplate: AST signature & identifier verb-phrase template
  2. B2_TFIDF_Retrieval:   Information-retrieval (TF-IDF cosine) nearest neighbor
  3. B3_AST_Structured:    AST control-flow & API-call structured PEP 257 generator
Computes smoothed BLEU-4, ROUGE-L, METEOR-style unigram F-score, TF-IDF Cosine
Similarity, PEP 257 Structural Compliance (0-5), Wilcoxon signed-rank tests,
and Spearman rank correlations.
"""
import ast
import csv
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

BASE = Path("artifacts/file_generation/ttl=63d/intermediate/rep_pkg")

def split_identifier(name: str):
    name = name.strip("_")
    parts = []
    for chunk in name.split("_"):
        if not chunk:
            continue
        sub = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", chunk)
        parts.extend([s.lower() for s in sub] if sub else [chunk.lower()])
    return parts

def tokenize_text(text: str):
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())

def tokenize_code(code: str):
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code)
    toks = []
    for r in raw:
        toks.extend(split_identifier(r))
    return toks

# --- Generator 1: Signature & Identifier Template ---
def gen_signature_template(code: str) -> str:
    tree = ast.parse(code)
    fn = tree.body[0]
    words = split_identifier(fn.name)
    action = " ".join(words) if words else "execute function"
    args = [a.arg for a in fn.args.args if a.arg != "self"]
    if args:
        arg_str = ", ".join(args[:4])
        return f"Perform {action} using {arg_str}."
    return f"Perform {action}."

# --- Generator 2: TF-IDF Retrieval (IR-Based) ---
class TFIDFRetriever:
    def __init__(self, train_pool):
        self.docs = [tokenize_code(item["code_without_comments"]) for item in train_pool]
        self.summaries = [item["reference_summary"] for item in train_pool]
        df = Counter()
        for doc in self.docs:
            for tok in set(doc):
                df[tok] += 1
        n = len(self.docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vecs = [self._vec(doc) for doc in self.docs]

    def _vec(self, toks):
        tf = Counter(toks)
        total = max(1, len(toks))
        v = {t: (c / total) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(val * val for val in v.values())) or 1.0
        return {t: val / norm for t, val in v.items()}

    def retrieve(self, code: str) -> str:
        q = self._vec(tokenize_code(code))
        best_idx, best_sim = 0, -1.0
        for i, v in enumerate(self.vecs):
            sim = sum(q[t] * v.get(t, 0.0) for t in q)
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        return self.summaries[best_idx]

# --- Generator 3: AST Structural + Semantic PEP 257 Summarizer ---
def gen_ast_structured(code: str) -> str:
    tree = ast.parse(code)
    fn = tree.body[0]
    words = split_identifier(fn.name)
    args = [a.arg for a in fn.args.args if a.arg != "self"]

    calls = []
    has_loop = False
    has_cond = False
    has_try = False
    has_return = False
    has_yield = False

    for node in ast.walk(fn):
        if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
            has_loop = True
        elif isinstance(node, ast.If):
            has_cond = True
        elif isinstance(node, ast.Try):
            has_try = True
        elif isinstance(node, ast.Return) and node.value is not None:
            has_return = True
        elif isinstance(node, (ast.Yield, ast.YieldFrom)):
            has_yield = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                calls.append(node.func.attr)
            elif isinstance(node.func, ast.Name):
                calls.append(node.func.id)

    verb_map = {
        "get": "Retrieve", "set": "Set", "is": "Check whether", "has": "Check if",
        "parse": "Parse", "load": "Load", "save": "Save", "write": "Write",
        "read": "Read", "find": "Find", "search": "Search for", "download": "Download",
        "convert": "Convert", "format": "Format", "validate": "Validate",
        "check": "Check", "create": "Create", "build": "Build", "compute": "Compute",
        "calc": "Calculate", "extract": "Extract", "filter": "Filter", "update": "Update",
        "delete": "Delete", "remove": "Remove", "init": "Initialize", "run": "Execute",
    }
    if words and words[0] in verb_map:
        lead = verb_map[words[0]]
        rest = " ".join(words[1:]) if len(words) > 1 else "target data"
        summary = f"{lead} {rest}"
    elif words:
        summary = f"Process {' '.join(words)}"
    else:
        summary = "Execute the Python function"

    details = []
    if args:
        details.append(f"given {', '.join(args[:3])}")
    if has_loop:
        details.append("by iterating over input elements")
    if has_cond:
        details.append("with conditional branching")
    if has_try:
        details.append("including exception handling")
    top_calls = [c for c, _ in Counter(calls).most_common(2) if not c.startswith("_")]
    if top_calls:
        details.append(f"using {', '.join(top_calls)}")

    first_line = summary + (" " + " ".join(details[:2]) if details else "") + "."
    parts = [first_line]
    if args:
        parts.append("Args: " + ", ".join(args[:4]) + ".")
    if has_yield:
        parts.append("Yields: Generated intermediate values.")
    elif has_return:
        parts.append("Returns: Computed result value.")
    return " ".join(parts)

# --- Evaluation Metrics ---
def smoothed_bleu4(ref: str, hyp: str) -> float:
    r = tokenize_text(ref)
    h = tokenize_text(hyp)
    if not h or not r:
        return 0.0
    precisions = []
    for n in range(1, 5):
        r_ng = Counter(tuple(r[i:i+n]) for i in range(max(0, len(r)-n+1)))
        h_ng = Counter(tuple(h[i:i+n]) for i in range(max(0, len(h)-n+1)))
        overlap = sum(min(c, r_ng[g]) for g, c in h_ng.items())
        total = max(1, len(h) - n + 1)
        # Add-1 smoothing (Chen & Cherry Method 1) for n > 1
        if n == 1:
            p = (overlap + 1e-9) / total
        else:
            p = (overlap + 1.0) / (total + 1.0)
        precisions.append(p)
    bp = 1.0 if len(h) > len(r) else math.exp(1.0 - len(r) / len(h))
    score = bp * math.exp(sum(0.25 * math.log(max(p, 1e-9)) for p in precisions))
    return round(score * 100.0, 2)

def rouge_l(ref: str, hyp: str) -> float:
    r = tokenize_text(ref)
    h = tokenize_text(hyp)
    if not r or not h:
        return 0.0
    m, n = len(r), len(h)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m):
        for j in range(n):
            if r[i] == h[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    prec = lcs / n
    rec = lcs / m
    beta = 1.2
    f = ((1 + beta**2) * prec * rec) / (rec + beta**2 * prec)
    return round(f * 100.0, 2)

def meteor_proxy(ref: str, hyp: str) -> float:
    r = tokenize_text(ref)
    h = tokenize_text(hyp)
    if not r or not h:
        return 0.0
    # Stemming proxy: prefix-5 match or exact match
    r_used = [False]*len(r)
    matches = 0
    for w in h:
        for i, rw in enumerate(r):
            if not r_used[i] and (w == rw or (len(w) >= 5 and len(rw) >= 5 and w[:5] == rw[:5])):
                r_used[i] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    p = matches / len(h)
    rec = matches / len(r)
    fmean = (10.0 * p * rec) / (rec + 9.0 * p)
    return round(fmean * 100.0, 2)

def cosine_sim(ref: str, hyp: str, idf: dict) -> float:
    rt = Counter(tokenize_text(ref))
    ht = Counter(tokenize_text(hyp))
    if not rt or not ht:
        return 0.0
    rv = {t: c * idf.get(t, 1.0) for t, c in rt.items()}
    hv = {t: c * idf.get(t, 1.0) for t, c in ht.items()}
    dot = sum(rv[t] * hv.get(t, 0.0) for t in rv)
    nr = math.sqrt(sum(v*v for v in rv.values()))
    nh = math.sqrt(sum(v*v for v in hv.values()))
    return round((dot / (nr * nh)) * 100.0, 2) if nr and nh else 0.0

def pep257_score(code: str, hyp: str) -> float:
    """Deterministic 0-5 PEP 257 structural compliance rubric."""
    tree = ast.parse(code)
    fn = tree.body[0]
    args = [a.arg for a in fn.args.args if a.arg != "self"]
    has_ret = any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn))
    score = 0.0
    s = (hyp or "").strip()
    if s and s[0].isupper() and s.endswith("."):
        score += 1.0  # Proper sentence capitalization & period
    words = s.split()
    if 6 <= len(words) <= 45:
        score += 1.0  # Concise length window
    first_w = words[0].lower() if words else ""
    if first_w in {"retrieve", "set", "check", "parse", "load", "save", "write", "read",
                   "find", "search", "download", "convert", "format", "validate",
                   "create", "build", "compute", "calculate", "extract", "filter",
                   "update", "delete", "remove", "initialize", "execute", "perform",
                   "process", "return", "generate", "get"}:
        score += 1.0  # Imperative mood (PEP 257)
    if not args or any(a.lower() in s.lower() for a in args):
        score += 1.0  # Parameter awareness
    if (not has_ret) or any(k in s.lower() for k in ["return", "yield", "args:"]):
        score += 1.0  # Return/structure awareness
    return round(score, 2)

def main():
    with open(BASE / "dataset/csn_python_60.json", encoding="utf-8") as f:
        dataset = json.load(f)
    with open(BASE / "dataset/csn_python_train_pool_150.json", encoding="utf-8") as f:
        train_pool = json.load(f)

    retriever = TFIDFRetriever(train_pool)

    # Build IDF over reference summaries for cosine similarity
    df = Counter()
    all_refs = [d["reference_summary"] for d in dataset] + [t["reference_summary"] for t in train_pool]
    for txt in all_refs:
        for tok in set(tokenize_text(txt)):
            df[tok] += 1
    n_docs = len(all_refs)
    text_idf = {t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    methods = {
        "B1_Signature": gen_signature_template,
        "B2_IR_Retrieval": retriever.retrieve,
        "B3_AST_Structured": gen_ast_structured,
    }

    rows = []
    for item in dataset:
        for mname, fn in methods.items():
            hyp = fn(item["code_without_comments"])
            # Evaluate first sentence for lexical metrics (standard protocol)
            hyp_first = re.split(r"(?<=[.!?])\s+", hyp.strip())[0]
            rows.append({
                "id": item["id"],
                "repo": item["repo"],
                "func_name": item["func_name"],
                "complexity_tier": item["complexity_tier"],
                "loc": item["loc"],
                "method": mname,
                "reference_summary": item["reference_summary"],
                "generated_comment": hyp,
                "bleu4": smoothed_bleu4(item["reference_summary"], hyp_first),
                "rouge_l": rouge_l(item["reference_summary"], hyp_first),
                "meteor": meteor_proxy(item["reference_summary"], hyp_first),
                "cosine_sim": cosine_sim(item["reference_summary"], hyp_first, text_idf),
                "pep257_score": pep257_score(item["code_without_comments"], hyp),
            })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(BASE / "results/local_experiment_results.csv", index=False)

    # Summary statistics
    summary = {}
    for m in methods.keys():
        sub = df_res[df_res["method"] == m]
        summary[m] = {
            "bleu4": round(float(sub["bleu4"].mean()), 2),
            "rouge_l": round(float(sub["rouge_l"].mean()), 2),
            "meteor": round(float(sub["meteor"].mean()), 2),
            "cosine_sim": round(float(sub["cosine_sim"].mean()), 2),
            "pep257_score": round(float(sub["pep257_score"].mean()), 2),
        }

    # Tier breakdown for B3_AST_Structured
    tier_summary = {}
    for tier in ["Short", "Medium", "Complex"]:
        sub = df_res[(df_res["method"] == "B3_AST_Structured") & (df_res["complexity_tier"] == tier)]
        tier_summary[tier] = {
            "bleu4": round(float(sub["bleu4"].mean()), 2),
            "rouge_l": round(float(sub["rouge_l"].mean()), 2),
            "meteor": round(float(sub["meteor"].mean()), 2),
            "cosine_sim": round(float(sub["cosine_sim"].mean()), 2),
            "pep257_score": round(float(sub["pep257_score"].mean()), 2),
        }

    # Wilcoxon signed-rank tests (B3 vs B1, B3 vs B2)
    b1 = df_res[df_res["method"] == "B1_Signature"].sort_values("id")
    b2 = df_res[df_res["method"] == "B2_IR_Retrieval"].sort_values("id")
    b3 = df_res[df_res["method"] == "B3_AST_Structured"].sort_values("id")
    wilcoxon_tests = {}
    for metric in ["bleu4", "rouge_l", "meteor", "cosine_sim", "pep257_score"]:
        _, p_31 = wilcoxon(b3[metric], b1[metric], zero_method="zsplit")
        _, p_32 = wilcoxon(b3[metric], b2[metric], zero_method="zsplit")
        wilcoxon_tests[metric] = {"B3_vs_B1_p": round(float(p_31), 5), "B3_vs_B2_p": round(float(p_32), 5)}

    # Spearman correlation matrix across all 180 runs
    corr_cols = ["bleu4", "rouge_l", "meteor", "cosine_sim", "pep257_score", "loc"]
    corr_mat = df_res[corr_cols].corr(method="spearman").round(3).to_dict()

    out_summary = {
        "dataset_size": len(dataset),
        "total_generated": len(df_res),
        "method_summary": summary,
        "b3_by_tier": tier_summary,
        "wilcoxon_tests": wilcoxon_tests,
        "spearman_corr": corr_mat,
    }
    with open(BASE / "results/summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    # Create blind human evaluation sheet (30 stratified functions: 10 per tier)
    rng = random.Random(325)
    blind_rows = []
    for tier in ["Short", "Medium", "Complex"]:
        tier_items = [d for d in dataset if d["complexity_tier"] == tier][:10]
        for item in tier_items:
            sub = df_res[df_res["id"] == item["id"]]
            candidates = [("Human_Ref", item["reference_summary"])] + [
                (r["method"], r["generated_comment"]) for _, r in sub.iterrows()
            ]
            rng.shuffle(candidates)
            for idx, (src, txt) in enumerate(candidates, 1):
                blind_rows.append({
                    "func_id": item["id"],
                    "complexity_tier": tier,
                    "candidate_label": f"Option_{idx}",
                    "hidden_source": src,
                    "comment_text": txt,
                    "accuracy_1to5": "",
                    "completeness_1to5": "",
                    "clarity_1to5": "",
                    "conciseness_1to5": "",
                    "pep257_1to5": "",
                })
    pd.DataFrame(blind_rows).to_csv(BASE / "results/human_eval_blind_sheet.csv", index=False)

    print(json.dumps(out_summary, indent=2))

if __name__ == "__main__":
    main()
