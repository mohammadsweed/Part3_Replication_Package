"""
CCSW 325 - Part #3: Complete Live Gemini 3.5 Flash Lite + Local Baselines Evaluation & Charting
Evaluates the 105 live Gemini 3.5 Flash Lite outputs (P1_ZeroShot, P2_FewShot, P3_PEP257)
against the 3 local automated baselines (B1_Signature, B2_IR_Retrieval, B3_AST_Structured)
on the matched CodeXGLUE CSN-Python functions, computes Wilcoxon & Spearman tests,
and generates four 300-DPI publication figures.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon

BASE = Path("artifacts/file_generation/ttl=63d/intermediate/rep_pkg")
FIG_DIR = BASE / "latex/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE / "scripts"))
from run_local_baselines import (
    tokenize_text, smoothed_bleu4, rouge_l, meteor_proxy, cosine_sim, pep257_score
)

def clean_llm_output(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^```(?:python)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    s = s.strip().strip('"').strip("'").strip()
    return s

def first_sentence(text: str) -> str:
    # Take first non-empty line or first sentence for fair lexical comparison
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first_ln = lines[0] if lines else ""
    parts = re.split(r"(?<=[.!?])\s+", first_ln)
    return parts[0].strip() if parts else first_ln

def main():
    with open(BASE / "dataset/csn_python_60.json", encoding="utf-8") as f:
        dataset = {d["id"]: d for d in json.load(f)}
    with open(BASE / "dataset/csn_python_train_pool_150.json", encoding="utf-8") as f:
        train_pool = json.load(f)

    # Build IDF over all references
    df_tok = Counter()
    all_refs = [d["reference_summary"] for d in dataset.values()] + [t["reference_summary"] for t in train_pool]
    for txt in all_refs:
        for tok in set(tokenize_text(txt)):
            df_tok[tok] += 1
    n_docs = len(all_refs)
    text_idf = {t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df_tok.items()}

    raw_llm = pd.read_csv(BASE / "results/llm_experiment_results.csv")
    valid_llm = raw_llm[
        raw_llm["generated_comment"].notna()
        & (raw_llm["generated_comment"].astype(str).str.strip() != "")
        & (raw_llm["error"].isna() | (raw_llm["error"].astype(str).str.strip() == ""))
    ].copy()

    # Deduplicate in case of re-runs
    valid_llm = valid_llm.drop_duplicates(subset=["id", "model", "prompt"], keep="last")

    scored_rows = []
    for _, r in valid_llm.iterrows():
        fid = r["id"]
        item = dataset[fid]
        cleaned = clean_llm_output(str(r["generated_comment"]))
        first_s = first_sentence(cleaned)
        ref = item["reference_summary"]
        scored_rows.append({
            "id": fid,
            "repo": item["repo"],
            "func_name": item["func_name"],
            "complexity_tier": item["complexity_tier"],
            "loc": item["loc"],
            "model": r["model"],
            "prompt": r["prompt"],
            "latency_ms": float(r["latency_ms"]),
            "reference_summary": ref,
            "generated_comment": cleaned,
            "first_sentence": first_s,
            "bleu4": smoothed_bleu4(ref, first_s),
            "rouge_l": rouge_l(ref, first_s),
            "meteor": meteor_proxy(ref, first_s),
            "cosine_sim": cosine_sim(ref, first_s, text_idf),
            "pep257_score": pep257_score(item["code_without_comments"], cleaned),
        })

    df_llm = pd.DataFrame(scored_rows)
    df_llm.to_csv(BASE / "results/live_gemini_scored.csv", index=False)

    df_local = pd.read_csv(BASE / "results/local_experiment_results.csv")
    matched_ids = sorted(df_llm["id"].unique())
    # Find IDs that have all 3 prompts for paired Wilcoxon tests
    counts_per_id = df_llm.groupby("id")["prompt"].nunique()
    paired_ids = sorted(counts_per_id[counts_per_id == 3].index.tolist())

    prompt_summary = {}
    for p in ["P1_ZeroShot", "P2_FewShot", "P3_PEP257"]:
        sub = df_llm[df_llm["prompt"] == p]
        prompt_summary[p] = {
            "n": int(len(sub)),
            "bleu4": round(float(sub["bleu4"].mean()), 2),
            "rouge_l": round(float(sub["rouge_l"].mean()), 2),
            "meteor": round(float(sub["meteor"].mean()), 2),
            "cosine_sim": round(float(sub["cosine_sim"].mean()), 2),
            "pep257_score": round(float(sub["pep257_score"].mean()), 2),
            "latency_ms": round(float(sub["latency_ms"].mean()), 1),
        }

    # Matched local baselines on the exact same 36 functions
    local_matched = {}
    for m in ["B1_Signature", "B2_IR_Retrieval", "B3_AST_Structured"]:
        sub = df_local[(df_local["method"] == m) & (df_local["id"].isin(matched_ids))]
        local_matched[m] = {
            "n": int(len(sub)),
            "bleu4": round(float(sub["bleu4"].mean()), 2),
            "rouge_l": round(float(sub["rouge_l"].mean()), 2),
            "meteor": round(float(sub["meteor"].mean()), 2),
            "cosine_sim": round(float(sub["cosine_sim"].mean()), 2),
            "pep257_score": round(float(sub["pep257_score"].mean()), 2),
        }

    # Tier breakdown for Gemini (all valid rows)
    tier_summary = {}
    for tier in ["Short", "Medium"]:
        sub = df_llm[df_llm["complexity_tier"] == tier]
        tier_summary[tier] = {
            "n_rows": int(len(sub)),
            "n_funcs": int(sub["id"].nunique()),
            "bleu4": round(float(sub["bleu4"].mean()), 2),
            "rouge_l": round(float(sub["rouge_l"].mean()), 2),
            "meteor": round(float(sub["meteor"].mean()), 2),
            "cosine_sim": round(float(sub["cosine_sim"].mean()), 2),
            "pep257_score": round(float(sub["pep257_score"].mean()), 2),
            "latency_ms": round(float(sub["latency_ms"].mean()), 1),
        }

    # Paired Wilcoxon tests on paired_ids (n=34 or 35)
    p1 = df_llm[(df_llm["prompt"] == "P1_ZeroShot") & (df_llm["id"].isin(paired_ids))].sort_values("id")
    p2 = df_llm[(df_llm["prompt"] == "P2_FewShot") & (df_llm["id"].isin(paired_ids))].sort_values("id")
    p3 = df_llm[(df_llm["prompt"] == "P3_PEP257") & (df_llm["id"].isin(paired_ids))].sort_values("id")
    b3_m = df_local[(df_local["method"] == "B3_AST_Structured") & (df_local["id"].isin(paired_ids))].sort_values("id")
    b2_m = df_local[(df_local["method"] == "B2_IR_Retrieval") & (df_local["id"].isin(paired_ids))].sort_values("id")

    w_tests = {}
    for metric in ["bleu4", "rouge_l", "meteor", "cosine_sim", "pep257_score"]:
        w_tests[metric] = {
            "P2_vs_P1_p": round(float(wilcoxon(p2[metric], p1[metric], zero_method="zsplit")[1]), 5),
            "P2_vs_P3_p": round(float(wilcoxon(p2[metric], p3[metric], zero_method="zsplit")[1]), 5),
            "P2_vs_B3_p": round(float(wilcoxon(p2[metric], b3_m[metric], zero_method="zsplit")[1]), 5),
            "P2_vs_B2_p": round(float(wilcoxon(p2[metric], b2_m[metric], zero_method="zsplit")[1]), 5),
        }

    # Spearman correlation matrix across all 105 live Gemini runs
    corr_cols = ["bleu4", "rouge_l", "meteor", "cosine_sim", "pep257_score", "latency_ms", "loc"]
    corr_mat = df_llm[corr_cols].corr(method="spearman").round(3).to_dict()

    out = {
        "valid_gemini_rows": int(len(df_llm)),
        "unique_funcs": int(len(matched_ids)),
        "paired_funcs": int(len(paired_ids)),
        "gemini_by_prompt": prompt_summary,
        "local_matched_36": local_matched,
        "gemini_by_tier": tier_summary,
        "wilcoxon_tests": w_tests,
        "spearman_corr": corr_mat,
    }
    with open(BASE / "results/live_gemini_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # --- GENERATE 4 PUBLICATION-GRADE 300-DPI CHARTS ---
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    PALETTE = ["#00447C", "#2A9D8F", "#E76F51", "#F4A261", "#6D597A"]

    # Fig 1: Live Gemini 3.5 Flash Lite (P1, P2, P3) vs Local Baselines (B1, B2, B3) on Matched 36 Functions
    fig, ax = plt.subplots(figsize=(10.2, 4.1), dpi=300)
    names = ["B2: TF-IDF\nRetrieval", "B3: AST\nStructured", "B1: Signature\nTemplate",
             "Gemini 3.5\n(P1 Zero-Shot)", "Gemini 3.5\n(P2 3-Shot)", "Gemini 3.5\n(P3 PEP 257)"]
    sources = [local_matched["B2_IR_Retrieval"], local_matched["B3_AST_Structured"],
               local_matched["B1_Signature"], prompt_summary["P1_ZeroShot"],
               prompt_summary["P2_FewShot"], prompt_summary["P3_PEP257"]]
    metrics = ["bleu4", "rouge_l", "meteor", "cosine_sim"]
    m_labels = ["BLEU-4", "ROUGE-L", "METEOR", "Cosine Sim"]
    x = np.arange(len(names))
    w = 0.19
    for i, (m, ml) in enumerate(zip(metrics, m_labels)):
        vals = [src[m] for src in sources]
        bars = ax.bar(x + (i - 1.5)*w, vals, w, label=ml, color=PALETTE[i])
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.6,
                    f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7)
    ax.axvline(2.5, color="#888888", linestyle="--", linewidth=1.0)
    ax.text(1.0, 49.0, "Local Automated Baselines", ha="center", fontsize=9, fontweight="bold", color="#555555")
    ax.text(4.0, 49.0, "Live Gemini 3.5 Flash Lite Runs", ha="center", fontsize=9, fontweight="bold", color="#00447C")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 54)
    ax.set_title("Live Evaluation on Matched CSN-Python Functions: Local Baselines vs. Gemini 3.5 Flash Lite", fontweight="bold", fontsize=10.5, pad=24)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_method_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 2: Prompting Impact on Quality (ROUGE-L & PEP 257) vs Latency (ms) for Live Gemini 3.5 Flash Lite
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8), dpi=300)
    p_order = ["P1_ZeroShot", "P2_FewShot", "P3_PEP257"]
    p_labels = ["P1: Zero-Shot", "P2: 3-Shot ICL", "P3: PEP 257"]
    sns.boxplot(data=df_llm, x="prompt", y="rouge_l", hue="complexity_tier",
                order=p_order, palette=["#00447C", "#2A9D8F"], ax=ax1, width=0.6)
    ax1.set_xticklabels(p_labels)
    ax1.set_xlabel("Prompting Strategy")
    ax1.set_ylabel("ROUGE-L (%)")
    ax1.set_title("(a) Live Gemini ROUGE-L by Prompt & Tier", fontweight="bold", fontsize=10)
    ax1.legend(title="Tier", fontsize=8, title_fontsize=8.5)

    lats = [prompt_summary[p]["latency_ms"]/1000.0 for p in p_order]
    peps = [prompt_summary[p]["pep257_score"] for p in p_order]
    x2 = np.arange(len(p_labels))
    bars = ax2.bar(x2, lats, width=0.45, color="#E76F51", alpha=0.88, label="Mean Latency (s)")
    for b in bars:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.25,
                 f"{b.get_height():.2f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p_labels)
    ax2.set_ylabel("Mean API Latency (seconds)", color="#C44527")
    ax2.set_ylim(0, max(lats)*1.3)
    ax2_t = ax2.twinx()
    ax2_t.plot(x2, peps, color="#00447C", marker="s", linewidth=2.2, markersize=6, label="PEP 257 (0–5)")
    for xi, pv in zip(x2, peps):
        ax2_t.text(xi, pv + 0.12, f"{pv:.2f}/5", color="#00447C", ha="center", fontsize=8.5, fontweight="bold")
    ax2_t.set_ylabel("PEP 257 Compliance (0–5)", color="#00447C")
    ax2_t.set_ylim(2.5, 5.5)
    ax2_t.grid(False)
    ax2.set_title("(b) Latency vs. PEP 257 Compliance Trade-Off", fontweight="bold", fontsize=10)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_t.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=8, frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_complexity_boxplot.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 3: Cross-Study Context: Live Gemini 3.5 Flash Lite vs Published CSN-Python LLMs (Sun et al., 2025)
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=300)
    models_b = ["CodeLlama-7B\n(Sun '25)", "StarChat-16B\n(Sun '25)", "GPT-3.5\n(Sun '25)",
                "GPT-4\n(Sun '25)", "Gemini 3.5 P1\n(Ours, Live)", "Gemini 3.5 P2\n(Ours, Live)"]
    bleu_b = [16.04, 18.35, 11.95, 14.07, prompt_summary["P1_ZeroShot"]["bleu4"], prompt_summary["P2_FewShot"]["bleu4"]]
    rouge_b = [37.80, 37.96, 30.20, 35.38, prompt_summary["P1_ZeroShot"]["rouge_l"], prompt_summary["P2_FewShot"]["rouge_l"]]
    x3 = np.arange(len(models_b))
    w3 = 0.34
    b1 = ax.bar(x3 - w3/2, bleu_b, w3, label="BLEU-4 (%)", color="#00447C")
    b2 = ax.bar(x3 + w3/2, rouge_b, w3, label="ROUGE-L (%)", color="#2A9D8F")
    for bars_g in (b1, b2):
        for b in bars_g:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.6,
                    f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.axvline(3.5, color="#888888", linestyle="--", linewidth=1.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(models_b, fontsize=8.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 48)
    ax.set_title("CSN-Python Benchmark Context: Published LLMs (Sun et al., 2025) vs. Our Live Gemini Runs", fontweight="bold", fontsize=10)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_prompting_llm_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 4: Spearman Rank Correlation Heatmap (105 Live Gemini Runs)
    corr_cols = ["bleu4", "rouge_l", "meteor", "cosine_sim", "pep257_score", "latency_ms", "loc"]
    pretty = ["BLEU-4", "ROUGE-L", "METEOR", "Cosine Sim", "PEP 257", "Latency", "Func LOC"]
    corr = df_llm[corr_cols].corr(method="spearman")
    corr.index = pretty
    corr.columns = pretty
    fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=300)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Spearman Correlation Matrix (105 Live Gemini Runs)", fontweight="bold", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(json.dumps(out, indent=2))
    # Print 3 representative live Gemini case studies (strong, moderate, weak) from P2_FewShot
    p2_all = df_llm[df_llm["prompt"] == "P2_FewShot"].sort_values("rouge_l", ascending=False)
    for label, row in [("STRONG", p2_all.iloc[0]), ("MODERATE", p2_all.iloc[len(p2_all)//2]), ("WEAK", p2_all.iloc[-1])]:
        print(f"=== LIVE GEMINI {label} ===")
        print(row[["id", "repo", "func_name", "loc", "rouge_l", "bleu4", "cosine_sim", "reference_summary", "first_sentence"]].to_dict())

if __name__ == "__main__":
    main()
