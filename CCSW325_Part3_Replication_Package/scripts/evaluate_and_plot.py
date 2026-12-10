"""
CCSW 325 - Part #3: Visualization & Statistical Charting Script
Generates four publication-grade 300-DPI figures directly from:
  1. Live local experimental results on 60 CodeXGLUE CSN-Python functions
  2. Verified published CSN-Python LLM benchmark data (Sun et al., 2025)
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path("artifacts/file_generation/ttl=63d/intermediate/rep_pkg")
FIG_DIR = BASE / "latex/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
PALETTE = ["#00447C", "#2A9D8F", "#E76F51", "#F4A261"]

df = pd.read_csv(BASE / "results/local_experiment_results.csv")
with open(BASE / "results/summary_metrics.json", encoding="utf-8") as f:
    summary = json.load(f)

# --- Figure 1: Local Baselines vs Published CSN-Python LLM Metrics ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

# Panel A: Live 60-function local baselines
methods = ["B1_Signature", "B2_IR_Retrieval", "B3_AST_Structured"]
labels = ["B1: Signature\nTemplate", "B2: TF-IDF\nIR Retrieval", "B3: AST\nStructured"]
metrics = ["bleu4", "rouge_l", "meteor", "cosine_sim"]
m_labels = ["BLEU-4", "ROUGE-L", "METEOR", "Cosine Sim"]
x = np.arange(len(labels))
w = 0.19
for i, (m, ml) in enumerate(zip(metrics, m_labels)):
    vals = [summary["method_summary"][meth][m] for meth in methods]
    bars = ax1.bar(x + (i - 1.5)*w, vals, w, label=ml, color=PALETTE[i])
    for b in bars:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5,
                 f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7)
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_ylabel("Score (%)")
ax1.set_ylim(0, 35)
ax1.set_title("(a) Live Local Baselines (60 CSN-Python Functions)", fontweight="bold", fontsize=10)
ax1.legend(frameon=True, fontsize=8, ncol=2, loc="upper right")

# Panel B: Verified Published CSN-Python LLM Benchmark (Sun et al., 2025, Table III)
llm_names = ["CodeLlama-7B", "StarChat-16B", "GPT-3.5", "GPT-4"]
llm_bleu = [16.04, 18.35, 11.95, 14.07]
llm_rouge = [37.80, 37.96, 30.20, 35.38]
llm_human = [3.88, 3.14, 4.16, 4.06]  # out of 5 -> scale x20 for visual or twin axis
x2 = np.arange(len(llm_names))
w2 = 0.28
b_bleu = ax2.bar(x2 - w2/2, llm_bleu, w2, label="BLEU (%)", color="#00447C")
b_rouge = ax2.bar(x2 + w2/2, llm_rouge, w2, label="ROUGE-L (%)", color="#2A9D8F")
ax2.set_xticks(x2)
ax2.set_xticklabels(llm_names, rotation=10)
ax2.set_ylabel("Lexical Score (%)")
ax2.set_ylim(0, 48)
ax2_t = ax2.twinx()
ax2_t.plot(x2, llm_human, color="#E76F51", marker="o", linewidth=2.2, markersize=6, label="Human Rating (1-5)")
ax2_t.set_ylabel("Human Score (1–5)", color="#E76F51")
ax2_t.set_ylim(2.5, 4.8)
ax2_t.grid(False)
for xi, hval in zip(x2, llm_human):
    ax2_t.text(xi, hval + 0.08, f"{hval:.2f}", color="#C44527", ha="center", fontsize=8, fontweight="bold")
ax2.set_title("(b) Published CSN-Python LLMs (Sun et al., 2025)", fontweight="bold", fontsize=10)
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_t.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, frameon=True, fontsize=8, loc="upper left")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_method_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

# --- Figure 2: Score Distribution Across Function Complexity Tiers ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=300)
tier_order = ["Short", "Medium", "Complex"]
sns.boxplot(data=df, x="complexity_tier", y="rouge_l", hue="method",
            order=tier_order, palette=PALETTE[:3], ax=ax1, width=0.65)
ax1.set_xlabel("Python Function Complexity Tier")
ax1.set_ylabel("ROUGE-L (%)")
ax1.set_title("(a) ROUGE-L Distribution by Complexity", fontweight="bold", fontsize=10)
ax1.legend(title="Method", fontsize=7.5, title_fontsize=8, loc="upper right")

# PEP 257 Structural Compliance bar comparison
pep_means = df.groupby("method")["pep257_score"].mean().reindex(methods)
bars = ax2.bar(labels, pep_means.values, color=PALETTE[:3], width=0.52)
for b in bars:
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1,
             f"{b.get_height():.2f} / 5.0", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax2.set_ylim(0, 5.8)
ax2.set_ylabel("PEP 257 Compliance Score (0–5)")
ax2.set_title("(b) Structural Docstring Compliance", fontweight="bold", fontsize=10)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_complexity_boxplot.png", dpi=300, bbox_inches="tight")
plt.close()

# --- Figure 3: Prompting Strategy Impact on CSN-Python (Sun et al., 2025 Table IV) ---
prompt_data = {
    "Prompt": ["Zero-Shot", "Few-Shot", "Chain-of-Thought", "Critique", "Expert"],
    "CodeLlama-7B": [2.98, 3.75, 3.14, 2.02, 3.35],
    "StarChat-16B": [2.85, 2.37, 2.77, 2.57, 3.02],
    "GPT-3.5": [3.96, 3.97, 3.47, 3.21, 3.43],
    "GPT-4": [4.55, 4.16, 4.60, 4.44, 4.23],
}
df_p = pd.DataFrame(prompt_data)
fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=300)
x = np.arange(len(df_p["Prompt"]))
w = 0.19
for i, col in enumerate(["CodeLlama-7B", "StarChat-16B", "GPT-3.5", "GPT-4"]):
    bars = ax.bar(x + (i - 1.5)*w, df_p[col], w, label=col, color=PALETTE[i])
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05,
                f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(df_p["Prompt"])
ax.set_ylim(1.5, 5.1)
ax.set_ylabel("GPT-4 Judge Quality Score (1–5)")
ax.set_title("Effect of Prompting Strategies on CSN-Python Across Four LLMs (Sun et al., 2025)", fontweight="bold", fontsize=10.5)
ax.legend(ncol=4, loc="upper center", frameon=True, fontsize=8.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_prompting_llm_benchmark.png", dpi=300, bbox_inches="tight")
plt.close()

# --- Figure 4: Spearman Rank Correlation Heatmap (Live 180 Runs) ---
corr_cols = ["bleu4", "rouge_l", "meteor", "cosine_sim", "pep257_score", "loc"]
pretty = ["BLEU-4", "ROUGE-L", "METEOR", "Cosine Sim", "PEP 257", "Func LOC"]
corr = df[corr_cols].corr(method="spearman")
corr.index = pretty
corr.columns = pretty

fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=300)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Spearman Correlation Matrix (Live 60-Function Runs)", fontweight="bold", fontsize=10)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

# Print 3 representative real case studies (strong, moderate, weak) from B3_AST_Structured
b3 = df[df["method"] == "B3_AST_Structured"].sort_values("rouge_l", ascending=False)
print("=== STRONG CASE ===")
print(b3.iloc[0][["id", "repo", "func_name", "loc", "rouge_l", "bleu4", "reference_summary", "generated_comment"]].to_dict())
print("=== MODERATE CASE ===")
print(b3.iloc[len(b3)//2][["id", "repo", "func_name", "loc", "rouge_l", "bleu4", "reference_summary", "generated_comment"]].to_dict())
print("=== WEAK CASE ===")
print(b3.iloc[-1][["id", "repo", "func_name", "loc", "rouge_l", "bleu4", "reference_summary", "generated_comment"]].to_dict())
print("Charts saved successfully.")
