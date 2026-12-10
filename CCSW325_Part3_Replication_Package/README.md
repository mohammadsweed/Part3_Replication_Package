# CCSW 325 — Automatic Python Code Comment Generation (Replication Package)

**University of Jeddah — College of Computer Science and Engineering — Department of Software Engineering**  
**Students:** Mohammad Sweed (ID: 2445946), Ziyad Hussen Algathami (ID: 2440881)  
**Instructor:** Shahid N. Bhatti  

## Repository Contents
- `dataset/csn_python_60.json` & `dataset/csn_python_60.csv`: 60 cleaned, AST-verified Python functions stratified across Short (5–15 LOC), Medium (16–35 LOC), and Complex (36–70 LOC) tiers sampled from [CodeXGLUE CodeSearchNet-Python](https://huggingface.co/datasets/google/code_x_glue_ct_code_to_text).
- `dataset/csn_python_train_pool_150.json`: Held-out 150-function training pool for IR retrieval.
- `scripts/fetch_and_clean_dataset.py`: Reproducible dataset curation and docstring-stripping script.
- `scripts/run_local_baselines.py`: Runs B1 (Signature Template), B2 (TF-IDF IR Retrieval), and B3 (AST Structured PEP 257) across all 60 functions (180 outputs) with BLEU-4, ROUGE-L, METEOR, Cosine Similarity, PEP 257 compliance, Wilcoxon tests, and Spearman correlations.
- `scripts/run_llm_experiments.py`: Automated API harness for GPT-4o, Gemini 2.5 Flash, and Llama 3 (8B-Instruct) with P1/P2/P3 prompts (`temperature=0.1`).
- `scripts/evaluate_and_plot.py`: Generates all four 300-DPI figures in `latex/figures/`.
- `results/local_experiment_results.csv`, `results/summary_metrics.json`, `results/human_eval_blind_sheet.csv`: Complete raw outputs, statistical summaries, and blind human evaluation rubric sheet.
- `demo/live_comment_demo.py`: Interactive CLI demonstration script for the 15-minute presentation.
- `latex/CCSW325_Part3_Final_Report.tex`: Overleaf-ready IEEE LaTeX source for the Part #3 final report.

## Quick Start
```bash
python3 scripts/run_local_baselines.py
python3 scripts/evaluate_and_plot.py
python3 demo/live_comment_demo.py 18
```
