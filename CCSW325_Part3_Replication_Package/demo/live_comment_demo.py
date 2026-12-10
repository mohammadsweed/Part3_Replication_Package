"""
CCSW 325 - Part #3: Interactive Live Demonstration Tool
Paste any Python function (or load a sample from csn_python_60.json) to compare
our AST Structured PEP 257 generator against the Signature Template baseline
(and optionally live OpenAI/Gemini API calls when API keys are exported), with
real-time BLEU-4, ROUGE-L, and PEP 257 compliance scoring.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_local_baselines import (
    gen_signature_template,
    gen_ast_structured,
    smoothed_bleu4,
    rouge_l,
    pep257_score,
)

def demo_sample(sample_idx: int = 0):
    with open(ROOT / "dataset/csn_python_60.json", encoding="utf-8") as f:
        dataset = json.load(f)
    item = dataset[sample_idx]
    code = item["code_without_comments"]
    ref = item["reference_summary"]

    b1 = gen_signature_template(code)
    b3 = gen_ast_structured(code)

    print("=" * 72)
    print(f"CCSW 325 Live Demo | Sample {item['id']} ({item['repo']} :: {item['func_name']})")
    print(f"Complexity Tier: {item['complexity_tier']} ({item['loc']} LOC)")
    print("=" * 72)
    print(code)
    print("-" * 72)
    print(f"[Human Reference]  {ref}")
    print(f"[B1 Signature]     {b1}")
    print(f"   -> BLEU-4: {smoothed_bleu4(ref, b1):.2f} | ROUGE-L: {rouge_l(ref, b1):.2f} | PEP 257: {pep257_score(code, b1):.1f}/5")
    print(f"[B3 AST PEP 257]   {b3}")
    print(f"   -> BLEU-4: {smoothed_bleu4(ref, b3):.2f} | ROUGE-L: {rouge_l(ref, b3):.2f} | PEP 257: {pep257_score(code, b3):.1f}/5")
    print("=" * 72)

if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 18
    demo_sample(idx)
