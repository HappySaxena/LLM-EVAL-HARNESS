import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from src.evals.metrics import (
    compute_abstention_accuracy,
    compute_context_recall,
    llm_judge_faithfulness,
)
from src.rag.pipeline import RAGPipeline
from src.schemas import GoldEvalSample


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run LLM Evaluation & Regression Harness")
    parser.add_argument("--config", default="configs/baseline.yaml", help="Path to YAML config")
    parser.add_argument("--save-baseline", action="store_true", help="Save results as the new baseline")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gold_path = Path(cfg["gold_dataset_path"])
    samples = [
        GoldEvalSample.model_validate_json(line)
        for line in gold_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    pipeline = RAGPipeline(cfg)
    judge_a = cfg["judges"]["judge_a"]
    rows = []

    print(f"Running {len(samples)} evals for '{cfg['experiment_name']}'...")
    for s in samples:
        out = pipeline.run(s.question)
        parsed = out["parsed"]

        ctx_recall = compute_context_recall(out["retrieved_chunk_ids"], s.expected_source_chunk_ids)
        abst_acc = compute_abstention_accuracy(parsed.abstained, s.expected_abstention)

        # <-- REPLACE the old faith = llm_judge_faithfulness(...) call with this:
        if parsed.abstained or not parsed.answer.strip():
            faith = {
                "score": None,
                "reason": "Skipped: model abstained / no answer generated",
            }
        else:
            faith = llm_judge_faithfulness(
                judge_a,
                s.question,
                [c["text"] for c in out["retrieved_chunks"]],
                parsed.answer,
            )

        rows.append({
            "id": s.id,
            "category": s.category,
            "context_recall": ctx_recall,
            "abstention_acc": abst_acc,
            "faithfulness": faith.get("score"),  # changed from .get("score", 0) so None stays None
            "faithfulness_reason": faith.get("reason", ""),
            "format_ok": 1.0 if out["format_ok"] else 0.0,
            "latency_ms": out["latency_ms"],
            "prompt_tokens": out["prompt_tokens"],
            "completion_tokens": out["completion_tokens"],
        })
        time.sleep(2.0)

    df = pd.DataFrame(rows)
    summary = {
        "experiment": cfg["experiment_name"],
        "num_samples": len(df),
        "avg_context_recall": round(float(df["context_recall"].dropna().mean()), 4) if df["context_recall"].notna().any() else None,
        "avg_abstention_acc": round(float(df["abstention_acc"].mean()), 4),
        # "avg_faithfulness": round(float(df["faithfulness"].mean()), 4),
        "avg_faithfulness": (
            round(float(df["faithfulness"].dropna().mean()), 4)
            if df["faithfulness"].notna().any()
            else None
        ),
        "format_compliance": round(float(df["format_ok"].mean()), 4),
        "p95_latency_ms": round(float(df["latency_ms"].quantile(0.95)), 2),
        "total_tokens": int(df["prompt_tokens"].sum() + df["completion_tokens"].sum()),
    }

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    # Save report
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    out_path = reports_dir / f"{cfg['experiment_name']}.json"
    out_path.write_text(json.dumps({"summary": summary, "details": rows}, indent=2), encoding="utf-8")

    # Compare against baseline if it exists
    baseline_path = Path(cfg["baseline_metrics_path"])
    if args.save_baseline or not baseline_path.exists():
        baseline_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved baseline to {baseline_path}")
    else:
        base = json.loads(baseline_path.read_text(encoding="utf-8"))
        faith_delta = summary["avg_faithfulness"] - base["avg_faithfulness"]
        print(f"\nBaseline Faithfulness: {base['avg_faithfulness']} -> Candidate: {summary['avg_faithfulness']} (Delta: {faith_delta:+.4f})")
        max_drop = cfg["thresholds"]["max_faithfulness_drop"]
        if faith_delta < -max_drop:
            print(f"REGRESSION DETECTED: Faithfulness dropped by more than {max_drop}!")
            raise SystemExit(1)

    print("Evaluation PASSED.")


if __name__ == "__main__":
    main()