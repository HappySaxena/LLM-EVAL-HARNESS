import json
from pathlib import Path

import yaml
from dotenv import load_dotenv
from sklearn.metrics import cohen_kappa_score

from src.evals.metrics import llm_judge_faithfulness


def main():
    load_dotenv()
    cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text(encoding="utf-8"))
    judge_a = cfg["judges"]["judge_a"]
    judge_b = cfg["judges"]["judge_b"]

    # Load human-labeled subset: each line needs:
    # {"id": "eval_0001", "question": "...", "context_texts": ["..."], "answer": "...", "human_score": 1}
    labels_path = Path("data/processed/human_calibration.jsonl")
    if not labels_path.exists():
        print(f"Create {labels_path} first with 10-25 manually labeled answers.")
        return

    samples = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    human_scores, scores_a, scores_b = [], [], []
    for s in samples:
        res_a = llm_judge_faithfulness(judge_a, s["question"], s["context_texts"], s["answer"])
        res_b = llm_judge_faithfulness(judge_b, s["question"], s["context_texts"], s["answer"])

        human_scores.append(int(s["human_score"]))
        scores_a.append(int(res_a.get("score", 0)))
        scores_b.append(int(res_b.get("score", 0)))
        print(f"{s['id']} | Human={s['human_score']} | JudgeA={scores_a[-1]} | JudgeB={scores_b[-1]}")
        print(f"{s['id']} | Human={s['human_score']} | A={scores_a[-1]} ({res_a.get('reason','')[:60]}) | B={scores_b[-1]} ({res_b.get('reason','')[:60]})")

    kappa_a_human = cohen_kappa_score(human_scores, scores_a)
    kappa_b_human = cohen_kappa_score(human_scores, scores_b)
    kappa_a_b = cohen_kappa_score(scores_a, scores_b)

    report = {
        "num_samples": len(samples),
        "judge_a": judge_a,
        "judge_b": judge_b,
        "cohen_kappa": {
            "judge_a_vs_human": round(float(kappa_a_human), 4),
            "judge_b_vs_human": round(float(kappa_b_human), 4),
            "judge_a_vs_judge_b": round(float(kappa_a_b), 4),
        },
        "reliable_threshold": 0.70,
    }

    print("\n=== JUDGE VALIDATION MATRIX ===")
    print(json.dumps(report, indent=2))
    Path("reports/judge_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()