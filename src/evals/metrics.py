import json
from typing import Any
import litellm
import time

def compute_context_recall(retrieved_ids: list[str], expected_ids: list[str]) -> float | None:
    if not expected_ids:
        return None  # Not applicable for unanswerable questions
    hits = sum(1 for cid in expected_ids if cid in retrieved_ids)
    return hits / len(expected_ids)


def compute_abstention_accuracy(abstained: bool, expected_abstention: bool) -> float:
    return 1.0 if abstained == expected_abstention else 0.0


def llm_judge_faithfulness(
    judge_model: str,
    question: str,
    context_texts: list[str],
    answer: str,
    max_retries: int = 4,
) -> dict[str, Any]:
    context_str = "\n---\n".join(context_texts)
    prompt = f"""You are a strict factual verification judge.
Your ONLY task is to check whether every claim in the ANSWER is directly supported by the CONTEXT.

Scoring rules:
- Score 1 (Faithful): Every number, name, metric, dataset, method, and claim in the ANSWER is explicitly stated in or directly entailed by the CONTEXT. Concise paraphrases are allowed.
- Score 0 (Unfaithful): The ANSWER contains ANY unsupported detail, slightly altered number/metric, wrong dataset/hardware/FPS claim, or conflates two methods—even if the claim sounds plausible or true in general.

Check every number and technical claim one by one before deciding.

Respond ONLY in valid JSON with two keys:
{{"score": 0 or 1, "reason": "short one-sentence justification"}}

CONTEXT:
{context_str}

QUESTION: {question}
ANSWER: {answer}
"""
    for attempt in range(max_retries):
        try:
            resp = litellm.completion(
                model=judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return json.loads(resp.choices[0].message.content)
        except litellm.RateLimitError:
            wait_s = 5 * (attempt + 1)
            print(f"  [Rate limit] Waiting {wait_s}s before retry {attempt + 1}/{max_retries}...")
            time.sleep(wait_s)
        except Exception as e:
            return {"score": None, "reason": f"Judge error: {e}"}

    return {"score": None, "reason": "Judge error: exhausted retries on RateLimitError"}