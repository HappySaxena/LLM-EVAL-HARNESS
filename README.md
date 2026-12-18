# LLM Eval Harness

A config-driven RAG evaluation harness with validated LLM-as-a-Judge scoring, A/B retrieval/model benchmarking, CI/CD regression gating, and an interactive Streamlit dashboard.

---

## Why This Exists / Problems Solved

- **Prevent silent hallucinations:** Scores every non-abstained answer for faithfulness against the retrieved context using an LLM judge, catching unsupported claims before they ship.
- **Separate retrieval vs. generation bugs:** Evaluates `context_recall` against gold `expected_source_chunk_ids` independently from answer faithfulness and schema compliance.
- **Verify safe abstention:** Tests unanswerable queries with `abstention_acc` to confirm the pipeline refuses to fabricate answers when evidence is missing.
- **Eliminate blind A/B tuning:** Compares YAML-defined pipeline configurations side by side on the same 30-sample gold dataset (`data/processed/gold_dataset_v1.jsonl`).
- **Validate the judge:** Measures inter-rater agreement (Cohen's Kappa) between automated judges and human labels on `data/processed/human_calibration.jsonl` before trusting automated scores.
- **Block regressions in CI/CD:** Runs `run_eval.py` in GitHub Actions (`.github/workflows/eval.yml`) and fails the build if candidate faithfulness drops beyond `max_faithfulness_drop` (`0.03`).

---

## Architecture & Key Components

- **Vector Store & Embeddings (`src/ingest.py`, `src/rag/pipeline.py`):** Chunks raw PDFs/text (`chunk_size: 512`, `chunk_overlap: 64`) and indexes dense embeddings in local Qdrant (`data/processed/qdrant_db`, collection `rag_corpus`) using `models/bge-small-en-v1.5` (`SentenceTransformer`).
- **Toggleable Hybrid Retrieval & Reranking (`src/rag/pipeline.py`):** Supports `dense` (Qdrant) or `hybrid` (Qdrant + `BM25Okapi` over `data/processed/chunks.jsonl`) retrieval, plus optional Cross-Encoder reranking (`BAAI/bge-reranker-base`).
- **LLM Orchestration & Structured Output (`src/rag/pipeline.py`, `src/schemas.py`):** Calls Groq-hosted models via `litellm` with retry/backoff handling and validates responses against the Pydantic `QAWithCitations` schema (`answer`, `cited_chunk_ids`, `abstained`, `abstention_reason`).
- **Evaluation & Regression Runner (`run_eval.py`, `src/evals/metrics.py`):** Computes `context_recall`, `abstention_acc`, LLM-judged `faithfulness`, `format_ok`, `p95_latency_ms`, and token usage; saves reports to `reports/` and exits non-zero if `avg_faithfulness` regresses by more than `thresholds.max_faithfulness_drop`.
- **Judge Calibration (`src/evals/judge_validation.py`):** Computes Cohen's Kappa between `judge_a`, `judge_b`, and human labels in `data/processed/human_calibration.jsonl`, writing results to `reports/judge_validation.json`.
- **Portfolio Dashboard (`app.py`):** 3-tab Streamlit + Plotly app featuring A/B Benchmark Overview, Failure Explorer, Judge Calibration, and a collapsed-by-default Live RAG Playground (BYO `GROQ_API_KEY`).
- **CI/CD Gate (`.github/workflows/eval.yml`):** Runs `uv run python run_eval.py --config configs/hybrid_rerank.yaml` on pushes and PRs to `main`, uploading `reports/` as a build artifact.

---

## Benchmark Results (Dense vs. Hybrid + Rerank)

Evaluated on **30 samples** from `data/processed/gold_dataset_v1.jsonl` (**18 `factual`**, **6 `multi_hop`**, **6 `unanswerable`**) across **7 ingested PDFs** in `data/raw/` (`attention is all you need.pdf`, `BERT.pdf`, `blazepose.pdf`, `dgcnn.pdf`, `DiffPose.pdf`, `dylora.pdf`, `ED-POSE.pdf`).

| Metric | Baseline (`baseline_dense_qwen27b`) | Hybrid + Rerank (`hybrid_rerank_gptoss20b`) | Delta |
| :--- | :---: | :---: | :---: |
| `avg_context_recall` | `0.7083` (70.83%) | `0.8958` (89.58%) | `+0.1875` (+18.75 pp) |
| `avg_faithfulness` | `0.9333` (93.33%) | `1.0000` (100.00%) | `+0.0667` (+6.67 pp) |
| `avg_abstention_acc` | `0.8000` (80.00%) | `0.8000` (80.00%) | `0.0000` (0.00 pp) |
| `format_compliance` | `0.2000` (20.00%) | `0.2333` (23.33%) | `+0.0333` (+3.33 pp) |
| `p95_latency_ms` | `29,917.44 ms` | `1,888.20 ms` | `-28,029.24 ms` (-93.69%) |
| `total_tokens` | `36,149` | `33,654` | `-2,495` (-6.90%) |

> **Note on Baseline Latency:** The baseline `p95_latency_ms` (`29,917.44 ms`) reflects Groq rate-limit retry backoff (`RateLimitError` retries in `src/rag/pipeline.py` wait `6 * (attempt + 1)` seconds per attempt) during evaluation.

---

## Judge Calibration

Measured on **20 human-labeled samples** in `data/processed/human_calibration.jsonl` using `src/evals/judge_validation.py` (saved in `reports/judge_validation.json`, reliability threshold: `0.70`):

| Comparison | Judge Model(s) | Cohen's Kappa ($\kappa$) |
| :--- | :--- | :---: |
| **Judge A vs. Human** | `groq/openai/gpt-oss-120b` | `0.90` |
| **Judge B vs. Human** | `groq/openai/gpt-oss-20b` | `1.00` |
| **Judge A vs. Judge B** | `gpt-oss-120b` vs. `gpt-oss-20b` | `0.90` |

Both judges exceed the `0.70` reliability threshold.

---

## Quickstart

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd llm-eval-harness

# 2. Install Python 3.11+ dependencies with uv
uv sync

# 3. Configure your Groq API key
echo "GROQ_API_KEY=your_groq_api_key_here" > .env

# 4. Run the baseline evaluation and save reports/baseline_metrics.json
uv run python run_eval.py --config configs/baseline.yaml --save-baseline

# 5. Run the candidate hybrid + rerank evaluation (checks regression gate against baseline)
uv run python run_eval.py --config configs/hybrid_rerank.yaml

# 6. Launch the Streamlit dashboard
uv run streamlit run app.py
```

---

## Customizing for Your Own RAG System

1. **Swap documents & gold dataset:** Place your `.pdf`, `.md`, or `.txt` files in `data/raw/`, run `uv run python -m src.ingest` to rebuild `data/processed/chunks.jsonl` and `data/processed/qdrant_db`, and update `data/processed/gold_dataset_v1.jsonl` (matching `GoldEvalSample` in `src/schemas.py`).
2. **Create a new YAML config:** Copy `configs/baseline.yaml` or `configs/hybrid_rerank.yaml`, update `experiment_name`, `retrieval` (`mode`, `top_k`, `use_reranker`), `generation.model`, `judges`, and `thresholds.max_faithfulness_drop`, then run `uv run python run_eval.py --config configs/<your_config>.yaml`.
3. **Re-calibrate the judge:** Add 10–25 human-labeled examples to `data/processed/human_calibration.jsonl` and run `uv run python -m src.evals.judge_validation` to regenerate `reports/judge_validation.json`.
4. **Enable CI/CD gating:** Add `GROQ_API_KEY` to your repository's **Settings → Secrets and variables → Actions** and point `.github/workflows/eval.yml` at your target config.

---

## Deploying the Dashboard

You can deploy `app.py` directly to **Streamlit Community Cloud** with zero secrets configured:

1. Push this repository (including `app.py`, `pyproject.toml`, `uv.lock`, `reports/`, `configs/`, and `data/processed/gold_dataset_v1.jsonl`) to GitHub.
2. In Streamlit Community Cloud, create a new app pointing to `app.py` on your branch.
3. Deploy — **Tab 1 (A/B Benchmark Overview)**, **Tab 2 (Failure Explorer)**, and **Judge Calibration** run read-only from committed `reports/` files with zero API key exposure, while the **Live RAG Playground** remains collapsed and prompts visitors for their own `GROQ_API_KEY` only if they choose to run a live query.
