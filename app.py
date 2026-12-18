"""Portfolio dashboard for llm-eval-harness."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

REPORTS_DIR = Path("reports")
CONFIGS_DIR = Path("configs")
GOLD_DATASET_PATH = Path("data/processed/gold_dataset_v1.jsonl")
SKIP_REPORT_FILES = {"baseline_metrics.json", "judge_validation.json"}
DEFAULT_MAX_FAITHFULNESS_DROP = 0.03

QUALITY_METRICS = [
    ("avg_context_recall", "Context Recall"),
    ("avg_faithfulness", "Faithfulness"),
    ("avg_abstention_acc", "Abstention Accuracy"),
    ("format_compliance", "Format Compliance"),
]

STATUS_FILTERS = [
    "all",
    "failed context recall",
    "failed faithfulness",
    "failed format compliance",
    "failed abstention",
]


@st.cache_data
def load_json_file(path_str: str) -> dict[str, Any] | None:
    """Load a JSON file safely, returning None on missing or invalid JSON."""
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data
def load_gold_lookup(path_str: str) -> dict[str, dict[str, Any]]:
    """Load gold evaluation samples keyed by sample ID for enriching Failure Explorer."""
    path = Path(path_str)
    if not path.exists():
        return {}
    lookup: dict[str, dict[str, Any]] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if "id" in item:
                lookup[item["id"]] = item
    except (OSError, json.JSONDecodeError):
        return {}
    return lookup


@st.cache_data
def load_faithfulness_tolerance() -> float:
    """Read max_faithfulness_drop from configs/baseline.yaml, falling back to 0.03."""
    cfg_path = CONFIGS_DIR / "baseline.yaml"
    if not cfg_path.exists():
        return DEFAULT_MAX_FAITHFULNESS_DROP
    try:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        return float(cfg.get("thresholds", {}).get("max_faithfulness_drop", DEFAULT_MAX_FAITHFULNESS_DROP))
    except (OSError, yaml.YAMLError, TypeError, ValueError):
        return DEFAULT_MAX_FAITHFULNESS_DROP


def list_candidate_reports() -> list[Path]:
    """Return candidate report JSON paths sorted newest-first."""
    if not REPORTS_DIR.exists():
        return []
    candidates = [
        p
        for p in REPORTS_DIR.glob("*.json")
        if p.name not in SKIP_REPORT_FILES
    ]
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)


def extract_summary(report_data: dict[str, Any] | None) -> dict[str, Any]:
    """Extract summary metrics from either nested or flat report JSON."""
    if not report_data:
        return {}
    if isinstance(report_data.get("summary"), dict):
        return report_data["summary"]
    return report_data


def format_metric_value(value: Any, is_percent: bool = False, suffix: str = "") -> str:
    """Format a KPI value cleanly for st.metric."""
    if value is None or pd.isna(value):
        return "N/A"
    if is_percent:
        return f"{float(value):.2%}"
    if isinstance(value, int):
        return f"{value:,}{suffix}"
    return f"{float(value):,.2f}{suffix}"


def compute_delta(
    candidate_val: Any,
    baseline_val: Any,
    is_percent: bool = False,
    suffix: str = "",
) -> str | None:
    """Compute a formatted delta string between candidate and baseline values."""
    if candidate_val is None or baseline_val is None:
        return None
    if pd.isna(candidate_val) or pd.isna(baseline_val):
        return None
    diff = float(candidate_val) - float(baseline_val)
    if is_percent:
        return f"{diff:+.2%}"
    if isinstance(candidate_val, int) and isinstance(baseline_val, int):
        return f"{int(diff):+,}{suffix}"
    return f"{diff:+,.2f}{suffix}"


def render_ab_overview(
    baseline_summary: dict[str, Any],
    candidate_summary: dict[str, Any],
    candidate_label: str,
) -> None:
    """Render Tab 1: A/B Benchmark Overview."""
    st.subheader("Regression Gate")
    base_faith = baseline_summary.get("avg_faithfulness")
    cand_faith = candidate_summary.get("avg_faithfulness")
    max_drop = load_faithfulness_tolerance()

    if base_faith is None or cand_faith is None:
        st.warning("Cannot evaluate regression gate: `avg_faithfulness` is missing in baseline or candidate.")
    else:
        faith_delta = float(cand_faith) - float(base_faith)
        if faith_delta < -max_drop:
            st.error(
                f"**FAILED** — Candidate faithfulness ({cand_faith:.4f}) dropped by "
                f"{abs(faith_delta):.4f} vs. Baseline ({base_faith:.4f}), exceeding tolerance ({max_drop:.4f})."
            )
        else:
            st.success(
                f"**PASSED** — Candidate faithfulness ({cand_faith:.4f}) is within tolerance "
                f"({max_drop:.4f}) of Baseline ({base_faith:.4f}, delta `{faith_delta:+.4f}`)."
            )

    st.subheader(f"Baseline vs. Candidate KPIs (`{candidate_label}`)")
    kpi_specs = [
        ("avg_context_recall", "Context Recall", True, "", "normal"),
        ("avg_faithfulness", "Faithfulness", True, "", "normal"),
        ("avg_abstention_acc", "Abstention Accuracy", True, "", "normal"),
        ("format_compliance", "Format Compliance", True, "", "normal"),
        ("p95_latency_ms", "P95 Latency", False, " ms", "inverse"),
        ("total_tokens", "Total Tokens", False, "", "inverse"),
    ]

    cols = st.columns(3)
    for idx, (key, label, is_pct, suffix, delta_color) in enumerate(kpi_specs):
        base_val = baseline_summary.get(key)
        cand_val = candidate_summary.get(key)
        with cols[idx % 3]:
            st.metric(
                label=label,
                value=format_metric_value(cand_val, is_percent=is_pct, suffix=suffix),
                delta=compute_delta(cand_val, base_val, is_percent=is_pct, suffix=suffix),
                delta_color=delta_color,
                help=f"Baseline: {format_metric_value(base_val, is_percent=is_pct, suffix=suffix)}",
            )

    st.subheader("Quality Metrics Comparison")
    metric_labels = [label for _, label in QUALITY_METRICS]
    base_scores = [baseline_summary.get(key) or 0.0 for key, _ in QUALITY_METRICS]
    cand_scores = [candidate_summary.get(key) or 0.0 for key, _ in QUALITY_METRICS]

    fig = go.Figure(
        data=[
            go.Bar(
                name=f"Baseline ({baseline_summary.get('experiment', 'baseline')})",
                x=metric_labels,
                y=base_scores,
                text=[f"{v:.2%}" for v in base_scores],
                textposition="auto",
                marker_color="#64748b",
            ),
            go.Bar(
                name=f"Candidate ({candidate_summary.get('experiment', candidate_label)})",
                x=metric_labels,
                y=cand_scores,
                text=[f"{v:.2%}" for v in cand_scores],
                textposition="auto",
                marker_color="#2563eb",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Score", range=[0.0, 1.08], tickformat=".0%"),
        xaxis=dict(title="Metric"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20),
        height=420,
    )
    st.plotly_chart(fig, width="stretch")


def apply_status_filter(df: pd.DataFrame, status_choice: str) -> pd.DataFrame:
    """Filter details DataFrame by a specific failure status."""
    if status_choice == "all" or df.empty:
        return df
    if status_choice == "failed context recall" and "context_recall" in df.columns:
        return df[df["context_recall"].notna() & (df["context_recall"] < 1.0)]
    if status_choice == "failed faithfulness" and "faithfulness" in df.columns:
        return df[df["faithfulness"].notna() & (df["faithfulness"] < 1.0)]
    if status_choice == "failed format compliance" and "format_ok" in df.columns:
        return df[df["format_ok"].notna() & (df["format_ok"] < 1.0)]
    if status_choice == "failed abstention" and "abstention_acc" in df.columns:
        return df[df["abstention_acc"].notna() & (df["abstention_acc"] < 1.0)]
    return df


def render_failure_explorer(report_data: dict[str, Any] | None, report_name: str) -> None:
    """Render Tab 2: Failure Explorer."""
    if not report_data:
        st.warning("No candidate report selected or report could not be loaded.")
        return

    details = report_data.get("details")
    if not isinstance(details, list) or not details:
        st.warning(f"Report `{report_name}` does not contain a non-empty `details` array.")
        return

    df = pd.DataFrame(details)
    gold_lookup = load_gold_lookup(str(GOLD_DATASET_PATH))

    categories_in_data = sorted(df["category"].dropna().unique().tolist()) if "category" in df.columns else []
    category_options = ["all", "factual", "multi_hop", "unanswerable"]
    for cat in categories_in_data:
        if cat not in category_options:
            category_options.append(cat)

    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        selected_category = st.selectbox("Category", category_options, key="explorer_category")
    with filter_col2:
        selected_status = st.selectbox("Status", STATUS_FILTERS, key="explorer_status")

    filtered_df = df.copy()
    if selected_category != "all" and "category" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["category"] == selected_category]
    filtered_df = apply_status_filter(filtered_df, selected_status).reset_index(drop=True)

    st.caption(f"Showing {len(filtered_df)} of {len(df)} samples from `{report_name}`")
    if filtered_df.empty:
        st.info("No samples match the current filters.")
        return

    event = st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="failure_explorer_table",
    )

    selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
    row_ids = filtered_df["id"].tolist() if "id" in filtered_df.columns else [str(i) for i in range(len(filtered_df))]

    if selected_rows:
        selected_idx = selected_rows[0]
    else:
        chosen_id = st.selectbox("Select sample to inspect", row_ids, key="explorer_sample_select")
        selected_idx = row_ids.index(chosen_id)

    row = filtered_df.iloc[selected_idx].to_dict()
    sample_id = row.get("id", "unknown")
    gold_item = gold_lookup.get(sample_id, {})

    with st.expander(f"Sample Details — `{sample_id}` ({row.get('category', 'N/A')})", expanded=True):
        question_text = row.get("question") or gold_item.get("question") or "Not available"
        ideal_answer = row.get("ideal_answer") or gold_item.get("ideal_answer") or "Not available"
        model_answer = row.get("answer") or "Not recorded in this report JSON"
        expected_chunks = row.get("expected_source_chunk_ids") or gold_item.get("expected_source_chunk_ids") or []
        retrieved_chunks = row.get("retrieved_chunk_ids")
        faith_reason = row.get("faithfulness_reason") or "N/A"

        st.markdown(f"**Question:** {question_text}")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Ideal Answer**")
            st.info(ideal_answer)
        with col_b:
            st.markdown("**Model Answer**")
            st.write(model_answer)

        chunk_col1, chunk_col2 = st.columns(2)
        with chunk_col1:
            st.markdown("**Expected `chunk_id`s**")
            st.code(json.dumps(expected_chunks, indent=2), language="json")
        with chunk_col2:
            st.markdown("**Retrieved `chunk_id`s**")
            if retrieved_chunks is not None:
                st.code(json.dumps(retrieved_chunks, indent=2), language="json")
            else:
                st.caption("Not recorded in this report JSON.")

        st.markdown(f"**Judge Faithfulness Reason (score: `{row.get('faithfulness', 'N/A')}`):**")
        st.write(faith_reason)


def render_judge_and_playground() -> None:
    """Render Tab 3: Judge Calibration & Live Playground."""
    st.subheader("Judge Calibration (Cohen's Kappa)")
    judge_path = REPORTS_DIR / "judge_validation.json"
    judge_data = load_json_file(str(judge_path))

    if not judge_data:
        st.warning("`reports/judge_validation.json` was not found or could not be parsed.")
    else:
        kappa = judge_data.get("cohen_kappa", {})
        threshold = judge_data.get("reliable_threshold", 0.7)
        st.caption(
            f"Samples: {judge_data.get('num_samples', 'N/A')} | "
            f"Judge A: `{judge_data.get('judge_a', 'N/A')}` | "
            f"Judge B: `{judge_data.get('judge_b', 'N/A')}` | "
            f"Reliability Threshold: `{threshold}`"
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Judge A vs. Human", f"{kappa.get('judge_a_vs_human', 0.0):.2f}")
        c2.metric("Judge B vs. Human", f"{kappa.get('judge_b_vs_human', 0.0):.2f}")
        c3.metric("Judge A vs. Judge B", f"{kappa.get('judge_a_vs_judge_b', 0.0):.2f}")

    st.divider()
    with st.expander("Live RAG Playground", expanded=False):
        st.caption(
            "Bring your own Groq API key to test retrieval and structured `QAWithCitations` generation live. "
            "Your key is kept only in memory for this session."
        )
        api_key = st.text_input("GROQ_API_KEY", type="password", placeholder="gsk_...")

        available_configs = sorted(p.name for p in CONFIGS_DIR.glob("*.yaml")) if CONFIGS_DIR.exists() else []
        if not available_configs:
            st.warning("No YAML configs found in `configs/`.")
            return

        default_configs = [c for c in ["baseline.yaml", "hybrid_rerank.yaml"] if c in available_configs]
        config_options = default_configs + [c for c in available_configs if c not in default_configs]

        col_cfg, col_q = st.columns([1, 2])
        with col_cfg:
            selected_config = st.selectbox("Pipeline Config", config_options, key="playground_config")
        with col_q:
            question = st.text_input(
                "Question",
                placeholder="e.g., What AP score does ED-Pose achieve on CrowdPose?",
                key="playground_question",
            )

        if st.button("Run Live RAG", type="primary", key="playground_run"):
            if not api_key.strip():
                st.warning("Please paste your `GROQ_API_KEY` above before running the Live RAG Playground.")
                return
            if not question.strip():
                st.warning("Please enter a question to query the RAG pipeline.")
                return

            os.environ["GROQ_API_KEY"] = api_key.strip()
            cfg_path = CONFIGS_DIR / selected_config
            try:
                from src.rag.pipeline import RAGPipeline

                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                with st.spinner(f"Running `{selected_config}` pipeline..."):
                    pipeline = RAGPipeline(cfg)
                    result = pipeline.run(question.strip())

                st.markdown("**Generated `QAWithCitations` JSON**")
                st.json(result["parsed"].model_dump())

                st.markdown(f"**Retrieved Chunks ({len(result['retrieved_chunks'])})**")
                for chunk in result["retrieved_chunks"]:
                    with st.expander(f"`{chunk['chunk_id']}` (doc: `{chunk.get('doc_id', 'unknown')}`)", expanded=False):
                        st.write(chunk["text"])
            except Exception as exc:
                st.error(f"Live RAG execution failed: {exc}")


def main() -> None:
    st.set_page_config(page_title="LLM Eval Harness", layout="wide")
    st.title("LLM Eval Harness Dashboard")

    baseline_data = load_json_file(str(REPORTS_DIR / "baseline_metrics.json"))
    candidate_paths = list_candidate_reports()

    selected_candidate_path: Path | None = None
    candidate_data: dict[str, Any] | None = None

    if candidate_paths:
        report_names = [p.name for p in candidate_paths]
        selected_name = st.sidebar.selectbox(
            "Candidate Report",
            report_names,
            index=0,
            help="Defaults to the most recently modified report in reports/.",
        )
        selected_candidate_path = REPORTS_DIR / selected_name
        candidate_data = load_json_file(str(selected_candidate_path))
    else:
        st.sidebar.warning("No candidate reports found in `reports/`.")

    tab1, tab2, tab3 = st.tabs([
        "A/B Benchmark Overview",
        "Failure Explorer",
        "Judge Calibration & Live Playground",
    ])

    with tab1:
        if not REPORTS_DIR.exists():
            st.warning("`reports/` directory does not exist. Run an evaluation first to generate reports.")
        elif baseline_data is None:
            st.warning("`reports/baseline_metrics.json` was not found or could not be parsed.")
        elif candidate_data is None or selected_candidate_path is None:
            st.warning("No candidate report JSONs found in `reports/`.")
        else:
            render_ab_overview(
                extract_summary(baseline_data),
                extract_summary(candidate_data),
                selected_candidate_path.name,
            )

    with tab2:
        if not REPORTS_DIR.exists() or selected_candidate_path is None:
            st.warning("No candidate report available in `reports/` to explore.")
        else:
            render_failure_explorer(candidate_data, selected_candidate_path.name)

    with tab3:
        render_judge_and_playground()


if __name__ == "__main__":
    main()
