"""Streamlit dashboard for BBC News Abstractive Summarization (XSum)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_io import SavedSummarizer, load_lead1_config, predict_lead1_batch  # noqa: E402
from src.text_utils import count_sentences, normalize_whitespace, word_count  # noqa: E402


st.set_page_config(
    page_title="BBC News Abstractive Summarization (XSum)",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _artifact_path(*parts: str) -> Path:
    """Resolve an artifact path at project root, falling back to outputs/ if present."""
    direct = PROJECT_ROOT.joinpath(*parts)
    if direct.exists():
        return direct
    legacy = PROJECT_ROOT.joinpath("outputs", *parts)
    if legacy.exists():
        return legacy
    return direct


@st.cache_resource(show_spinner="Loading fine-tuned BART summarization model...")
def get_summarizer() -> SavedSummarizer:
    model_dir = _artifact_path("models", "selected_model")
    if not model_dir.exists():
        raise FileNotFoundError(f"Saved model directory not found: {model_dir}")
    return SavedSummarizer(model_dir)


@st.cache_data(show_spinner=False)
def load_json_artifact(rel_parts: tuple[str, ...]) -> Any:
    path = _artifact_path(*rel_parts)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_experiments_df() -> pd.DataFrame:
    path = _artifact_path("training", "experiments.csv")
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_sample_articles() -> dict[str, str]:
    samples: dict[str, str] = {
        "Minimal Leeds Library (TASK.md)": (
            "A new public library opened in Leeds on Monday. "
            "More than 200 residents attended the launch."
        )
    }
    examples_path = _artifact_path("examples", "inference.jsonl")
    if examples_path.exists():
        label_map = {
            "ex_02_short_energy": "Short Offshore Wind (ex_02_short_energy)",
            "ex_03_medium_rail": "Medium Rail Delays (ex_03_medium_rail)",
            "ex_04_long_truncated": "Long Urban Trees >512 tok (ex_04_long_truncated)",
        }
        for line in examples_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ex_id = row.get("id", "")
            doc = row.get("document", "")
            if ex_id == "ex_01_minimal" or not doc:
                continue
            samples[label_map.get(ex_id, ex_id)] = doc
    samples["Custom Input"] = ""
    return samples


@st.cache_data(show_spinner=False)
def load_evaluation_summary() -> pd.DataFrame:
    path = _artifact_path("predictions", "evaluation.jsonl")
    if not path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            rows.append(
                {
                    "model": rec.get("model"),
                    "rouge1": rec.get("rouge1"),
                    "rouge2": rec.get("rouge2"),
                    "rougeL": rec.get("rougeL"),
                    "pred_words": rec.get("pred_words"),
                    "pred_sentences": rec.get("pred_sentences"),
                }
            )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    grouped = (
        df.groupby("model", as_index=False)[
            ["rouge1", "rouge2", "rougeL", "pred_words", "pred_sentences"]
        ]
        .mean()
        .sort_values("rougeL", ascending=False)
    )
    return grouped


@st.cache_data(show_spinner=False)
def run_cached_inference(doc_text: str) -> dict[str, Any]:
    summarizer = get_summarizer()
    res = summarizer.generate_batch([doc_text])[0]
    lead1_summary = predict_lead1_batch([doc_text])[0]
    return {
        "model": res,
        "lead1_summary": lead1_summary,
        "lead1_sentence_count": count_sentences(lead1_summary),
        "lead1_words": word_count(lead1_summary),
        "summary_words": word_count(res["summary"]),
    }


def render_live_summarization() -> None:
    st.title("BBC News Abstractive Summarization (XSum)")
    st.caption(
        "Generate a single-sentence English abstractive summary using the fine-tuned "
        "encoder–decoder and compare against the deterministic Lead-1 baseline."
    )

    effective_cfg = load_json_artifact(("effective_config.json",)) or {}
    models_dir = _artifact_path("models")
    lead1_cfg = {}
    if (models_dir / "lead1" / "config.json").exists():
        lead1_cfg = load_lead1_config(models_dir)

    with st.expander("Loaded Model & Decoding Configuration", expanded=False):
        pre = effective_cfg.get("preprocessing", {})
        dec = effective_cfg.get("decoding_config", {})
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Selected Model & Preprocessing**")
            st.json(
                {
                    "base_model_name": pre.get("base_model_name", "facebook/bart-base"),
                    "max_input_length": pre.get("max_input_length", 512),
                    "max_target_length": pre.get("max_target_length", 64),
                    "normalization": pre.get(
                        "normalization", "Unicode NFKC + whitespace collapse"
                    ),
                    "lead1_rule": lead1_cfg.get("strategy", "first_sentence"),
                }
            )
        with c2:
            st.markdown("**Locked Decoding Configuration**")
            st.json(dec)

    samples = load_sample_articles()
    sample_names = list(samples.keys())

    if "selected_sample_name" not in st.session_state:
        st.session_state["selected_sample_name"] = sample_names[0]
    if "article_input" not in st.session_state:
        st.session_state["article_input"] = samples[sample_names[0]]

    def _on_sample_change() -> None:
        chosen = st.session_state["sample_selector"]
        st.session_state["selected_sample_name"] = chosen
        st.session_state["article_input"] = samples[chosen]

    st.selectbox(
        "Load a sample article (or type/paste your own below)",
        options=sample_names,
        index=sample_names.index(st.session_state["selected_sample_name"]),
        key="sample_selector",
        on_change=_on_sample_change,
    )

    article_text = st.text_area(
        "Source BBC News Article",
        key="article_input",
        height=175,
        placeholder="Paste a BBC News article here...",
    )

    btn_col, note_col = st.columns([1.2, 4.8], vertical_alignment="center")
    with btn_col:
        clicked = st.button("Generate Summary", type="primary", use_container_width=True)
    with note_col:
        st.caption(
            "Input validation rejects empty or whitespace-only text and flags inputs "
            "exceeding 512 tokens (`source_truncated=true`)."
        )

    cleaned = normalize_whitespace(article_text)
    if not cleaned:
        if clicked:
            st.error(
                "Validation Error: Source article text is empty or whitespace-only. "
                "Please enter a valid English article."
            )
        else:
            st.info("Enter or select an article above and click **Generate Summary**.")
        return

    try:
        output = run_cached_inference(article_text)
    except Exception as exc:
        st.error(f"Inference error: {exc}")
        return

    res = output["model"]
    if res["source_truncated"]:
        st.warning(
            f"Source article has {res['source_tokens']} tokens, exceeding the "
            f"{res['max_input_length']}-token encoder limit (`source_truncated=true`). "
            "Tokens beyond 512 were truncated."
        )

    st.subheader("Inference Output (Contract Fields)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Source Tokens", f"{res['source_tokens']} / {res['max_input_length']}")
    m2.metric("source_truncated", "true" if res["source_truncated"] else "false")
    m3.metric("sentence_count", str(res["sentence_count"]))
    m4.metric("Summary Words", str(output["summary_words"]))

    st.subheader("Selected Model Summary")
    st.success(res["summary"])

    st.subheader("Lead-1 Baseline Comparison")
    st.info(output["lead1_summary"])
    st.caption(
        f"Lead-1 sentence_count: {output['lead1_sentence_count']} | "
        f"Words: {output['lead1_words']}"
    )

    payload = {
        "summary": res["summary"],
        "source_truncated": res["source_truncated"],
        "sentence_count": res["sentence_count"],
        "source_tokens": res["source_tokens"],
        "max_input_length": res["max_input_length"],
    }
    with st.expander("JSON Inference Payload", expanded=True):
        st.json(payload)


def render_evaluation_and_figures() -> None:
    st.title("Evaluation, Audit & Visualizations")

    data_audit = load_json_artifact(("data_audit.json",)) or {}
    experiments_df = load_experiments_df()
    final_metrics = load_json_artifact(("metrics", "final.json")) or {}

    # 1. Dataset Audit & Split Summary
    st.subheader("1. Dataset Audit & Split Summary")
    splits_data = data_audit.get("splits", {})
    audit_rows = []
    for split_name in ("train", "validation", "test"):
        sp = splits_data.get(split_name, {})
        if not sp:
            continue
        audit_rows.append(
            {
                "Split": split_name,
                "Initial": f"{sp.get('initial_rows', 0):,}",
                "Cleaned": f"{sp.get('valid_after_cleaning_rows', 0):,}",
                "Selected": f"{sp.get('final_selected_rows', 0):,}",
                "Excluded": f"{sp.get('excluded_rows', 0):,}",
                "Doc Med (w)": f"{int(round(sp.get('document_words_valid', {}).get('median', 0)))}",
                "Doc p95 (w)": f"{int(round(sp.get('document_words_valid', {}).get('p95', 0)))}",
                "Ref 1-Sent": f"{sp.get('one_sentence_reference_rate_pct', 0.0):.2f}%",
                "Truncated": f"{sp.get('truncation', {}).get('truncated_pct_valid', 0.0):.2f}%",
            }
        )
    if audit_rows:
        st.dataframe(pd.DataFrame(audit_rows), hide_index=True, use_container_width=True)

    # 2. Validation Experiments & Model Selection
    st.subheader("2. Validation Experiments & Model Selection")
    st.caption(
        "Validation set n=1,500 (stratified by train length terciles); "
        "fine-tuned model trained on 20,000 train examples."
    )
    if not experiments_df.empty:
        exp_rows = []
        for _, row in experiments_df.iterrows():
            def _fmt_r(val: Any) -> str:
                return "—" if pd.isna(val) else f"{float(val):.2f}"

            def _fmt_pct(val: Any) -> str:
                return "—" if pd.isna(val) else f"{float(val):.1f}%"

            exp_rows.append(
                {
                    "Experiment": row.get("experiment_id", ""),
                    "Model": row.get("model_name", ""),
                    "Decoding": row.get("decoding_strategy", ""),
                    "R-1": _fmt_r(row.get("val_rouge1")),
                    "R-2": _fmt_r(row.get("val_rouge2")),
                    "R-L": _fmt_r(row.get("val_rougeL")),
                    "1-Sent": _fmt_pct(row.get("val_one_sentence_rate")),
                    "Time (s)": f"{float(row.get('duration_sec', 0.0)):.1f}",
                    "Status": row.get("status", ""),
                }
            )
        st.dataframe(pd.DataFrame(exp_rows), hide_index=True, use_container_width=True)

    # 3. Locked Test Split Results
    st.subheader("3. Locked Test Split Results (Lead-1 vs Selected Model)")
    test_res = final_metrics.get("test_results", {})
    lead1_overall = test_res.get("lead1", {}).get("overall", {})
    sel_overall = test_res.get("selected_model", {}).get("overall", {})
    deltas = test_res.get("delta_selected_minus_lead1", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Test ROUGE-1",
        f"{sel_overall.get('rouge1', 0.0):.2f}",
        f"{deltas.get('rouge1_diff', 0.0):+.2f} vs Lead-1",
    )
    c2.metric(
        "Test ROUGE-2",
        f"{sel_overall.get('rouge2', 0.0):.2f}",
        f"{deltas.get('rouge2_diff', 0.0):+.2f} vs Lead-1",
    )
    c3.metric(
        "Test ROUGE-L (Primary)",
        f"{sel_overall.get('rougeL', 0.0):.2f}",
        f"{deltas.get('rougeL_diff', 0.0):+.2f} vs Lead-1",
    )
    c4.metric(
        "1-Sentence Compliance",
        f"{sel_overall.get('one_sentence_rate', 0.0):.2f}%",
        f"{deltas.get('one_sentence_rate_diff', 0.0):+.2f}%",
    )

    if lead1_overall and sel_overall:
        comp_rows = [
            {
                "Model": "Lead-1 Baseline",
                "Test N": lead1_overall.get("count", 0),
                "ROUGE-1": f"{lead1_overall.get('rouge1', 0.0):.4f}",
                "ROUGE-2": f"{lead1_overall.get('rouge2', 0.0):.4f}",
                "ROUGE-L": f"{lead1_overall.get('rougeL', 0.0):.4f}",
                "Avg Words": f"{lead1_overall.get('avg_pred_words', 0.0):.4f}",
                "1-Sent (%)": f"{lead1_overall.get('one_sentence_rate', 0.0):.4f}",
                "Empty (%)": f"{lead1_overall.get('empty_output_rate', 0.0):.4f}",
            },
            {
                "Model": test_res.get("selected_model", {}).get("model", "facebook/bart-base"),
                "Test N": sel_overall.get("count", 0),
                "ROUGE-1": f"{sel_overall.get('rouge1', 0.0):.4f}",
                "ROUGE-2": f"{sel_overall.get('rouge2', 0.0):.4f}",
                "ROUGE-L": f"{sel_overall.get('rougeL', 0.0):.4f}",
                "Avg Words": f"{sel_overall.get('avg_pred_words', 0.0):.4f}",
                "1-Sent (%)": f"{sel_overall.get('one_sentence_rate', 0.0):.4f}",
                "Empty (%)": f"{sel_overall.get('empty_output_rate', 0.0):.4f}",
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, use_container_width=True)

    # 4. Test Breakdown by Document Length & Truncation
    st.subheader("4. Test Breakdown by Document Length & Truncation")
    lead1_len = test_res.get("lead1", {}).get("by_doc_length_group", {})
    sel_len = test_res.get("selected_model", {}).get("by_doc_length_group", {})
    lead1_trunc = test_res.get("lead1", {}).get("by_source_truncated", {})
    sel_trunc = test_res.get("selected_model", {}).get("by_source_truncated", {})

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**By Document Length Group (Train Terciles)**")
        len_rows = []
        for grp in ("short", "medium", "long"):
            s_grp = sel_len.get(grp, {})
            l_grp = lead1_len.get(grp, {})
            if s_grp:
                len_rows.append(
                    {
                        "Group": grp,
                        "Support (n)": s_grp.get("count", 0),
                        "Lead-1 ROUGE-L": f"{l_grp.get('rougeL', 0.0):.4f}",
                        "facebook/bart-base ROUGE-L": f"{s_grp.get('rougeL', 0.0):.4f}",
                    }
                )
        if len_rows:
            st.dataframe(pd.DataFrame(len_rows), hide_index=True, use_container_width=True)

    with col_right:
        st.markdown("**By Source Truncation Status**")
        trunc_rows = []
        for flag in ("False", "True"):
            s_tr = sel_trunc.get(flag, {})
            l_tr = lead1_trunc.get(flag, {})
            if s_tr:
                trunc_rows.append(
                    {
                        "Truncated": flag,
                        "Support (n)": s_tr.get("count", 0),
                        "Lead-1 ROUGE-L": f"{l_tr.get('rougeL', 0.0):.4f}",
                        "facebook/bart-base ROUGE-L": f"{s_tr.get('rougeL', 0.0):.4f}",
                    }
                )
        if trunc_rows:
            st.dataframe(pd.DataFrame(trunc_rows), hide_index=True, use_container_width=True)

    # 5. Mandatory Pipeline Figures
    st.subheader("5. Mandatory Pipeline Figures")
    figure_names = [
        "01_document_summary_lengths.png",
        "02_source_truncation.png",
        "03_test_rouge_comparison.png",
        "04_generated_summary_lengths.png",
    ]
    for fname in figure_names:
        fig_path = _artifact_path("figures", fname)
        st.caption(fname)
        if fig_path.exists():
            st.image(str(fig_path), use_container_width=True)
        else:
            st.warning(f"Figure not found: {fig_path}")


def render_error_and_factuality_audit() -> None:
    st.title("Error & Factuality Audit (Test Split)")

    samples = load_json_artifact(("metrics", "error_analysis_samples.json")) or []
    buckets = []
    for item in samples:
        b = item.get("audit_bucket", "unknown")
        if b not in buckets:
            buckets.append(b)

    selected_bucket = st.selectbox(
        "Filter Audit Bucket",
        options=["All Buckets"] + buckets,
        index=0,
    )

    if selected_bucket == "All Buckets":
        filtered = samples
    else:
        filtered = [s for s in samples if s.get("audit_bucket") == selected_bucket]

    st.caption(f"Showing {len(filtered)} traceable test examples:")

    for sample in filtered:
        with st.container(border=True):
            st.markdown(
                f"**ID `{sample.get('example_id', '')}`** | "
                f"Bucket: `{sample.get('audit_bucket', '')}` | "
                f"Length group: `{sample.get('doc_length_group', '')}` | "
                f"Truncated: `{sample.get('source_truncated', False)}` "
                f"({sample.get('source_tokens', 0)} tok)"
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Model ROUGE-1", f"{float(sample.get('model_rouge1', 0.0)):.2f}")
            m2.metric("Model ROUGE-2", f"{float(sample.get('model_rouge2', 0.0)):.2f}")
            m3.metric("Model ROUGE-L", f"{float(sample.get('model_rougeL', 0.0)):.2f}")
            m4.metric(
                "Delta vs Lead-1",
                f"{float(sample.get('rougeL_delta_vs_lead1', 0.0)):+.2f}",
            )

            st.markdown(f"- **Reference:** {sample.get('target', '')}")
            st.markdown(f"- **Selected Model:** {sample.get('model_prediction', '')}")
            st.markdown(f"- **Lead-1 Baseline:** {sample.get('lead1_prediction', '')}")

            with st.expander("Show Source Article Text", expanded=False):
                st.write(sample.get("document", ""))

    st.subheader("Prediction Length & ROUGE Summary Table (Test)")
    eval_summary = load_evaluation_summary()
    if not eval_summary.empty:
        formatted = eval_summary.copy()
        for col in ("rouge1", "rouge2", "rougeL", "pred_words", "pred_sentences"):
            formatted[col] = formatted[col].map(lambda x: f"{float(x):.4f}")
        st.dataframe(formatted, hide_index=True, use_container_width=True)


def main() -> None:
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Page",
            options=[
                "Live Summarization",
                "Evaluation & Figures",
                "Error & Factuality Audit",
            ],
            index=0,
        )
        st.divider()
        st.caption("Output dir: `project root`")

    if page == "Live Summarization":
        render_live_summarization()
    elif page == "Evaluation & Figures":
        render_evaluation_and_figures()
    else:
        render_error_and_factuality_audit()


if __name__ == "__main__":
    main()
