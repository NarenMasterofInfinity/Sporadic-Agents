from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from ollama_client import OllamaLLMClient
import table_fixer.app as base_app

from .pipeline import RepairMode, TableFixer


base_app.RepairMode = RepairMode
base_app.TableFixer = TableFixer


def main() -> None:
    st.set_page_config(page_title="Table Fixer v2", page_icon="TF", layout="wide")
    base_app.inject_css()
    base_app.initialize_state()
    st.session_state.setdefault("llm_trace", [])

    st.markdown(
        """
        <section class="hero">
          <div>
            <p class="eyebrow">CSV column split repair</p>
            <h1>Table Fixer v2</h1>
            <p class="subcopy">Upload one extracted table, detect columns that need splitting, apply regex-based splits, and review the final repair plan before export.</p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Run")
        uploaded = st.file_uploader("CSV file", type=["csv"], accept_multiple_files=False)
        mode = st.selectbox("Repair mode", [mode.value for mode in RepairMode], index=0)
        use_llm = st.toggle("Use Ollama for confidence", value=True)
        model = st.text_input("Ollama model", value="gemma3:4b", disabled=not use_llm)
        base_url = st.text_input("Ollama URL", value="http://localhost:11434", disabled=not use_llm)
        st.caption("Default performs column splitting. Strong adds token-bounded cell-level repair checks after splitting.")
        start = st.button("Start flow", type="primary", use_container_width=True, disabled=uploaded is None)

    if start and uploaded is not None:
        run_flow(uploaded, mode, use_llm, model, base_url)

    if st.session_state.result is None:
        base_app.render_empty_state()
        return

    base_app.render_summary()
    render_llm_trace()
    base_app.render_review_controls()
    base_app.render_tables()


def run_flow(uploaded, mode: str, use_llm: bool, model: str, base_url: str) -> None:
    with st.spinner("Profiling CSV and generating repair actions..."):
        uploaded_bytes = uploaded.getvalue()
        original_headers, original_rows = base_app.parse_uploaded_csv(uploaded_bytes)
        suffix = Path(uploaded.name).suffix or ".csv"
        with tempfile.NamedTemporaryFile("wb", suffix=suffix, delete=False) as handle:
            handle.write(uploaded_bytes)
            input_path = Path(handle.name)

        llm_client = OllamaLLMClient(model=model, base_url=base_url, timeout=45.0) if use_llm else None
        fixer = TableFixer(mode=mode, llm_client=llm_client, use_llm=use_llm)
        result = fixer.fix_file(input_path, output_dir=Path(tempfile.mkdtemp(prefix="table_fixer_v2_app_")))
        actions = base_app.build_display_actions(original_headers, original_rows, result, llm_client if use_llm else None)

    st.session_state.result = result
    st.session_state.actions = actions
    st.session_state.original_headers = original_headers
    st.session_state.original_rows = original_rows
    st.session_state.non_delete_accepted = None
    st.session_state.delete_decisions = {}
    st.session_state.history = []
    st.session_state.future = []
    st.session_state.llm_status = "LLM confidence generated" if use_llm else "LLM disabled; deterministic confidence shown"
    st.session_state.llm_trace = list(getattr(result, "llm_trace", []))


def render_llm_trace() -> None:
    trace = st.session_state.get("llm_trace", [])
    st.divider()
    st.subheader("LLM Calls")
    if not trace:
        st.info("No LLM calls were made in this run.")
        return

    st.caption("Every v2 prompt and response is shown below, including parsed JSON and any errors.")
    for entry in trace:
        label = f"Call {entry.get('call_index', '?')}"
        error = entry.get("error")
        if error:
            label = f"{label} · error"
        with st.expander(label, expanded=False):
            st.caption("System")
            st.code(entry.get("system", ""), language="text")
            st.caption("Prompt")
            st.code(entry.get("prompt", ""), language="json")
            st.caption("Raw response")
            st.code(entry.get("response", ""), language="json")
            parsed = entry.get("parsed")
            if parsed is not None:
                st.caption("Parsed response")
                st.json(parsed)
            if error:
                st.error(error)


if __name__ == "__main__":
    main()
