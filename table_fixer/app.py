from __future__ import annotations

import csv
import io
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import streamlit as st

from ollama_client import OllamaClientError, OllamaLLMClient

from .models import RepairLogEntry
from .pipeline import RepairMode, TableFixer


DELETE_ACTIONS = {"remove_contamination"}


def main() -> None:
    st.set_page_config(page_title="Table Fixer", page_icon="TF", layout="wide")
    inject_css()
    initialize_state()

    st.markdown(
        """
        <section class="hero">
          <div>
            <p class="eyebrow">CSV structural repair</p>
            <h1>Table Fixer</h1>
            <p class="subcopy">Upload one extracted table, inspect every proposed change, and approve the final repair plan before export.</p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Run")
        uploaded = st.file_uploader("CSV file", type=["csv"], accept_multiple_files=False)
        mode = st.selectbox("Repair mode", [mode.value for mode in RepairMode], index=2)
        use_llm = st.toggle("Use Ollama for confidence", value=True)
        model = st.text_input("Ollama model", value="gemma3:4b", disabled=not use_llm)
        base_url = st.text_input("Ollama URL", value="http://localhost:11434", disabled=not use_llm)
        st.caption("LLM context is compact: action, reason, row before/after. The full CSV is not sent.")
        start = st.button("Start flow", type="primary", use_container_width=True, disabled=uploaded is None)

    if start and uploaded is not None:
        run_flow(uploaded, mode, use_llm, model, base_url)

    if st.session_state.result is None:
        render_empty_state()
        return

    render_summary()
    render_review_controls()
    render_tables()


def initialize_state() -> None:
    defaults = {
        "result": None,
        "actions": [],
        "original_headers": [],
        "original_rows": [],
        "non_delete_accepted": None,
        "delete_decisions": {},
        "history": [],
        "future": [],
        "llm_status": "Not run",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def run_flow(uploaded: Any, mode: str, use_llm: bool, model: str, base_url: str) -> None:
    with st.spinner("Profiling CSV and generating repair actions..."):
        uploaded_bytes = uploaded.getvalue()
        original_headers, original_rows = parse_uploaded_csv(uploaded_bytes)
        suffix = Path(uploaded.name).suffix or ".csv"
        with tempfile.NamedTemporaryFile("wb", suffix=suffix, delete=False) as handle:
            handle.write(uploaded_bytes)
            input_path = Path(handle.name)

        llm_client = OllamaLLMClient(model=model, base_url=base_url, timeout=45.0) if use_llm else None
        fixer = TableFixer(mode=mode, llm_client=llm_client, use_llm=use_llm)
        result = fixer.fix_file(input_path, output_dir=Path(tempfile.mkdtemp(prefix="table_fixer_app_")))
        actions = build_display_actions(original_headers, original_rows, result, llm_client if use_llm else None)

    st.session_state.result = result
    st.session_state.actions = actions
    st.session_state.original_headers = original_headers
    st.session_state.original_rows = original_rows
    st.session_state.non_delete_accepted = None
    st.session_state.delete_decisions = {}
    st.session_state.history = []
    st.session_state.future = []
    st.session_state.llm_status = "LLM confidence generated" if use_llm else "LLM disabled; deterministic confidence shown"


def parse_uploaded_csv(uploaded_bytes: bytes) -> tuple[list[str], list[list[str]]]:
    text = uploaded_bytes.decode("utf-8-sig")
    rows = [list(row) for row in csv.reader(io.StringIO(text))]
    if not rows:
        return [], []
    width = max(len(row) for row in rows)
    padded = [[*row, *([""] * (width - len(row)))] for row in rows]
    return padded[0], padded[1:]


def build_display_actions(
    original_headers: list[str],
    original_rows: list[list[str]],
    result: Any,
    client: OllamaLLMClient | None,
) -> list[dict[str, Any]]:
    actions = []
    structural_entries = structural_diff_entries(original_headers, original_rows, result)
    actions.extend(enrich_actions(structural_entries, client))
    actions.extend(enrich_actions(result.repair_log, client))
    return actions


def structural_diff_entries(
    original_headers: list[str],
    original_rows: list[list[str]],
    result: Any,
) -> list[RepairLogEntry]:
    entries: list[RepairLogEntry] = []
    final_headers = result.table.headers
    final_rows = result.table.raw_rows()

    if original_headers and original_headers != final_headers:
        entries.append(
            RepairLogEntry(
                row_id=-1,
                action="reconstruct_header",
                source="app_structural_diff",
                confidence=0.88,
                reason_code="header_shape_changed",
                before=list(original_headers),
                after=list(final_headers),
                applied=True,
            )
        )

    logged_changed_rows = {
        entry.row_id
        for entry in result.repair_log
        if entry.after is not None and entry.after != entry.before
    }
    shared_count = min(len(original_rows), len(final_rows))
    for row_id in range(shared_count):
        before = original_rows[row_id]
        after = final_rows[row_id]
        if rows_equivalent_for_display(before, after) or row_id in logged_changed_rows:
            continue
        entries.append(
            RepairLogEntry(
                row_id=row_id,
                action="reconstruct_row_structure",
                source="app_structural_diff",
                confidence=0.86,
                reason_code="row_shape_or_cells_changed_before_action_log",
                before=list(before),
                after=list(after),
                applied=True,
            )
        )

    for row_id in range(shared_count, len(final_rows)):
        entries.append(
            RepairLogEntry(
                row_id=row_id,
                action="reconstruct_row_inserted",
                source="app_structural_diff",
                confidence=0.72,
                reason_code="row_exists_after_structure_reconstruction",
                before=[],
                after=list(final_rows[row_id]),
                applied=True,
            )
        )
    return entries


def rows_equivalent_for_display(before: list[str], after: list[str]) -> bool:
    return trim_trailing_blanks(before) == trim_trailing_blanks(after)


def trim_trailing_blanks(row: list[str]) -> list[str]:
    trimmed = list(row)
    while trimmed and not str(trimmed[-1]).strip():
        trimmed.pop()
    return trimmed


def enrich_actions(log: list[RepairLogEntry], client: OllamaLLMClient | None) -> list[dict[str, Any]]:
    enriched = []
    for index, entry in enumerate(log):
        payload = asdict(entry)
        payload["id"] = f"{entry.row_id}:{entry.action}:{index}"
        payload["is_delete"] = entry.action in DELETE_ACTIONS and entry.after == []
        payload["llm"] = confidence_from_llm(entry, client)
        enriched.append(payload)
    return enriched


def confidence_from_llm(entry: RepairLogEntry, client: OllamaLLMClient | None) -> dict[str, Any]:
    if client is None:
        return confidence_fallback(entry, "llm_disabled")

    prompt = {
        "task": "Assess confidence for a proposed CSV table repair action.",
        "action": entry.action,
        "source": entry.source,
        "reason_code": entry.reason_code,
        "deterministic_confidence": entry.confidence,
        "before": entry.before,
        "after": entry.after,
        "rules": [
            "Return JSON only.",
            "Do not infer missing business values.",
            "Deletion should be low confidence unless the row is empty.",
        ],
        "schema": {"confidence": "0.0-1.0", "color": "green|amber|red", "human_reason": "short sentence"},
    }
    system = "You judge CSV structural repair actions. Return compact JSON only."
    try:
        raw = client.generate(json.dumps(prompt, indent=2), system=system, options={"temperature": 0})
        parsed = parse_json(raw)
        confidence = max(0.0, min(1.0, float(parsed.get("confidence", entry.confidence))))
        color = str(parsed.get("color", color_for_confidence(confidence))).lower()
        if color not in {"green", "amber", "red"}:
            color = color_for_confidence(confidence)
        judged = {
            "confidence": confidence,
            "color": color,
            "human_reason": str(parsed.get("human_reason", entry.reason_code)),
            "source": "ollama",
        }
        return apply_delete_safety_cap(entry, judged)
    except (OllamaClientError, ValueError, TypeError, json.JSONDecodeError):
        return confidence_fallback(entry, "llm_unavailable")


def confidence_fallback(entry: RepairLogEntry, source: str) -> dict[str, Any]:
    confidence = max(0.0, min(1.0, float(entry.confidence)))
    judged = {
        "confidence": confidence,
        "color": color_for_confidence(confidence),
        "human_reason": entry.reason_code.replace("_", " "),
        "source": source,
    }
    return apply_delete_safety_cap(entry, judged)


def apply_delete_safety_cap(entry: RepairLogEntry, judged: dict[str, Any]) -> dict[str, Any]:
    if entry.action not in DELETE_ACTIONS:
        return judged
    if entry.after != []:
        return judged
    if not any(cell.strip() for cell in entry.before):
        return judged

    capped = dict(judged)
    capped["confidence"] = min(float(capped["confidence"]), 0.49)
    capped["color"] = "red"
    capped["human_reason"] = (
        f"{capped['human_reason']} Non-empty row delete requires explicit typed confirmation."
    )
    return capped


def parse_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def color_for_confidence(confidence: float) -> str:
    if confidence >= 0.82:
        return "green"
    if confidence >= 0.55:
        return "amber"
    return "red"


def render_empty_state() -> None:
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.markdown(
            """
            <div class="panel">
              <h2>Flow</h2>
              <p>1. Upload a CSV.</p>
              <p>2. Run the strongest repair flow.</p>
              <p>3. Review non-delete changes as one batch.</p>
              <p>4. Confirm delete actions one by one.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="panel quiet">
              <h2>Policy</h2>
              <p>Data is preserved by default. Delete actions are isolated and require explicit confirmation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_summary() -> None:
    result = st.session_state.result
    actions = st.session_state.actions
    delete_count = sum(1 for action in actions if action["is_delete"])
    non_delete_count = len(actions) - delete_count
    unresolved_count = len(result.unresolved_row_ids)

    cols = st.columns(4)
    metric_data = [
        ("Rows", result.table.row_count),
        ("Columns", result.table.col_count),
        ("Review actions", non_delete_count),
        ("Delete confirmations", delete_count),
    ]
    for col, (label, value) in zip(cols, metric_data):
        col.markdown(f"<div class='metric'><span>{label}</span><strong>{value}</strong></div>", unsafe_allow_html=True)
    st.caption(f"{st.session_state.llm_status}. Unresolved rows: {unresolved_count}.")


def render_review_controls() -> None:
    actions = st.session_state.actions
    non_delete_actions = [action for action in actions if not action["is_delete"]]
    delete_actions = [action for action in actions if action["is_delete"]]

    left, right, undo_col, redo_col, _ = st.columns([0.2, 0.2, 0.14, 0.14, 0.32])
    with left:
        if st.button("Review changes", type="primary", use_container_width=True):
            open_change_dialog(non_delete_actions)
    with right:
        if st.button("Confirm deletes", use_container_width=True):
            open_delete_dialog(delete_actions)
    with undo_col:
        if st.button("Undo", use_container_width=True, disabled=not st.session_state.history):
            undo_last_action()
            st.rerun()
    with redo_col:
        if st.button("Redo", use_container_width=True, disabled=not st.session_state.future):
            redo_last_action()
            st.rerun()

    batch_state = st.session_state.non_delete_accepted
    if batch_state is True:
        st.success("Non-delete action batch accepted.")
    elif batch_state is False:
        st.warning("Non-delete action batch rejected. Export will preserve those rows as-is where possible.")
    else:
        st.info("Review the non-delete action batch before export.")


@st.dialog("Review proposed changes", width="large")
def open_change_dialog(actions: list[dict[str, Any]]) -> None:
    st.markdown("Review non-delete actions as one batch. These actions preserve data and mostly annotate or transform structure.")
    if not actions:
        st.info("No non-delete changes were proposed.")
    for action in actions:
        render_action_card(action)
    col1, col2 = st.columns(2)
    if col1.button("Accept batch", type="primary", use_container_width=True):
        push_history()
        st.session_state.non_delete_accepted = True
        st.rerun()
    if col2.button("Reject batch", use_container_width=True):
        push_history()
        st.session_state.non_delete_accepted = False
        st.rerun()


@st.dialog("Confirm delete actions", width="large")
def open_delete_dialog(actions: list[dict[str, Any]]) -> None:
    st.markdown("Deletion is last resort. Every delete is off by default and must be confirmed separately.")
    if not actions:
        st.info("No delete actions were proposed.")
    for action in actions:
        render_action_card(action)
        current = st.session_state.delete_decisions.get(action["id"], False)
        next_value = st.checkbox(
            "Approve this delete action",
            value=current,
            key=f"delete_{action['id']}",
        )
        if next_value != current:
            push_history()
            st.session_state.delete_decisions[action["id"]] = next_value
    if st.button("Save delete decisions", type="primary", use_container_width=True):
        st.rerun()


def render_action_card(action: dict[str, Any]) -> None:
    llm = action["llm"]
    badge = confidence_badge(llm["confidence"], llm["color"])
    unchanged = action["after"] == action["before"]
    change_label = "No cell data changed" if unchanged else "Cell data changed"
    st.markdown(
        f"""
        <div class="action-card">
          <div class="action-head">
            <div>
              <strong>{action['action']}</strong>
              <span>row {action['row_id']} · {action['reason_code']}</span>
            </div>
            {badge}
          </div>
          <p><span class="change-label">{change_label}</span> {llm['human_reason']} <span class="muted">({llm['source']})</span></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    before_after = st.columns(2)
    with before_after[0]:
        st.caption("Before")
        st.dataframe(row_as_records(action["before"]), hide_index=True, use_container_width=True)
    with before_after[1]:
        st.caption("After")
        st.dataframe(row_as_records(action["after"] if action["after"] is not None else action["before"]), hide_index=True, use_container_width=True)


def confidence_badge(confidence: float, color: str) -> str:
    return f"<span class='confidence {color}'>{confidence:.0%}</span>"


def row_as_records(row: list[str] | None) -> list[dict[str, str]]:
    if row == []:
        return [{"cell": "row removed"}]
    return [{"col": str(index + 1), "cell": value} for index, value in enumerate(row or [])]


def render_tables() -> None:
    result = st.session_state.result
    st.divider()
    st.subheader("Final preview")
    final_headers = final_headers_from_decisions()
    final_rows = final_rows_from_decisions()
    st.dataframe(rows_to_records(final_headers, final_rows), hide_index=True, use_container_width=True)

    col1, col2, col3 = st.columns([0.22, 0.22, 0.56])
    csv_bytes = table_to_csv_bytes(final_headers, final_rows)
    col1.download_button("Download repaired.csv", csv_bytes, "repaired.csv", "text/csv", use_container_width=True)
    col2.download_button(
        "Download repair_log.json",
        json.dumps(st.session_state.actions, indent=2).encode("utf-8"),
        "repair_log.json",
        "application/json",
        use_container_width=True,
    )

    with st.expander("Raw action log", expanded=False):
        st.json(st.session_state.actions)


def final_rows_from_decisions() -> list[list[str]]:
    result = st.session_state.result
    if st.session_state.non_delete_accepted is False:
        return [list(row) for row in st.session_state.original_rows]

    rows = result.table.raw_rows()

    if st.session_state.non_delete_accepted is False:
        for action in st.session_state.actions:
            if action["is_delete"] or action["after"] in (None, []):
                continue
            row_id = action["row_id"]
            if 0 <= row_id < len(rows):
                rows[row_id] = list(action["before"])

    approved_delete_rows = []
    for action in st.session_state.actions:
        if not action["is_delete"]:
            continue
        row_id = action["row_id"]
        if action.get("applied"):
            if not delete_is_approved(action) and 0 <= row_id <= len(rows):
                rows.insert(row_id, list(action["before"]))
        elif delete_is_approved(action):
            approved_delete_rows.append(row_id)

    for row_id in sorted(set(approved_delete_rows), reverse=True):
        if 0 <= row_id < len(rows):
            rows.pop(row_id)
    return rows


def final_headers_from_decisions() -> list[str]:
    result = st.session_state.result
    if st.session_state.non_delete_accepted is False and st.session_state.original_headers:
        return list(st.session_state.original_headers)
    return list(result.table.headers)


def delete_is_approved(action: dict[str, Any]) -> bool:
    return bool(st.session_state.delete_decisions.get(action["id"], False))


def current_review_state() -> dict[str, Any]:
    return {
        "non_delete_accepted": st.session_state.non_delete_accepted,
        "delete_decisions": dict(st.session_state.delete_decisions),
    }


def restore_review_state(state: dict[str, Any]) -> None:
    st.session_state.non_delete_accepted = state["non_delete_accepted"]
    st.session_state.delete_decisions = dict(state["delete_decisions"])


def push_history() -> None:
    st.session_state.history.append(current_review_state())
    st.session_state.future = []


def undo_last_action() -> None:
    if not st.session_state.history:
        return
    st.session_state.future.append(current_review_state())
    restore_review_state(st.session_state.history.pop())


def redo_last_action() -> None:
    if not st.session_state.future:
        return
    st.session_state.history.append(current_review_state())
    restore_review_state(st.session_state.future.pop())


def rows_to_records(headers: list[str], rows: list[list[str]]) -> list[dict[str, str]]:
    records = []
    for row in rows:
        records.append({header: row[index] if index < len(row) else "" for index, header in enumerate(headers)})
    return records


def table_to_csv_bytes(headers: list[str], rows: list[list[str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
          --ink: #202124;
          --muted: #697177;
          --line: #d8dee2;
          --paper: #fbfcfb;
          --green: #147a4d;
          --amber: #a06000;
          --red: #b3261e;
        }
        .stApp {
          background:
            linear-gradient(135deg, rgba(22, 120, 86, 0.08), rgba(35, 94, 129, 0.08)),
            repeating-linear-gradient(90deg, rgba(32,33,36,0.03) 0, rgba(32,33,36,0.03) 1px, transparent 1px, transparent 36px),
            var(--paper);
          color: var(--ink);
        }
        .hero {
          border: 1px solid var(--line);
          background: rgba(255,255,255,0.78);
          padding: 26px 30px;
          border-radius: 8px;
          margin-bottom: 18px;
          box-shadow: 0 12px 40px rgba(31, 41, 55, 0.08);
        }
        .eyebrow {
          color: var(--green);
          font-size: 12px;
          letter-spacing: 0;
          text-transform: uppercase;
          margin: 0 0 6px 0;
          font-weight: 700;
        }
        .hero h1 {
          font-family: Georgia, 'Times New Roman', serif;
          font-size: 44px;
          line-height: 1;
          margin: 0 0 8px 0;
          color: var(--ink);
        }
        .subcopy {
          max-width: 760px;
          color: var(--muted);
          font-size: 16px;
          margin: 0;
        }
        .panel, .metric, .action-card {
          border: 1px solid var(--line);
          background: rgba(255,255,255,0.86);
          border-radius: 8px;
          box-shadow: 0 10px 28px rgba(31, 41, 55, 0.07);
        }
        .panel {
          padding: 22px;
          min-height: 190px;
        }
        .panel h2 {
          font-size: 20px;
          margin: 0 0 12px;
        }
        .panel p {
          margin: 8px 0;
          color: var(--muted);
        }
        .quiet {
          background: rgba(245, 248, 247, 0.9);
        }
        .metric {
          padding: 15px 17px;
        }
        .metric span {
          display: block;
          color: var(--muted);
          font-size: 12px;
          margin-bottom: 4px;
        }
        .metric strong {
          font-size: 28px;
          color: var(--ink);
        }
        .action-card {
          padding: 14px 16px;
          margin: 16px 0 8px;
        }
        .action-head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 16px;
        }
        .action-head strong {
          display: block;
          font-size: 15px;
        }
        .action-head span, .muted {
          color: var(--muted);
          font-size: 12px;
        }
        .confidence {
          border-radius: 999px;
          padding: 5px 10px;
          color: white;
          font-weight: 700;
          font-size: 12px;
          white-space: nowrap;
        }
        .confidence.green { background: var(--green); }
        .confidence.amber { background: var(--amber); }
        .confidence.red { background: var(--red); }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
