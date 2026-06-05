from __future__ import annotations

import json

from .models import ColumnProfile, ColumnSplitPlan, RowFailure


def _sample_lines(profiles: list[ColumnProfile]) -> str:
    return "\n".join(
        f"{profile.header}: {json.dumps(list(profile.non_empty_samples), ensure_ascii=True)}"
        for profile in profiles
    )


def build_detection_prompt(headers: list[str], profiles: list[ColumnProfile]) -> str:
    return (
        "Decide which CSV columns need a regex-based split.\n"
        "You are given only the headers and a few sample non-empty values per header.\n"
        "A split may do one of two things:\n"
        "1. Fill adjacent existing columns.\n"
        "2. Replace the source column with new output columns at the same position.\n"
        "Do not assume any specific dataset or business domain.\n"
        "Prefer split=false unless the samples support one general regex.\n"
        "Strong split signals include:\n"
        "- a header that itself contains multiple field names separated by spaces,\n"
        "- values that consistently start with a date and continue with text,\n"
        "- values that consistently end with an amount-like token,\n"
        "- a text column whose adjacent amount-like column is often blank.\n"
        "Return JSON only. Do not repeat the input.\n\n"
        "Headers:\n"
        f"{json.dumps(headers, ensure_ascii=True)}\n\n"
        "Header samples:\n"
        f"{_sample_lines(profiles)}\n\n"
        "Return schema:\n"
        "{\n"
        '  "column_decisions": [\n'
        '    {"column_name": "exact header", "split": false},\n'
        '    {"column_name": "exact header", "split": true, "output_columns": ["col_a", "col_b"], "regex": "full-match regex", "sample_before": "sample value from that header", "sample_after": {"col_a": "value", "col_b": "value"}, "rationale": "short reason"}\n'
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "1. Return one decision per input header, in the same order.\n"
        "2. For split=true, output_columns must contain 2 or more final columns produced from that one source column.\n"
        "3. output_columns must use either existing header names or exact whitespace-separated parts of the source header.\n"
        "4. If an adjacent existing column already represents part of the split, reuse that exact existing header name.\n"
        "5. Do not invent abstract names like type, value, part_1, or field_a unless they already exist as headers.\n"
        "6. sample_before must be one of the given sample values for that header.\n"
        "7. sample_after must be exactly what the regex extracts from sample_before.\n"
        "8. Use named groups matching output_columns exactly when possible.\n"
        "9. Do not invent values not present in the source cell.\n"
    )


def build_retry_prompt(
    headers: list[str],
    profiles: list[ColumnProfile],
    previous_plan: ColumnSplitPlan,
    failures: list[RowFailure],
    attempt: int,
) -> str:
    return (
        "Repair one failed column-split decision.\n"
        "Return JSON only. Do not repeat the input.\n\n"
        f"Attempt: {attempt}\n"
        f"Headers: {json.dumps(headers, ensure_ascii=True)}\n\n"
        "Header samples:\n"
        f"{_sample_lines(profiles)}\n\n"
        "Previous decision:\n"
        f"{json.dumps({'column_name': previous_plan.column_name, 'split': True, 'output_columns': list(previous_plan.output_columns), 'regex': previous_plan.regex, 'sample_before': previous_plan.sample_before, 'sample_after': previous_plan.sample_after, 'rationale': previous_plan.rationale}, indent=2, ensure_ascii=True)}\n\n"
        "Failures:\n"
        f"{json.dumps([{'row_id': failure.row_id, 'raw_value': failure.raw_value, 'reason': failure.reason} for failure in failures[:12]], indent=2, ensure_ascii=True)}\n\n"
        "Return schema:\n"
        '{ "column_decisions": [ { "column_name": "exact header", "split": false } ] }\n'
        "or\n"
        '{ "column_decisions": [ { "column_name": "exact header", "split": true, "output_columns": ["col_a", "col_b"], "regex": "full-match regex", "sample_before": "sample", "sample_after": {"col_a": "value", "col_b": "value"}, "rationale": "short reason" } ] }\n\n'
        "Rules:\n"
        "1. Prefer a corrected split=true decision if the source header or source values clearly indicate multiple logical parts.\n"
        "2. output_columns must use either existing header names or exact whitespace-separated parts of the source header.\n"
        "3. Do not invent abstract names.\n"
    )


def build_row_repair_prompt(
    headers: list[str],
    plan: ColumnSplitPlan,
    failures: list[RowFailure],
    attempt: int,
) -> str:
    payload = {
        "attempt": attempt,
        "headers": headers,
        "source_column": {"name": plan.column_name, "index": plan.column_index},
        "output_columns": list(plan.output_columns),
        "rows_to_repair": [
            {"row_id": failure.row_id, "raw_value": failure.raw_value, "reason": failure.reason}
            for failure in failures[:20]
        ],
        "schema": {
            "repairs": [
                {
                    "row_id": 0,
                    "values": {"col_a": "split value", "col_b": "split value"},
                }
            ]
        },
        "rules": [
            "Repair only the listed rows.",
            "Use only the listed output columns.",
            "Do not alter rows that are not listed.",
            "Return JSON only.",
        ],
    }
    return (
        "Some rows did not fit the split regex but still appear repairable.\n"
        "Split each listed raw_value into the requested output columns.\n\n"
        f"{json.dumps(payload, indent=2)}"
    )


def build_strong_cell_repair_prompt(
    headers: list[str],
    profiles: list[ColumnProfile],
    candidate_rows: list[dict],
    round_number: int,
) -> str:
    payload = {
        "round": round_number,
        "headers": headers,
        "column_samples": {
            profile.header: list(profile.non_empty_samples)
            for profile in profiles
        },
        "candidate_rows": candidate_rows,
    }
    return (
        "Inspect these suspicious CSV rows for cell-level structural mistakes.\n"
        "The table already went through column splitting. Now repair misplaced cells, shifted rows, or spillover cells only.\n\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "Return exactly this JSON shape, with no extra keys:\n"
        "{\n"
        '  "repairs": [\n'
        '    {"row_id": 0, "action": "keep|shift_left|shift_right|move_cell|split_cell|needs_review", "confidence": 0.0, "reason": "short reason", "after_row": ["same number of cells as headers"]}\n'
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "1. Repair only cell-level structural issues after column splitting.\n"
        "2. Do not delete, summarize, normalize, or invent business values.\n"
        "3. after_row must have exactly the same number of cells as headers.\n"
        "4. Preserve all source text from the before row; only move or split it across cells.\n"
        "5. Return keep when the row is plausible.\n"
        "6. Return needs_review when repair is uncertain.\n"
        "7. Return JSON only.\n"
    )
