from __future__ import annotations

from statistics import mean

from .models import Anomaly, AnomalyType, RepairAction, RepairCandidate, RowClassification, RowRole, Table
from .type_inference import CellType, infer_cell_type


class CandidateRepairAgent:
    def generate(
        self,
        table: Table,
        anomalies: list[Anomaly],
        grammars: list,
        roles: list[RowClassification],
    ) -> dict[int, list[RepairCandidate]]:
        grammar_by_col = {grammar.col_id: grammar for grammar in grammars}
        role_by_row = {role.row_id: role for role in roles}
        raw_rows = table.raw_rows()
        by_row: dict[int, list[Anomaly]] = {}
        for anomaly in anomalies:
            by_row.setdefault(anomaly.row_id, []).append(anomaly)

        candidates: dict[int, list[RepairCandidate]] = {}
        for row_id, row_anomalies in by_row.items():
            row = raw_rows[row_id]
            role = role_by_row[row_id].role
            options = [
                RepairCandidate(RepairAction.KEEP, row_id, 0.5, 0.5, "preserve_original", tuple(row)),
                RepairCandidate(RepairAction.NEEDS_REVIEW, row_id, 0.45, 0.45, "risky_or_ambiguous", tuple(row)),
            ]
            if any(item.anomaly_type == AnomalyType.REPEATED_HEADER for item in row_anomalies):
                options.append(RepairCandidate(RepairAction.MARK_AS_REPEATED_HEADER, row_id, 0.96, 0.96, "repeated_header", tuple(row)))
            if role == RowRole.SECTION_HEADER:
                options.append(RepairCandidate(RepairAction.MARK_AS_SECTION, row_id, 0.9, 0.9, "section_header", tuple(row)))
            if role in {RowRole.SUBTOTAL_ROW, RowRole.GRAND_TOTAL_ROW}:
                options.append(RepairCandidate(RepairAction.MARK_AS_SUBTOTAL, row_id, 0.9, 0.9, "total_role", tuple(row)))
            if role == RowRole.FOOTNOTE:
                options.append(RepairCandidate(RepairAction.MARK_AS_FOOTNOTE, row_id, 0.9, 0.9, "footnote_role", tuple(row)))
            if any(item.anomaly_type == AnomalyType.ROW_SPLIT_MERGE_CANDIDATE for item in row_anomalies):
                options.append(self._merge_candidate(raw_rows, row_id, -1))
                options.append(self._merge_candidate(raw_rows, row_id, 1))
            if any(item.anomaly_type in {AnomalyType.SHIFTED_ROW_PATTERN, AnomalyType.WRONG_COLUMN_VALUE, AnomalyType.TYPE_MISMATCH} for item in row_anomalies):
                options.append(self._shift_candidate(row, row_id, -1, grammar_by_col))
                options.append(self._shift_candidate(row, row_id, 1, grammar_by_col))
            if any(item.anomaly_type == AnomalyType.MULTIPLE_LOGICAL_VALUES for item in row_anomalies):
                options.append(self._split_candidate(row, row_id, grammar_by_col))

            candidates[row_id] = sorted(options, key=lambda item: item.score, reverse=True)
        return candidates

    def _fit_score(self, row: list[str], grammar_by_col: dict[int, object]) -> float:
        scores: list[float] = []
        for col_id, value in enumerate(row):
            if not value.strip():
                continue
            expected = grammar_by_col[col_id].dominant_type
            actual = infer_cell_type(value).value
            if expected in {CellType.MIXED.value, CellType.TEXT.value}:
                scores.append(0.7)
            elif actual == expected:
                scores.append(1.0)
            else:
                scores.append(0.2)
        return mean(scores) if scores else 0.5

    def _shift_candidate(
        self,
        row: list[str],
        row_id: int,
        direction: int,
        grammar_by_col: dict[int, object],
    ) -> RepairCandidate:
        if direction < 0:
            shifted = [*row[1:], ""]
            action = RepairAction.SHIFT_LEFT
        else:
            shifted = ["", *row[:-1]]
            action = RepairAction.SHIFT_RIGHT
        fit = self._fit_score(shifted, grammar_by_col)
        score = 0.72 * fit + 0.18
        return RepairCandidate(action, row_id, round(score, 3), round(score, 3), "column_type_fit_after_shift", tuple(shifted))

    def _merge_candidate(self, raw_rows: list[list[str]], row_id: int, direction: int) -> RepairCandidate:
        if direction < 0 and row_id == 0:
            return RepairCandidate(RepairAction.NEEDS_REVIEW, row_id, 0.2, 0.2, "no_previous_row", tuple(raw_rows[row_id]))
        if direction > 0 and row_id >= len(raw_rows) - 1:
            return RepairCandidate(RepairAction.NEEDS_REVIEW, row_id, 0.2, 0.2, "no_next_row", tuple(raw_rows[row_id]))
        neighbor = raw_rows[row_id + direction]
        row = raw_rows[row_id]
        merged = [self._join_cells(a, b) for a, b in zip(neighbor, row)] if direction < 0 else [self._join_cells(a, b) for a, b in zip(row, neighbor)]
        action = RepairAction.MERGE_WITH_PREVIOUS if direction < 0 else RepairAction.MERGE_WITH_NEXT
        return RepairCandidate(action, row_id, 0.68, 0.62, "continuation_merge_candidate", tuple(merged))

    def _split_candidate(self, row: list[str], row_id: int, grammar_by_col: dict[int, object]) -> RepairCandidate:
        split_row = list(row)
        for index, value in enumerate(row):
            parts = [part.strip() for part in value.replace(";", " | ").replace("/", " / ").split("|") if part.strip()]
            if len(parts) >= 2 and index + 1 < len(row) and not row[index + 1].strip():
                split_row[index] = parts[0]
                split_row[index + 1] = " ".join(parts[1:])
                break
        fit = self._fit_score(split_row, grammar_by_col)
        score = 0.65 * fit + 0.15
        return RepairCandidate(RepairAction.SPLIT_CELL, row_id, round(score, 3), round(score, 3), "multiple_values_split", tuple(split_row))

    def _join_cells(self, left: str, right: str) -> str:
        if left.strip() and right.strip():
            return f"{left.strip()} {right.strip()}"
        return left if left.strip() else right
