from __future__ import annotations

from collections import Counter

from .models import Anomaly, AnomalyType, RowClassification, RowRole, Table, TableFingerprint
from .type_inference import CellType, contains_multiple_values, infer_cell_type


class SignatureAnomalyAgent:
    def detect(
        self,
        table: Table,
        fingerprint: TableFingerprint,
        grammars: list,
        roles: list[RowClassification],
    ) -> list[Anomaly]:
        raw_rows = table.raw_rows()
        role_by_row = {role.row_id: role for role in roles}
        grammar_by_col = {grammar.col_id: grammar for grammar in grammars}
        common_patterns = self._common_filled_patterns(fingerprint, role_by_row)
        anomalies: list[Anomaly] = []

        for signature, row in zip(fingerprint.row_signatures, raw_rows):
            role = role_by_row[signature.row_id].role
            if role == RowRole.REPEATED_HEADER:
                anomalies.append(Anomaly(signature.row_id, AnomalyType.REPEATED_HEADER, 0.9, "row_matches_header"))
                continue
            if role in {RowRole.SECTION_HEADER, RowRole.FOOTNOTE, RowRole.NOISE, RowRole.SUBTOTAL_ROW, RowRole.GRAND_TOTAL_ROW}:
                anomalies.append(Anomaly(signature.row_id, AnomalyType.UNEXPECTED_FILLED_PATTERN, 0.86, f"{role.value}_non_data_row"))
                continue

            mismatch_cols: list[int] = []
            wrong_cols: list[int] = []
            for col_id, value in enumerate(row):
                cell_type = infer_cell_type(value)
                if cell_type == CellType.BLANK:
                    continue
                expected = grammar_by_col[col_id].dominant_type
                if expected not in {CellType.BLANK.value, CellType.MIXED.value, CellType.TEXT.value}:
                    if cell_type.value != expected:
                        mismatch_cols.append(col_id)
                if cell_type in {CellType.DATE, CellType.MONEY, CellType.PERCENT} and expected == CellType.TEXT.value:
                    wrong_cols.append(col_id)
                if contains_multiple_values(value):
                    anomalies.append(
                        Anomaly(signature.row_id, AnomalyType.MULTIPLE_LOGICAL_VALUES, 0.78, "cell_has_multiple_values", (col_id,))
                    )
            if mismatch_cols:
                anomalies.append(
                    Anomaly(signature.row_id, AnomalyType.TYPE_MISMATCH, min(0.95, 0.55 + 0.1 * len(mismatch_cols)), "dominant_type_violation", tuple(mismatch_cols))
                )
            if wrong_cols:
                anomalies.append(
                    Anomaly(signature.row_id, AnomalyType.WRONG_COLUMN_VALUE, 0.72, "typed_value_in_text_column", tuple(wrong_cols))
                )
            if common_patterns and tuple(signature.filled_columns) not in common_patterns:
                if self._looks_shifted(signature.filled_columns, common_patterns):
                    anomalies.append(Anomaly(signature.row_id, AnomalyType.SHIFTED_ROW_PATTERN, 0.75, "filled_pattern_shifted"))
                elif role in {RowRole.DATA_ROW, RowRole.UNKNOWN}:
                    anomalies.append(Anomaly(signature.row_id, AnomalyType.UNEXPECTED_FILLED_PATTERN, 0.55, "rare_filled_pattern"))
            if role == RowRole.CONTINUATION_ROW and signature.row_id > 0:
                anomalies.append(Anomaly(signature.row_id, AnomalyType.ROW_SPLIT_MERGE_CANDIDATE, 0.62, "continuation_candidate"))

        return anomalies

    def _common_filled_patterns(self, fingerprint: TableFingerprint, role_by_row: dict[int, RowClassification]) -> set[tuple[int, ...]]:
        counter = Counter(
            signature.filled_columns
            for signature in fingerprint.row_signatures
            if role_by_row.get(signature.row_id)
            and role_by_row[signature.row_id].role in {RowRole.DATA_ROW, RowRole.SPARSE_DATA_ROW}
            and signature.filled_columns
        )
        return {pattern for pattern, count in counter.items() if count >= 2}

    def _looks_shifted(self, filled: tuple[int, ...], common_patterns: set[tuple[int, ...]]) -> bool:
        shifted_left = tuple(index - 1 for index in filled if index > 0)
        shifted_right = tuple(index + 1 for index in filled)
        return shifted_left in common_patterns or shifted_right in common_patterns
