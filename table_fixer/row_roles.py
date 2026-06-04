from __future__ import annotations

from .models import RowClassification, RowRole, Table, TableFingerprint
from .type_inference import normalize_text


class RowRoleAgent:
    def classify(self, table: Table, fingerprint: TableFingerprint) -> list[RowClassification]:
        classifications: list[RowClassification] = []
        headers_norm = [normalize_text(header).lower() for header in table.headers]
        typical_fill = self._typical_fill_count(fingerprint)
        for signature, raw_row in zip(fingerprint.row_signatures, table.raw_rows()):
            text_values = [normalize_text(value) for value in raw_row]
            joined = " ".join(text_values).lower()
            filled = len(signature.filled_columns)
            row_norm = [value.lower() for value in text_values]

            if filled == 0:
                classifications.append(RowClassification(signature.row_id, RowRole.NOISE, 0.95, "empty_row"))
            elif row_norm == headers_norm or self._looks_like_repeated_header(row_norm, headers_norm):
                classifications.append(RowClassification(signature.row_id, RowRole.REPEATED_HEADER, 0.95, "matches_headers"))
            elif "grand total" in joined or (joined.strip() == "total" and signature.numeric_count > 0):
                classifications.append(RowClassification(signature.row_id, RowRole.GRAND_TOTAL_ROW, 0.9, "grand_total_keyword"))
            elif "subtotal" in joined:
                classifications.append(RowClassification(signature.row_id, RowRole.SUBTOTAL_ROW, 0.9, "subtotal_keyword"))
            elif "total" in joined and signature.numeric_count > 0:
                classifications.append(RowClassification(signature.row_id, RowRole.SUBTOTAL_ROW, 0.8, "total_keyword"))
            elif joined.startswith(("note", "footnote", "*")) or "continued" in joined or "page " in joined:
                classifications.append(RowClassification(signature.row_id, RowRole.FOOTNOTE, 0.85, "note_page_or_continued"))
            elif filled == 1 and signature.text_count == 1 and signature.numeric_count == 0:
                classifications.append(RowClassification(signature.row_id, RowRole.SECTION_HEADER, 0.8, "single_text_cell"))
            elif filled < max(2, typical_fill // 2) and signature.text_count > 0 and signature.numeric_count == 0:
                classifications.append(RowClassification(signature.row_id, RowRole.CONTINUATION_ROW, 0.72, "text_sparse_no_numbers"))
            elif filled < typical_fill:
                classifications.append(RowClassification(signature.row_id, RowRole.SPARSE_DATA_ROW, 0.7, "sparse_but_structured"))
            elif filled >= max(1, typical_fill - 1):
                classifications.append(RowClassification(signature.row_id, RowRole.DATA_ROW, 0.82, "matches_typical_fill"))
            else:
                classifications.append(RowClassification(signature.row_id, RowRole.UNKNOWN, 0.4, "no_rule_match"))
        return classifications

    def _typical_fill_count(self, fingerprint: TableFingerprint) -> int:
        counts = [len(signature.filled_columns) for signature in fingerprint.row_signatures if signature.filled_columns]
        if not counts:
            return 0
        return sorted(counts)[len(counts) // 2]

    def _looks_like_repeated_header(self, row: list[str], headers: list[str]) -> bool:
        if not row or not headers:
            return False
        matches = sum(1 for cell, header in zip(row, headers) if cell and cell == header)
        return matches >= max(2, int(len(headers) * 0.6))
