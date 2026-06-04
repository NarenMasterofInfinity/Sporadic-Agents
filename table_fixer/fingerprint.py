from __future__ import annotations

from collections import Counter

from .models import CellType, ColumnProfile, RowSignature, Table, TableFingerprint
from .type_inference import dominant_type, infer_cell_type, is_numeric_type, normalize_text

KEYWORDS = ("total", "subtotal", "continued", "page", "note")


class TableFingerprintAgent:
    def create(self, table: Table) -> TableFingerprint:
        raw_rows = table.raw_rows()
        column_profiles: list[ColumnProfile] = []
        for col_id, header in enumerate(table.headers):
            values = [row[col_id] for row in raw_rows if col_id < len(row)]
            type_counts = Counter(infer_cell_type(value).value for value in values)
            examples: list[str] = []
            for value in values:
                text = normalize_text(value)
                if text and text not in examples:
                    examples.append(text)
                if len(examples) == 2:
                    break
            column_profiles.append(
                ColumnProfile(
                    col_id=col_id,
                    header=header,
                    dominant_type=dominant_type(values).value,
                    examples=tuple(examples),
                    type_counts=dict(type_counts),
                )
            )

        signatures: list[RowSignature] = []
        for row_id, row in enumerate(raw_rows):
            cell_types = tuple(infer_cell_type(value).value for value in row)
            filled_columns = tuple(index for index, value in enumerate(row) if normalize_text(value))
            joined = " ".join(row).lower()
            flags = tuple(keyword for keyword in KEYWORDS if keyword in joined)
            signatures.append(
                RowSignature(
                    row_id=row_id,
                    filled_columns=filled_columns,
                    cell_types=cell_types,
                    numeric_count=sum(1 for cell_type in cell_types if is_numeric_type(cell_type)),
                    text_count=sum(1 for cell_type in cell_types if cell_type == CellType.TEXT.value),
                    date_count=sum(1 for cell_type in cell_types if cell_type == CellType.DATE.value),
                    keyword_flags=flags,
                )
            )

        return TableFingerprint(
            row_count=table.row_count,
            column_count=table.col_count,
            column_profiles=column_profiles,
            row_signatures=signatures,
        )
