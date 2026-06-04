from __future__ import annotations

import csv
from pathlib import Path

from .models import Cell, Table
from .type_inference import infer_cell_type


class CSVLoader:
    def load(self, csv_path: str | Path, headers: list[str] | None = None) -> Table:
        path = Path(csv_path)
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            raw_rows = [list(row) for row in csv.reader(handle)]

        width = max((len(row) for row in raw_rows), default=0)
        normalized_rows = [[*row, *([""] * (width - len(row)))] for row in raw_rows]
        row_widths = [len(row) for row in raw_rows]

        header_row_id: int | None = None
        if headers is None:
            headers, data_rows, header_row_id = self._detect_headers(normalized_rows, width)
            data_row_widths = row_widths[1:] if header_row_id == 0 else row_widths
        else:
            headers = self._normalize_headers(headers, width)
            data_rows = normalized_rows
            data_row_widths = row_widths

        rows: list[list[Cell]] = []
        for row_id, raw in enumerate(data_rows):
            rows.append([Cell(row_id=row_id, col_id=col_id, text=raw[col_id]) for col_id in range(width)])

        return Table(
            headers=headers,
            rows=rows,
            header_row_id=header_row_id,
            metadata={"source_path": str(path), "row_original_widths": data_row_widths},
        )

    def _detect_headers(self, rows: list[list[str]], width: int) -> tuple[list[str], list[list[str]], int | None]:
        if not rows:
            return [], [], None
        first = rows[0]
        first_types = [infer_cell_type(cell).value for cell in first]
        later = rows[1: min(len(rows), 6)]
        textish = sum(1 for cell_type in first_types if cell_type in {"text", "blank"})
        later_numeric = sum(
            1
            for row in later
            for cell in row
            if infer_cell_type(cell).value in {"number", "money", "percent", "date"}
        )
        first_has_unique_text = len({cell.strip().lower() for cell in first if cell.strip()}) >= max(1, width // 2)
        if textish >= max(1, int(width * 0.6)) and later_numeric > 0 and first_has_unique_text:
            return self._normalize_headers(first, width), rows[1:], 0
        return [f"column_{index + 1}" for index in range(width)], rows, None

    def _normalize_headers(self, headers: list[str], width: int) -> list[str]:
        values = [header.strip() or f"column_{index + 1}" for index, header in enumerate(headers[:width])]
        values.extend(f"column_{index + 1}" for index in range(len(values), width))
        seen: dict[str, int] = {}
        normalized: list[str] = []
        for index, header in enumerate(values):
            key = header.lower()
            seen[key] = seen.get(key, 0) + 1
            normalized.append(header if seen[key] == 1 else f"{header}_{seen[key]}")
        return normalized
