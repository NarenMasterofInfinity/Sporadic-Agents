from __future__ import annotations

import re

from .models import Cell, Table
from .type_inference import infer_cell_type, normalize_text


NUMERIC_TAIL_RE = re.compile(r"^(?P<text>.*?)[\s]+(?P<number>[-+]?\$?\d[\d,]*(?:\.\d+)?%?)$")


class StructureReconstructionAgent:
    """Coordinates table-wide structural repair agents before row-level decisions."""

    def __init__(self) -> None:
        self.header_fusion_agent = HeaderFusionAgent()
        self.synthetic_column_agent = SyntheticColumnAgent()

    def reconstruct(self, table: Table) -> Table:
        reconstructed = self.header_fusion_agent.reconstruct(table)
        reconstructed = self.synthetic_column_agent.reconstruct(reconstructed)
        return reconstructed


class HeaderFusionAgent:
    """Splits columns that extraction fused into one CSV field."""

    def reconstruct(self, table: Table) -> Table:
        return self._split_fused_header_columns(table)

    def _split_fused_header_columns(self, table: Table) -> Table:
        raw_rows = table.raw_rows()
        headers: list[str] = []
        split_columns: set[int] = set()
        for col_id, header in enumerate(table.headers):
            normalized = normalize_text(header).lower()
            if "description amount" in normalized or "desc amount" in normalized:
                headers.extend(["Description", "Amount"])
                split_columns.add(col_id)
            else:
                headers.append(header)

        if not split_columns:
            return table

        new_rows: list[list[str]] = []
        for row in raw_rows:
            new_row: list[str] = []
            for col_id, value in enumerate(row):
                if col_id not in split_columns:
                    new_row.append(value)
                    continue
                text, amount = self._split_text_amount(value)
                new_row.extend([text, amount])
            new_rows.append(new_row)
        return make_table(headers, new_rows, table)

    def _split_text_amount(self, value: str) -> tuple[str, str]:
        text = normalize_text(value)
        match = NUMERIC_TAIL_RE.match(text)
        if not match:
            return value, ""
        return match.group("text").strip(), match.group("number").strip()


class SyntheticColumnAgent:
    """Collapses parser-created overflow columns back to the expected table width."""

    def reconstruct(self, table: Table) -> Table:
        return self._collapse_synthetic_extra_columns(table)

    def _collapse_synthetic_extra_columns(self, table: Table) -> Table:
        synthetic_start = self._first_synthetic_header(table.headers)
        if synthetic_start is None:
            return table

        target_width = synthetic_start
        if target_width < 2:
            return table

        raw_rows = table.raw_rows()
        collapsed_rows = [self._collapse_row(row, target_width) for row in raw_rows]
        new_table = make_table(table.headers[:target_width], collapsed_rows, table)
        original_widths = table.metadata.get("row_original_widths", [])
        overflow_rows = {
            row_id
            for row_id, width in enumerate(original_widths)
            if isinstance(width, int) and width > target_width
        }
        if overflow_rows:
            new_table.metadata["source_overflow_row_ids"] = sorted(overflow_rows)
        return new_table

    def _collapse_row(self, row: list[str], target_width: int) -> list[str]:
        if len(row) <= target_width:
            return [*row, *([""] * (target_width - len(row)))]

        overflow = row[target_width:]
        if not any(value.strip() for value in overflow):
            return row[:target_width]

        tail = [value for value in row if value.strip()]
        if len(tail) >= target_width and self._looks_like_transaction_tail(tail[-2:]):
            middle = " ".join(normalize_text(value) for value in tail[1:-2] if normalize_text(value))
            return [tail[0], middle, tail[-2], tail[-1]]

        collapsed = row[: target_width - 1]
        collapsed.append(" ".join(normalize_text(value) for value in row[target_width - 1 :] if normalize_text(value)))
        return collapsed

    def _looks_like_transaction_tail(self, values: list[str]) -> bool:
        return len(values) == 2 and all(infer_cell_type(value).value in {"number", "money", "percent"} for value in values)

    def _first_synthetic_header(self, headers: list[str]) -> int | None:
        for index, header in enumerate(headers):
            if re.match(r"^column_\d+$", normalize_text(header).lower()):
                return index
        return None


class ContaminationPruningAgent:
    """Finds structural artifacts that are safe to remove without domain assumptions."""

    def decisions(self, table: Table, roles, repair_decision_cls, repair_action_cls) -> list:
        decisions: list = []
        for role in roles:
            if role.role.value == "noise" and not any(value.strip() for value in table.raw_rows()[role.row_id]):
                decisions.append(
                    repair_decision_cls(
                        repair_action_cls.REMOVE_CONTAMINATION,
                        role.row_id,
                        0.95,
                        "empty_spacer_row",
                        source="contamination_pruning",
                    )
                )
        return decisions


def make_table(headers: list[str], raw_rows: list[list[str]], source: Table) -> Table:
    width = len(headers)
    rows: list[list[Cell]] = []
    for row_id, raw in enumerate(raw_rows):
        padded = [*raw[:width], *([""] * max(0, width - len(raw)))]
        rows.append([Cell(row_id=row_id, col_id=col_id, text=padded[col_id]) for col_id in range(width)])
    return Table(headers=headers, rows=rows, header_row_id=source.header_row_id, metadata=dict(source.metadata))
