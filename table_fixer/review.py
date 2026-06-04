from __future__ import annotations

from .models import RepairAction, RepairDecision, RowRole, Table


class MissingCellReviewAgent:
    """Routes structurally suspicious missing cells to review without filling values."""

    def decisions(self, table: Table, grammars: list, roles: list) -> list[RepairDecision]:
        role_by_row = {role.row_id: role for role in roles}
        mandatory_cols = {
            grammar.col_id
            for grammar in grammars
            if grammar.optional_likelihood <= 0.2
        }
        if not mandatory_cols:
            return []

        decisions: list[RepairDecision] = []
        for row_id, row in enumerate(table.raw_rows()):
            role = role_by_row[row_id].role
            if role not in {RowRole.DATA_ROW, RowRole.SPARSE_DATA_ROW}:
                continue
            missing_cols = [col_id for col_id in mandatory_cols if col_id < len(row) and not row[col_id].strip()]
            if not missing_cols:
                continue
            filled = sum(1 for value in row if value.strip())
            if filled < max(2, table.col_count - 1):
                continue
            decisions.append(
                RepairDecision(
                    RepairAction.NEEDS_REVIEW,
                    row_id,
                    0.95,
                    f"mandatory_columns_blank:{','.join(str(col_id) for col_id in missing_cols)}",
                    source="missing_cell_review",
                )
            )
        return decisions
