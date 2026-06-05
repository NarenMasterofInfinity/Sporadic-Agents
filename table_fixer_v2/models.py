from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ColumnProfile:
    header: str
    index: int
    non_empty_samples: tuple[str, ...]


@dataclass(frozen=True)
class ColumnSplitPlan:
    column_name: str
    column_index: int
    output_columns: tuple[str, ...]
    regex: str
    sample_before: str
    sample_after: dict[str, str]
    rationale: str = ""


@dataclass(frozen=True)
class RowFailure:
    row_id: int
    raw_value: str
    reason: str


@dataclass
class ColumnRepairResult:
    headers: list[str]
    rows: list[list[str]]
    repair_log: list
    unresolved_row_ids: list[int]
    attempts: int = 0
    applied_rows: int = 0
    failed_rows: list[RowFailure] = field(default_factory=list)
