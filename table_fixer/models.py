from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CellType(str, Enum):
    BLANK = "blank"
    DATE = "date"
    MONEY = "money"
    NUMBER = "number"
    PERCENT = "percent"
    TEXT = "text"
    MIXED = "mixed"


class RowRole(str, Enum):
    DATA_ROW = "data_row"
    SPARSE_DATA_ROW = "sparse_data_row"
    CONTINUATION_ROW = "continuation_row"
    SECTION_HEADER = "section_header"
    SUBTOTAL_ROW = "subtotal_row"
    GRAND_TOTAL_ROW = "grand_total_row"
    REPEATED_HEADER = "repeated_header"
    FOOTNOTE = "footnote"
    NOISE = "noise"
    UNKNOWN = "unknown"


class AnomalyType(str, Enum):
    TYPE_MISMATCH = "type_mismatch"
    SHIFTED_ROW_PATTERN = "shifted_row_pattern"
    REPEATED_HEADER = "repeated_header"
    ROW_SPLIT_MERGE_CANDIDATE = "row_split_merge_candidate"
    MULTIPLE_LOGICAL_VALUES = "cell_contains_multiple_logical_values"
    WRONG_COLUMN_VALUE = "amount_date_appears_in_wrong_column"
    UNEXPECTED_FILLED_PATTERN = "unexpected_filled_column_pattern"


class RepairAction(str, Enum):
    KEEP = "keep"
    MERGE_WITH_PREVIOUS = "merge_with_previous"
    MERGE_WITH_NEXT = "merge_with_next"
    SHIFT_LEFT = "shift_left"
    SHIFT_RIGHT = "shift_right"
    SPLIT_CELL = "split_cell"
    MERGE_COLUMNS = "merge_columns"
    MARK_AS_REPEATED_HEADER = "mark_as_repeated_header"
    MARK_AS_SECTION = "mark_as_section"
    MARK_AS_SUBTOTAL = "mark_as_subtotal"
    MARK_AS_FOOTNOTE = "mark_as_footnote"
    REMOVE_CONTAMINATION = "remove_contamination"
    NEEDS_REVIEW = "needs_review"


@dataclass(frozen=True)
class Cell:
    row_id: int
    col_id: int
    text: str


@dataclass
class Table:
    headers: list[str]
    rows: list[list[Cell]]
    header_row_id: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def col_count(self) -> int:
        return len(self.headers)

    def raw_rows(self) -> list[list[str]]:
        return [[cell.text for cell in row] for row in self.rows]

    def clone_with_raw_rows(self, raw_rows: list[list[str]]) -> "Table":
        rows: list[list[Cell]] = []
        width = len(self.headers)
        for row_id, raw in enumerate(raw_rows):
            padded = [*raw[:width], *([""] * max(0, width - len(raw)))]
            rows.append([Cell(row_id=row_id, col_id=col_id, text=padded[col_id]) for col_id in range(width)])
        return Table(headers=list(self.headers), rows=rows, header_row_id=self.header_row_id, metadata=dict(self.metadata))


@dataclass(frozen=True)
class RowSignature:
    row_id: int
    filled_columns: tuple[int, ...]
    cell_types: tuple[str, ...]
    numeric_count: int
    text_count: int
    date_count: int
    keyword_flags: tuple[str, ...]

    def cluster_key(self) -> tuple[Any, ...]:
        return (self.filled_columns, self.cell_types, self.keyword_flags)


@dataclass(frozen=True)
class ColumnProfile:
    col_id: int
    header: str
    dominant_type: str
    examples: tuple[str, ...]
    type_counts: dict[str, int]


@dataclass(frozen=True)
class TableFingerprint:
    row_count: int
    column_count: int
    column_profiles: list[ColumnProfile]
    row_signatures: list[RowSignature]


@dataclass(frozen=True)
class ColumnGrammar:
    col_id: int
    header: str
    dominant_type: str
    allowed_blank_behavior: str
    optional_likelihood: float
    common_regex_patterns: tuple[str, ...]
    blanks_valid_under_grouped_rows: bool


@dataclass(frozen=True)
class RowClassification:
    row_id: int
    role: RowRole
    confidence: float
    reason: str


@dataclass(frozen=True)
class Anomaly:
    row_id: int
    anomaly_type: AnomalyType
    severity: float
    reason: str
    columns: tuple[int, ...] = ()


@dataclass(frozen=True)
class RepairCandidate:
    action: RepairAction
    row_id: int
    score: float
    confidence: float
    reason: str
    after_row: tuple[str, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RepairDecision:
    action: RepairAction
    row_id: int
    confidence: float
    reason_code: str
    candidate: RepairCandidate | None = None
    source: str = "deterministic"


@dataclass
class RepairLogEntry:
    row_id: int
    action: str
    source: str
    confidence: float
    reason_code: str
    before: list[str]
    after: list[str] | None
    applied: bool
    rolled_back: bool = False


@dataclass(frozen=True)
class TableScore:
    total: float
    type_consistency: float
    role_distribution: float
    anomaly_penalty: float
    totals_consistency: float
