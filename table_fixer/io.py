from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .models import RepairLogEntry, RowClassification, Table, TableScore


def write_table_csv(table: Table, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(table.headers)
        writer.writerows(table.raw_rows())


def write_unresolved_rows(table: Table, unresolved_row_ids: list[int], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["row_id", *table.headers])
        raw_rows = table.raw_rows()
        for row_id in unresolved_row_ids:
            writer.writerow([row_id, *raw_rows[row_id]])


def write_json(data: Any, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(to_jsonable(data), indent=2), encoding="utf-8")


def build_confidence_report(
    table: Table,
    roles: list[RowClassification],
    unresolved_row_ids: list[int],
    log: list[RepairLogEntry],
    score: TableScore,
    candidate_summaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    visible_log = list(log)
    repaired_rows = {entry.row_id for entry in visible_log if entry.applied and not entry.rolled_back}
    row_confidence = {}
    for role in roles:
        row_repair_confidence = max((entry.confidence for entry in visible_log if entry.row_id == role.row_id), default=1.0)
        row_confidence[str(role.row_id)] = {
            "role": role.role.value,
            "role_confidence": role.confidence,
            "repair_confidence": row_repair_confidence,
            "status": "unresolved" if role.row_id in unresolved_row_ids else "repaired" if role.row_id in repaired_rows else "unchanged",
        }
    cell_confidence = {
        str(row_id): {
            str(col_id): (
                0.35
                if row_id in unresolved_row_ids
                else row_confidence[str(row_id)]["repair_confidence"]
            )
            for col_id in range(table.col_count)
        }
        for row_id in range(table.row_count)
    }
    return {
        "row_count": table.row_count,
        "column_count": table.col_count,
        "table_score": to_jsonable(score),
        "unresolved_rows": unresolved_row_ids,
        "row_confidence": row_confidence,
        "cell_confidence": cell_confidence,
        "candidate_summaries": candidate_summaries or [],
    }


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    return value
