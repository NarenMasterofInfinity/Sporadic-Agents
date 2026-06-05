from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ollama_client import OllamaClientError, OllamaLLMClient
from table_fixer.csv_loader import CSVLoader
from table_fixer.io import build_confidence_report, write_json, write_table_csv, write_unresolved_rows
from table_fixer.models import Cell, RepairAction, RepairLogEntry, RowClassification, RowRole, Table, TableScore

from .models import ColumnProfile, ColumnRepairResult, ColumnSplitPlan, RowFailure
from .prompts import build_detection_prompt, build_retry_prompt, build_row_repair_prompt, build_strong_cell_repair_prompt


NON_VALUE_TOKENS = {"", "nan", "none", "null", "n/a", "na"}
NUMERIC_TAIL_RE = r"\(?[+-]?[$EURGBP]*\d[\d,]*(?:\.\d+)?\)?(?:\s+[A-Z]{2,})?"


class RepairMode(str, Enum):
    DEFAULT = "default"
    STRONG = "strong"


@dataclass
class TableFixerResult:
    table: Table
    repair_log: list[RepairLogEntry]
    confidence_report: dict[str, Any]
    unresolved_row_ids: list[int]
    output_paths: dict[str, str] = field(default_factory=dict)
    llm_trace: list[dict[str, Any]] = field(default_factory=list)


class TableFixer:
    def __init__(
        self,
        *,
        mode: RepairMode | str = RepairMode.DEFAULT,
        llm_client: OllamaLLMClient | None = None,
        use_llm: bool = True,
        max_repair_attempts: int = 5,
    ) -> None:
        self.mode = RepairMode(mode)
        self.llm_client = llm_client
        self.use_llm = use_llm and llm_client is not None
        self.max_repair_attempts = max(1, min(max_repair_attempts, 5))
        self.loader = CSVLoader()
        self.llm_trace: list[dict[str, Any]] = []

    def fix_file(
        self,
        csv_path: str | Path,
        *,
        headers: list[str] | None = None,
        output_dir: str | Path = ".",
    ) -> TableFixerResult:
        table = self.loader.load(csv_path, headers=headers)
        result = self.fix_table(table)
        output = Path(output_dir)
        paths = {
            "repaired_csv": str(output / "repaired.csv"),
            "repair_log": str(output / "repair_log.json"),
            "confidence_report": str(output / "confidence_report.json"),
            "unresolved_rows": str(output / "unresolved_rows.csv"),
        }
        write_table_csv(result.table, paths["repaired_csv"])
        write_json(result.repair_log, paths["repair_log"])
        write_json(result.confidence_report, paths["confidence_report"])
        write_unresolved_rows(result.table, result.unresolved_row_ids, paths["unresolved_rows"])
        result.output_paths = paths
        return result

    def fix_table(self, table: Table) -> TableFixerResult:
        self.llm_trace = []
        headers = list(table.headers)
        rows = [list(row) for row in table.raw_rows()]
        profiles = self._build_profiles(headers, rows)
        plans = self._detect_split_columns(headers, profiles)
        planned_indices = {plan.column_index for plan in plans}
        for heuristic_plan in self._heuristic_split_plans(headers, rows):
            if heuristic_plan.column_index not in planned_indices:
                plans.append(heuristic_plan)
                planned_indices.add(heuristic_plan.column_index)
        plans = sorted(plans, key=lambda item: item.column_index, reverse=True)

        repair_log: list[RepairLogEntry] = []
        unresolved: set[int] = set()
        candidate_summaries: list[dict[str, Any]] = []

        for plan in plans:
            result = self._repair_column(headers, rows, plan)
            headers = result.headers
            rows = result.rows
            repair_log.extend(result.repair_log)
            unresolved.update(result.unresolved_row_ids)
            candidate_summaries.append(
                {
                    "column_name": plan.column_name,
                    "column_index": plan.column_index,
                    "output_columns": list(plan.output_columns),
                    "regex": plan.regex,
                    "attempts": result.attempts,
                    "applied_rows": result.applied_rows,
                    "failed_rows": len(result.failed_rows),
                }
            )

        if self.mode == RepairMode.STRONG:
            rows, strong_log, strong_unresolved = self._strong_cell_repair(headers, rows)
            repair_log.extend(strong_log)
            unresolved.update(strong_unresolved)

        repaired = self._table_from_headers_and_rows(headers, rows, table)
        roles = [
            RowClassification(row_id=row_id, role=RowRole.DATA_ROW, confidence=0.9, reason="v2_default_data_row")
            for row_id in range(repaired.row_count)
        ]
        score = TableScore(total=1.0, type_consistency=1.0, role_distribution=1.0, anomaly_penalty=0.0, totals_consistency=1.0)
        confidence_report = build_confidence_report(repaired, roles, sorted(unresolved), repair_log, score, candidate_summaries)
        return TableFixerResult(
            table=repaired,
            repair_log=repair_log,
            confidence_report=confidence_report,
            unresolved_row_ids=sorted(unresolved),
            llm_trace=list(self.llm_trace),
        )

    def _build_profiles(self, headers: list[str], rows: list[list[str]]) -> list[ColumnProfile]:
        profiles: list[ColumnProfile] = []
        for index, header in enumerate(headers):
            samples = []
            for row in rows:
                if index >= len(row):
                    continue
                value = self._normalize_cell(row[index])
                if value:
                    samples.append(value)
                if len(samples) >= 6:
                    break
            profiles.append(ColumnProfile(header=header, index=index, non_empty_samples=tuple(samples)))
        return profiles

    def _detect_split_columns(self, headers: list[str], profiles: list[ColumnProfile]) -> list[ColumnSplitPlan]:
        if not self.use_llm or self.llm_client is None:
            return []
        payload = self._generate_json(
            build_detection_prompt(headers, profiles),
            system=(
                "You are deciding which CSV columns require a deterministic regex split. "
                "Return one JSON object only. "
                "Do not repeat the input. "
                "Use split=true only when one source column can be split reliably."
            ),
        )
        return self._parse_plans(payload, headers)

    def _heuristic_split_plans(self, headers: list[str], rows: list[list[str]]) -> list[ColumnSplitPlan]:
        plans: list[ColumnSplitPlan] = []

        for index in range(len(headers) - 1):
            current_header = headers[index]
            next_header = headers[index + 1]
            if not self._looks_amount_like_header(next_header):
                continue

            candidate_samples = []
            blank_neighbor_count = 0
            for row in rows:
                if index + 1 >= len(row):
                    continue
                source = self._normalize_cell(row[index])
                neighbor = self._normalize_cell(row[index + 1])
                split_pair = self._split_text_and_numeric_tail(source)
                if split_pair and not neighbor:
                    blank_neighbor_count += 1
                    candidate_samples.append(split_pair)
            if blank_neighbor_count >= 2 and candidate_samples:
                left, right = candidate_samples[0]
                plans.append(
                    ColumnSplitPlan(
                        column_name=current_header,
                        column_index=index,
                        output_columns=(current_header, next_header),
                        regex=rf"^(.+?)\s+({NUMERIC_TAIL_RE})$",
                        sample_before=f"{left} {right}",
                        sample_after={current_header: left, next_header: right},
                        rationale="heuristic_existing_adjacent_amount_column",
                    )
                )

        for index, header in enumerate(headers):
            parts = tuple(part for part in header.split() if part.strip())
            if len(parts) != 2:
                continue
            samples = [self._normalize_cell(row[index]) for row in rows if index < len(row) and self._normalize_cell(row[index])]
            if not samples:
                continue
            sample = samples[0]
            if self._looks_like_date_prefix(sample):
                date_value, text_value = sample.split(" ", 1)
                plans.append(
                    ColumnSplitPlan(
                        column_name=header,
                        column_index=index,
                        output_columns=parts,
                        regex=r"^(\d{4}-\d{2}-\d{2})\s+(.+)$",
                        sample_before=sample,
                        sample_after={parts[0]: date_value, parts[1]: text_value},
                        rationale="heuristic_header_date_text_split",
                    )
                )
                continue
            split_pair = self._split_text_and_numeric_tail(sample)
            if split_pair:
                left, right = split_pair
                plans.append(
                    ColumnSplitPlan(
                        column_name=header,
                        column_index=index,
                        output_columns=parts,
                        regex=rf"^(.+?)\s+({NUMERIC_TAIL_RE})$",
                        sample_before=sample,
                        sample_after={parts[0]: left, parts[1]: right},
                        rationale="heuristic_header_text_numeric_split",
                    )
                )
                continue
            numeric_pair = self._split_two_numeric_values(sample)
            if numeric_pair:
                left, right = numeric_pair
                plans.append(
                    ColumnSplitPlan(
                        column_name=header,
                        column_index=index,
                        output_columns=parts,
                        regex=rf"^({NUMERIC_TAIL_RE})\s+({NUMERIC_TAIL_RE})$",
                        sample_before=sample,
                        sample_after={parts[0]: left, parts[1]: right},
                        rationale="heuristic_header_numeric_numeric_split",
                    )
                )

        deduped: dict[int, ColumnSplitPlan] = {}
        for plan in plans:
            deduped.setdefault(plan.column_index, plan)
        return list(deduped.values())

    def _repair_column(self, headers: list[str], rows: list[list[str]], plan: ColumnSplitPlan) -> ColumnRepairResult:
        working_headers = list(headers)
        working_rows = [list(row) for row in rows]
        current_plan = plan
        repair_log: list[RepairLogEntry] = []
        last_result: ColumnRepairResult | None = None
        attempts = 0

        while attempts < self.max_repair_attempts:
            attempts += 1
            sample_error = self._verify_plan_sample(current_plan)
            if sample_error:
                repaired_plan = self._repair_plan_regex_from_sample(current_plan)
                if repaired_plan is not None and repaired_plan.regex != current_plan.regex:
                    current_plan = repaired_plan
                    result = self._apply_regex_plan(working_headers, working_rows, current_plan, attempts)
                else:
                    result = ColumnRepairResult(
                        headers=list(working_headers),
                        rows=[list(row) for row in working_rows],
                        repair_log=[],
                        unresolved_row_ids=[],
                        attempts=attempts,
                        failed_rows=[RowFailure(row_id=-1, raw_value=current_plan.sample_before, reason=sample_error)],
                    )
            else:
                result = self._apply_regex_plan(working_headers, working_rows, current_plan, attempts)
            repair_log.extend(result.repair_log)
            if not result.failed_rows or not self.use_llm or self.llm_client is None:
                result.attempts = attempts
                return result

            profiles = self._build_profiles(result.headers, result.rows)
            payload = self._generate_json(
                build_retry_prompt(result.headers, profiles, current_plan, result.failed_rows, attempts),
                system=(
                    "You are repairing one failed CSV column split. "
                    "Return one JSON object only. "
                    "Either set split=false or provide a corrected split=true decision."
                ),
            )
            plans = self._parse_plans(payload, result.headers)
            if not plans:
                result.attempts = attempts
                last_result = result
                break
            current_plan = plans[0]
            working_headers = list(result.headers)
            working_rows = [list(row) for row in result.rows]
            last_result = result

        if last_result is None:
            last_result = self._apply_regex_plan(working_headers, working_rows, current_plan, attempts)
            repair_log.extend(last_result.repair_log)

        row_repair_result = self._repair_failed_rows_with_llm(last_result.headers, last_result.rows, current_plan, last_result.failed_rows)
        repair_log.extend(row_repair_result.repair_log)
        return ColumnRepairResult(
            headers=row_repair_result.headers,
            rows=row_repair_result.rows,
            repair_log=repair_log,
            unresolved_row_ids=list(row_repair_result.unresolved_row_ids),
            attempts=attempts + row_repair_result.attempts,
            applied_rows=last_result.applied_rows + row_repair_result.applied_rows,
            failed_rows=row_repair_result.failed_rows,
        )

    def _apply_regex_plan(
        self,
        headers: list[str],
        raw_rows: list[list[str]],
        plan: ColumnSplitPlan,
        attempt: int,
    ) -> ColumnRepairResult:
        try:
            pattern = re.compile(plan.regex)
        except re.error as exc:
            return ColumnRepairResult(
                headers=list(headers),
                rows=[list(row) for row in raw_rows],
                repair_log=[],
                unresolved_row_ids=[],
                attempts=attempt,
                failed_rows=[RowFailure(row_id=-1, raw_value=plan.regex, reason=f"invalid_regex: {exc}")],
            )

        replace_source = self._plan_replaces_source(headers, plan)
        result_headers = self._result_headers_for_plan(headers, plan)
        rows = [self._reshape_row_for_plan(row, plan, replace_source) for row in raw_rows]
        repair_log: list[RepairLogEntry] = []
        failures: list[RowFailure] = []
        unresolved: set[int] = set()
        applied_rows = 0

        for row_id, row in enumerate(rows):
            source_value = self._normalize_cell(row[plan.column_index])
            if not source_value:
                continue
            if not self._row_needs_split(row, plan, replace_source):
                continue

            match = pattern.fullmatch(source_value)
            if match is None:
                failures.append(RowFailure(row_id=row_id, raw_value=source_value, reason="split_regex_no_match"))
                unresolved.add(row_id)
                continue

            split_values = self._extract_split_values(match, plan)
            verification_error = self._verify_split(split_values, plan)
            if verification_error:
                failures.append(RowFailure(row_id=row_id, raw_value=source_value, reason=verification_error))
                unresolved.add(row_id)
                repair_log.append(
                    RepairLogEntry(
                        row_id=row_id,
                        action=RepairAction.NEEDS_REVIEW.value,
                        source="llm_split_verifier",
                        confidence=0.25,
                        reason_code=f"attempt_{attempt}_{verification_error}",
                        before=list(row),
                        after=None,
                        applied=False,
                    )
                )
                continue

            before = list(row)
            after = list(row)
            for offset, output_column in enumerate(plan.output_columns):
                after[plan.column_index + offset] = split_values[output_column]
            rows[row_id] = after
            applied_rows += 1
            unresolved.discard(row_id)
            repair_log.append(
                RepairLogEntry(
                    row_id=row_id,
                    action=RepairAction.SPLIT_CELL.value,
                    source="llm_split_regex",
                    confidence=0.9,
                    reason_code=f"attempt_{attempt}_column_split_{self._slug(plan.column_name)}",
                    before=before,
                    after=after,
                    applied=True,
                )
            )

        return ColumnRepairResult(
            headers=result_headers,
            rows=rows,
            repair_log=repair_log,
            unresolved_row_ids=sorted(unresolved),
            attempts=attempt,
            applied_rows=applied_rows,
            failed_rows=failures,
        )

    def _repair_failed_rows_with_llm(
        self,
        headers: list[str],
        rows: list[list[str]],
        plan: ColumnSplitPlan,
        failures: list[RowFailure],
    ) -> ColumnRepairResult:
        if not failures or not self.use_llm or self.llm_client is None:
            return ColumnRepairResult(
                headers=list(headers),
                rows=[list(row) for row in rows],
                repair_log=[],
                unresolved_row_ids=sorted({failure.row_id for failure in failures if failure.row_id >= 0}),
                failed_rows=failures,
            )

        working_rows = [list(row) for row in rows]
        remaining = [failure for failure in failures if failure.row_id >= 0]
        repair_log: list[RepairLogEntry] = []
        attempts = 0
        applied_rows = 0

        while remaining and attempts < self.max_repair_attempts:
            attempts += 1
            payload = self._generate_json(
                build_row_repair_prompt(headers, plan, remaining, attempts),
                system=(
                    "You are repairing specific CSV rows that failed a column split regex. "
                    "Return JSON only."
                ),
            )
            repairs = self._extract_row_repairs(payload, plan)
            if not isinstance(repairs, list):
                break

            repaired_row_ids: set[int] = set()
            next_remaining: list[RowFailure] = []
            for failure in remaining:
                row_payload = next((item for item in repairs if int(item.get("row_id", -1)) == failure.row_id), None)
                if row_payload is None:
                    next_remaining.append(failure)
                    continue
                values = row_payload.get("values", {})
                if not isinstance(values, dict):
                    next_remaining.append(RowFailure(failure.row_id, failure.raw_value, "row_repair_invalid_values"))
                    continue
                split_values = {column: self._normalize_cell(values.get(column, "")) for column in plan.output_columns}
                verification_error = self._verify_split(split_values, plan)
                if verification_error:
                    next_remaining.append(RowFailure(failure.row_id, failure.raw_value, f"row_repair_{verification_error}"))
                    continue

                before = list(working_rows[failure.row_id])
                after = list(working_rows[failure.row_id])
                for offset, output_column in enumerate(plan.output_columns):
                    after[plan.column_index + offset] = split_values[output_column]
                working_rows[failure.row_id] = after
                repaired_row_ids.add(failure.row_id)
                applied_rows += 1
                repair_log.append(
                    RepairLogEntry(
                        row_id=failure.row_id,
                        action=RepairAction.SPLIT_CELL.value,
                        source="llm_split_row_repair",
                        confidence=0.72,
                        reason_code=f"row_repair_attempt_{attempts}_{self._slug(plan.column_name)}",
                        before=before,
                        after=after,
                        applied=True,
                    )
                )

            for failure in remaining:
                if failure.row_id not in repaired_row_ids:
                    repair_log.append(
                        RepairLogEntry(
                            row_id=failure.row_id,
                            action=RepairAction.NEEDS_REVIEW.value,
                            source="llm_split_row_repair",
                            confidence=0.3,
                            reason_code=f"row_repair_attempt_{attempts}_unresolved",
                            before=list(working_rows[failure.row_id]),
                            after=None,
                            applied=False,
                        )
                    )
            if len(next_remaining) == len(remaining):
                remaining = next_remaining
                break
            remaining = next_remaining

        return ColumnRepairResult(
            headers=list(headers),
            rows=working_rows,
            repair_log=repair_log,
            unresolved_row_ids=sorted({failure.row_id for failure in remaining}),
            attempts=attempts,
            applied_rows=applied_rows,
            failed_rows=remaining,
        )

    def _strong_cell_repair(self, headers: list[str], rows: list[list[str]]) -> tuple[list[list[str]], list[RepairLogEntry], list[int]]:
        if not self.use_llm or self.llm_client is None:
            return [list(row) for row in rows], [], []

        working_rows = [list(row) for row in rows]
        repair_log: list[RepairLogEntry] = []
        unresolved: set[int] = set()
        repaired_rows: set[int] = set()

        for round_number in range(1, min(self.max_repair_attempts, 5) + 1):
            profiles = self._build_profiles(headers, working_rows)
            candidates = [
                candidate
                for candidate in self._strong_cell_candidates(headers, working_rows, profiles)
                if candidate["row_id"] not in repaired_rows
            ][:12]
            if not candidates:
                break

            changed_in_round = False
            remaining_candidates: list[dict[str, Any]] = []
            for candidate in candidates:
                row_id = int(candidate["row_id"])
                before = list(working_rows[row_id])
                deterministic = self._deterministic_strong_after_row(headers, before)
                if deterministic is None:
                    remaining_candidates.append(candidate)
                    continue
                validation_error = self._validate_strong_after_row(headers, before, deterministic)
                if validation_error or deterministic == before:
                    remaining_candidates.append(candidate)
                    continue
                working_rows[row_id] = deterministic
                repaired_rows.add(row_id)
                unresolved.discard(row_id)
                changed_in_round = True
                repair_log.append(
                    RepairLogEntry(
                        row_id=row_id,
                        action="strong_deterministic_cell_repair",
                        source="deterministic_strong_cell_repair",
                        confidence=0.88,
                        reason_code="high_confidence_shift_or_spill",
                        before=before,
                        after=deterministic,
                        applied=True,
                    )
                )

            candidates = remaining_candidates
            if not candidates:
                continue

            for batch in self._chunks(candidates, 5):
                payload = self._generate_json(
                    build_strong_cell_repair_prompt(headers, profiles, batch, round_number),
                    system=(
                        "You repair only cell-level CSV structure after column splitting. "
                        "Return one JSON object only. "
                        "Never delete or invent row content."
                    ),
                )
                repairs = payload.get("repairs", [])
                if not isinstance(repairs, list):
                    continue
                for repair in repairs:
                    if not isinstance(repair, dict):
                        continue
                    row_id = int(repair.get("row_id", -1))
                    if not (0 <= row_id < len(working_rows)):
                        continue
                    action = str(repair.get("action", "needs_review")).strip().lower()
                    confidence = self._clamp_float(repair.get("confidence", 0.0))
                    before = list(working_rows[row_id])
                    after = repair.get("after_row")

                    if action in {"keep", "needs_review"}:
                        if action == "needs_review":
                            unresolved.add(row_id)
                            repair_log.append(
                                RepairLogEntry(
                                    row_id=row_id,
                                    action=RepairAction.NEEDS_REVIEW.value,
                                    source="llm_strong_cell_repair",
                                    confidence=max(confidence, 0.25),
                                    reason_code=str(repair.get("reason", "strong_needs_review")),
                                    before=before,
                                    after=None,
                                    applied=False,
                                )
                            )
                        continue

                    if not isinstance(after, list):
                        unresolved.add(row_id)
                        continue
                    after_row = [self._normalize_cell(value) for value in after]
                    validation_error = self._validate_strong_after_row(headers, before, after_row)
                    if validation_error:
                        unresolved.add(row_id)
                        repair_log.append(
                            RepairLogEntry(
                                row_id=row_id,
                                action=RepairAction.NEEDS_REVIEW.value,
                                source="llm_strong_cell_validator",
                                confidence=0.25,
                                reason_code=validation_error,
                                before=before,
                                after=None,
                                applied=False,
                            )
                        )
                        continue

                    if after_row == before:
                        continue
                    working_rows[row_id] = after_row
                    repaired_rows.add(row_id)
                    unresolved.discard(row_id)
                    changed_in_round = True
                    repair_log.append(
                        RepairLogEntry(
                            row_id=row_id,
                            action=f"strong_{action}",
                            source="llm_strong_cell_repair",
                            confidence=max(confidence, 0.6),
                            reason_code=str(repair.get("reason", f"strong_{action}")),
                            before=before,
                            after=after_row,
                            applied=True,
                        )
                    )

            if not changed_in_round:
                break

        return working_rows, repair_log, sorted(unresolved)

    def _deterministic_strong_after_row(self, headers: list[str], row: list[str]) -> list[str] | None:
        padded = [*row[: len(headers)], *([""] * max(0, len(headers) - len(row)))]

        if padded and not self._normalize_cell(padded[0]):
            shifted = padded[1:] + [""]
            if self._row_fits_headers(headers, shifted):
                return shifted

        for index in range(len(headers) - 1):
            source = self._normalize_cell(padded[index])
            neighbor = self._normalize_cell(padded[index + 1])
            if neighbor or not self._looks_amount_like_header(headers[index + 1]):
                continue
            split_pair = self._split_text_and_numeric_tail(source)
            if not split_pair:
                continue
            left, right = split_pair
            repaired = list(padded)
            repaired[index] = left
            repaired[index + 1] = right
            return repaired

        return None

    def _strong_cell_candidates(
        self,
        headers: list[str],
        rows: list[list[str]],
        profiles: list[ColumnProfile],
    ) -> list[dict[str, Any]]:
        expected_kinds = [self._expected_kind(header, profile.non_empty_samples) for header, profile in zip(headers, profiles)]
        candidates: list[dict[str, Any]] = []

        for row_id, row in enumerate(rows):
            reasons: list[str] = []
            padded = [*row[: len(headers)], *([""] * max(0, len(headers) - len(row)))]

            if len(row) != len(headers):
                reasons.append("row_width_differs_from_header_count")

            for col_id, value in enumerate(padded):
                text = self._normalize_cell(value)
                if not text:
                    continue
                actual = self._cell_kind(text)
                expected = expected_kinds[col_id]
                if expected != "mixed" and actual != "text" and actual != expected:
                    target = self._best_blank_target_for_kind(padded, expected_kinds, actual)
                    if target is not None and target != col_id:
                        reasons.append(f"{headers[col_id]}_looks_like_{actual}_but_{headers[target]}_is_blank")
                if col_id + 1 < len(headers) and not self._normalize_cell(padded[col_id + 1]):
                    if self._split_text_and_numeric_tail(text) and self._looks_amount_like_header(headers[col_id + 1]):
                        reasons.append(f"{headers[col_id]}_may_spill_into_blank_{headers[col_id + 1]}")
                if col_id > 0 and not self._normalize_cell(padded[col_id - 1]) and self._value_fits_header(headers[col_id - 1], text):
                    reasons.append(f"{headers[col_id]}_may_be_shifted_right")

            if reasons:
                candidates.append(
                    {
                        "row_id": row_id,
                        "reasons": reasons[:4],
                        "before_row": padded,
                        "previous_row": rows[row_id - 1] if row_id > 0 else None,
                        "next_row": rows[row_id + 1] if row_id + 1 < len(rows) else None,
                    }
                )

        return candidates

    def _validate_strong_after_row(self, headers: list[str], before: list[str], after: list[str]) -> str | None:
        if len(after) != len(headers):
            return "strong_after_row_width_mismatch"
        if self._row_content_signature(before) != self._row_content_signature(after):
            return "strong_after_row_does_not_preserve_content"
        return None

    def _row_fits_headers(self, headers: list[str], row: list[str]) -> bool:
        for header, value in zip(headers, row):
            text = self._normalize_cell(value)
            if not text:
                continue
            expected = self._expected_kind(header, (text,))
            actual = self._cell_kind(text)
            if expected != "mixed" and actual != "text" and expected != actual:
                return False
        return True

    def _expected_kind(self, header: str, samples: tuple[str, ...]) -> str:
        key = header.strip().lower()
        if "date" in key:
            return "date"
        if any(token in key for token in ("amount", "balance", "debit", "credit", "value")):
            return "number"
        kinds = [self._cell_kind(sample) for sample in samples if self._normalize_cell(sample)]
        if not kinds:
            return "mixed"
        dominant = max(set(kinds), key=kinds.count)
        return dominant if kinds.count(dominant) >= max(2, len(kinds) // 2) else "mixed"

    def _cell_kind(self, value: str) -> str:
        text = self._normalize_cell(value)
        if not text:
            return "blank"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return "date"
        if self._looks_like_numeric(text):
            return "number"
        return "text"

    def _best_blank_target_for_kind(self, row: list[str], expected_kinds: list[str], actual_kind: str) -> int | None:
        for index, expected in enumerate(expected_kinds):
            if expected == actual_kind and not self._normalize_cell(row[index]):
                return index
        return None

    def _value_fits_header(self, header: str, value: str) -> bool:
        return self._expected_kind(header, (value,)) == self._cell_kind(value)

    def _row_content_signature(self, row: list[str]) -> str:
        joined = "".join(self._normalize_cell(value) for value in row)
        return re.sub(r"\s+", "", joined)

    def _chunks(self, values: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
        return [values[index : index + size] for index in range(0, len(values), size)]

    def _clamp_float(self, value: Any) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    def _parse_plans(self, payload: dict[str, Any], headers: list[str]) -> list[ColumnSplitPlan]:
        raw_items = payload.get("column_decisions", payload.get("merged_columns", []))
        if not isinstance(raw_items, list):
            return []

        header_to_index = {header: index for index, header in enumerate(headers)}
        plans: list[ColumnSplitPlan] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            if not bool(item.get("split", False)):
                continue
            column_name = str(item.get("column_name", "")).strip()
            regex = str(item.get("regex", "")).strip()
            output_values = item.get("output_columns", item.get("target_columns", []))
            output_columns = self._canonicalize_output_columns(
                column_name,
                tuple(str(value).strip() for value in output_values if str(value).strip()),
                headers,
            )
            sample_before = self._normalize_cell(item.get("sample_before", ""))
            sample_after = item.get("sample_after", {})
            if (
                column_name not in header_to_index
                or not regex
                or len(output_columns) < 2
                or not sample_before
                or not isinstance(sample_after, dict)
            ):
                continue
            if any(self._normalize_cell(sample_after.get(column, "")) == "" for column in output_columns):
                continue
            plans.append(
                ColumnSplitPlan(
                    column_name=column_name,
                    column_index=header_to_index[column_name],
                    output_columns=output_columns,
                    regex=regex,
                    sample_before=sample_before,
                    sample_after={column: self._normalize_cell(sample_after.get(column, "")) for column in output_columns},
                    rationale=str(item.get("rationale", "")),
                )
            )
        return plans

    def _generate_json(self, prompt: str, *, system: str) -> dict[str, Any]:
        if self.llm_client is None:
            return {}
        trace_entry = {
            "system": system,
            "prompt": prompt,
            "response": "",
            "parsed": None,
            "error": None,
        }
        try:
            raw = self.llm_client.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                options={"temperature": 0},
            )
            trace_entry["response"] = raw
            parsed = self._parse_json(raw)
            trace_entry["parsed"] = parsed
            return parsed
        except (OllamaClientError, ValueError, TypeError, json.JSONDecodeError) as exc:
            trace_entry["error"] = str(exc)
            return {}
        finally:
            trace_entry["call_index"] = len(self.llm_trace) + 1
            self.llm_trace.append(trace_entry)

    def _parse_json(self, raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        text = self._extract_json_text(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            escaped = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)
            return json.loads(escaped)

    def _verify_plan_sample(self, plan: ColumnSplitPlan) -> str | None:
        try:
            pattern = re.compile(plan.regex)
        except re.error as exc:
            return f"invalid_regex: {exc}"
        match = pattern.fullmatch(plan.sample_before)
        if match is None:
            return "sample_before_does_not_match_regex"
        split_values = self._extract_split_values(match, plan)
        for output_column in plan.output_columns:
            if self._normalize_cell(plan.sample_after.get(output_column, "")) != split_values.get(output_column, ""):
                return f"sample_after_mismatch_for_{self._slug(output_column)}"
        return self._verify_split(split_values, plan)

    def _verify_split(self, split_values: dict[str, str], plan: ColumnSplitPlan) -> str | None:
        for output_column in plan.output_columns:
            if not self._normalize_cell(split_values.get(output_column, "")):
                return f"missing_value_for_{self._slug(output_column)}"
        return None

    def _extract_split_values(self, match: re.Match[str], plan: ColumnSplitPlan) -> dict[str, str]:
        group_dict = match.groupdict()
        if all(column in group_dict for column in plan.output_columns):
            return {column: self._normalize_cell(group_dict[column]) for column in plan.output_columns}
        positional_groups = match.groups()
        return {
            column: self._normalize_cell(positional_groups[index] if index < len(positional_groups) else "")
            for index, column in enumerate(plan.output_columns)
        }

    def _row_needs_split(self, row: list[str], plan: ColumnSplitPlan, replace_source: bool) -> bool:
        source_value = self._normalize_cell(row[plan.column_index])
        if not source_value:
            return False
        if replace_source:
            return True
        for offset in range(1, len(plan.output_columns)):
            index = plan.column_index + offset
            if index < len(row) and self._normalize_cell(row[index]):
                return False
        return True

    def _plan_replaces_source(self, headers: list[str], plan: ColumnSplitPlan) -> bool:
        end = plan.column_index + len(plan.output_columns)
        if end > len(headers):
            return True
        return list(headers[plan.column_index:end]) != list(plan.output_columns)

    def _result_headers_for_plan(self, headers: list[str], plan: ColumnSplitPlan) -> list[str]:
        if not self._plan_replaces_source(headers, plan):
            return list(headers)
        return [*headers[: plan.column_index], *plan.output_columns, *headers[plan.column_index + 1 :]]

    def _reshape_row_for_plan(self, row: list[str], plan: ColumnSplitPlan, replace_source: bool) -> list[str]:
        if not replace_source:
            return list(row)
        source_value = row[plan.column_index] if plan.column_index < len(row) else ""
        return [
            *row[: plan.column_index],
            source_value,
            *([""] * (len(plan.output_columns) - 1)),
            *row[plan.column_index + 1 :],
        ]

    def _table_from_headers_and_rows(self, headers: list[str], rows: list[list[str]], source_table: Table) -> Table:
        table_rows: list[list[Cell]] = []
        for row_id, raw in enumerate(rows):
            padded = [*raw[: len(headers)], *([""] * max(0, len(headers) - len(raw)))]
            table_rows.append([Cell(row_id=row_id, col_id=col_id, text=padded[col_id]) for col_id in range(len(headers))])
        return Table(headers=list(headers), rows=table_rows, header_row_id=source_table.header_row_id, metadata=dict(source_table.metadata))

    def _normalize_cell(self, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        return "" if text.lower() in NON_VALUE_TOKENS else text

    def _slug(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "column"

    def _extract_json_text(self, text: str) -> str:
        start = text.find("{")
        if start == -1:
            return text
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        return text

    def _looks_amount_like_header(self, header: str) -> bool:
        key = header.strip().lower()
        return any(token in key for token in ("amount", "balance", "debit", "credit", "value"))

    def _repair_plan_regex_from_sample(self, plan: ColumnSplitPlan) -> ColumnSplitPlan | None:
        if len(plan.output_columns) != 2:
            return None
        left = self._normalize_cell(plan.sample_after.get(plan.output_columns[0], ""))
        right = self._normalize_cell(plan.sample_after.get(plan.output_columns[1], ""))
        if not left or not right:
            return None
        if plan.sample_before == f"{left} {right}":
            if self._looks_like_date(left):
                regex = rf"^(\d{{4}}-\d{{2}}-\d{{2}})\s+(.+)$"
            elif self._looks_like_numeric(right):
                regex = rf"^(.+?)\s+({NUMERIC_TAIL_RE})$"
            elif self._looks_like_numeric(left) and self._looks_like_numeric(right):
                regex = rf"^({NUMERIC_TAIL_RE})\s+({NUMERIC_TAIL_RE})$"
            else:
                regex = r"^(.+?)\s+(.+)$"
            return ColumnSplitPlan(
                column_name=plan.column_name,
                column_index=plan.column_index,
                output_columns=plan.output_columns,
                regex=regex,
                sample_before=plan.sample_before,
                sample_after=dict(plan.sample_after),
                rationale=plan.rationale,
            )
        return None

    def _canonicalize_output_columns(
        self,
        column_name: str,
        output_columns: tuple[str, ...],
        headers: list[str],
    ) -> tuple[str, ...]:
        if len(output_columns) < 2:
            return ()

        existing_lookup = {header.lower(): header for header in headers}
        source_parts = tuple(part for part in column_name.split() if part.strip())
        source_lookup = {part.lower(): part for part in source_parts}

        normalized: list[str] = []
        for value in output_columns:
            key = value.lower()
            if key in existing_lookup:
                normalized.append(existing_lookup[key])
                continue
            if key in source_lookup:
                normalized.append(source_lookup[key])
                continue
            return ()

        if len(set(item.lower() for item in normalized)) != len(normalized):
            return ()
        return tuple(normalized)

    def _looks_like_date(self, value: str) -> bool:
        return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value))

    def _looks_like_numeric(self, value: str) -> bool:
        return bool(re.fullmatch(NUMERIC_TAIL_RE, value))

    def _looks_like_date_prefix(self, value: str) -> bool:
        return bool(re.match(r"^\d{4}-\d{2}-\d{2}\s+", value))

    def _split_text_and_numeric_tail(self, value: str) -> tuple[str, str] | None:
        match = re.fullmatch(rf"(.+?)\s+({NUMERIC_TAIL_RE})", value)
        if not match:
            return None
        left = self._normalize_cell(match.group(1))
        right = self._normalize_cell(match.group(2))
        if not left or not right:
            return None
        return left, right

    def _split_two_numeric_values(self, value: str) -> tuple[str, str] | None:
        match = re.fullmatch(rf"({NUMERIC_TAIL_RE})\s+({NUMERIC_TAIL_RE})", value)
        if not match:
            return None
        left = self._normalize_cell(match.group(1))
        right = self._normalize_cell(match.group(2))
        if not left or not right:
            return None
        return left, right

    def _extract_row_repairs(self, payload: dict[str, Any], plan: ColumnSplitPlan) -> list[dict[str, Any]] | None:
        repairs = payload.get("repairs")
        if isinstance(repairs, list):
            return repairs

        rows_to_repair = payload.get("rows_to_repair")
        if not isinstance(rows_to_repair, list):
            return None

        converted: list[dict[str, Any]] = []
        for item in rows_to_repair:
            if not isinstance(item, dict):
                continue
            repaired_values = item.get("repaired_values")
            if isinstance(repaired_values, dict):
                converted.append(
                    {
                        "row_id": item.get("row_id", -1),
                        "values": {column: repaired_values.get(column) for column in plan.output_columns},
                    }
                )
                continue
            if all(column in item for column in plan.output_columns):
                converted.append(
                    {
                        "row_id": item.get("row_id", -1),
                        "values": {column: item.get(column) for column in plan.output_columns},
                    }
                )
        return converted
