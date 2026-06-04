from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ollama_client import OllamaLLMClient

from .anomalies import SignatureAnomalyAgent
from .candidates import CandidateRepairAgent
from .clustering import ClusteredResolution
from .csv_loader import CSVLoader
from .delete_review import DeleteCandidateAgent
from .fingerprint import TableFingerprintAgent
from .grammar import ColumnGrammarAgent
from .io import build_confidence_report, write_json, write_table_csv, write_unresolved_rows
from .judge import RepairJudge
from .llm_resolver import LLMResolver
from .models import RepairAction, RepairDecision, RepairLogEntry, RowRole, Table
from .review import MissingCellReviewAgent
from .row_roles import RowRoleAgent
from .structure import ContaminationPruningAgent, StructureReconstructionAgent


class RepairMode(str, Enum):
    STRONG = "strong"
    STRONGER = "stronger"
    STRONGEST = "strongest"


@dataclass
class TableFixerResult:
    table: Table
    repair_log: list[RepairLogEntry]
    confidence_report: dict
    unresolved_row_ids: list[int]
    output_paths: dict[str, str] = field(default_factory=dict)


class TableFixer:
    def __init__(
        self,
        *,
        mode: RepairMode | str = RepairMode.STRONGER,
        llm_client: OllamaLLMClient | None = None,
        use_llm: bool = True,
    ) -> None:
        self.mode = RepairMode(mode)
        self.llm_client = llm_client
        self.use_llm = use_llm and llm_client is not None
        self.loader = CSVLoader()
        self.fingerprint_agent = TableFingerprintAgent()
        self.grammar_agent = ColumnGrammarAgent()
        self.row_role_agent = RowRoleAgent()
        self.anomaly_agent = SignatureAnomalyAgent()
        self.candidate_agent = CandidateRepairAgent()
        self.clusterer = ClusteredResolution()
        self.judge = RepairJudge()
        self.structure_agent = StructureReconstructionAgent()
        self.contamination_agent = ContaminationPruningAgent()
        self.missing_cell_review_agent = MissingCellReviewAgent()
        self.delete_candidate_agent = DeleteCandidateAgent()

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
        table = self.structure_agent.reconstruct(table)
        original = table
        fingerprint = self.fingerprint_agent.create(table)
        grammars = self.grammar_agent.infer(table, fingerprint)
        roles = self.row_role_agent.classify(table, fingerprint)
        anomalies = self.anomaly_agent.detect(table, fingerprint, grammars, roles)
        candidates_by_row = self.candidate_agent.generate(table, anomalies, grammars, roles)
        decisions = self._decide(table, fingerprint, grammars, roles, anomalies, candidates_by_row)
        decisions.extend(self._strongest_contamination_decisions(table, roles))
        decisions.extend(
            self.delete_candidate_agent.decisions(
                table,
                fingerprint,
                grammars,
                roles,
                llm_client=self.llm_client,
                use_llm=self.use_llm,
            )
        )
        decisions.extend(self.missing_cell_review_agent.decisions(table, grammars, roles))
        decisions = self._dedupe_decisions(decisions)
        repaired, log, unresolved = self._apply_decisions(table, decisions)

        if self.mode in {RepairMode.STRONGER, RepairMode.STRONGEST}:
            repaired = self.judge.rollback_worse_repairs(original, repaired, log)

        candidate_summaries: list[dict] = []
        if self.mode == RepairMode.STRONGEST:
            repaired, candidate_summaries = self._choose_best_table_candidate(repaired)

        repaired, log, unresolved = self._append_post_repair_review(repaired, log, unresolved)

        final_fp = self.fingerprint_agent.create(repaired)
        final_roles = self.row_role_agent.classify(repaired, final_fp)
        final_score = self.judge.score(repaired)
        confidence_report = build_confidence_report(repaired, final_roles, unresolved, log, final_score, candidate_summaries)
        return TableFixerResult(repaired, log, confidence_report, unresolved)

    def _decide(self, table, fingerprint, grammars, roles, anomalies, candidates_by_row) -> list[RepairDecision]:
        decisions: list[RepairDecision] = []
        role_by_row = {role.row_id: role for role in roles}
        if self.mode in {RepairMode.STRONGER, RepairMode.STRONGEST}:
            clusters = self.clusterer.group(anomalies, fingerprint.row_signatures)
            for cluster in clusters:
                representative = cluster[0]
                row_candidates = candidates_by_row.get(representative.row_id, [])
                decision = self._decide_row(table, fingerprint, grammars, roles, representative.row_id, row_candidates, role_by_row)
                if decision.confidence >= 0.85:
                    for anomaly in cluster:
                        row_candidate = self._same_action_candidate(candidates_by_row.get(anomaly.row_id, []), decision.action)
                        decisions.append(
                            RepairDecision(decision.action, anomaly.row_id, decision.confidence, f"clustered_{decision.reason_code}", row_candidate, "cluster")
                        )
                else:
                    for anomaly in cluster:
                        decisions.append(self._decide_row(table, fingerprint, grammars, roles, anomaly.row_id, candidates_by_row.get(anomaly.row_id, []), role_by_row))
        else:
            for row_id, row_candidates in candidates_by_row.items():
                decisions.append(self._decide_row(table, fingerprint, grammars, roles, row_id, row_candidates, role_by_row))
        return self._dedupe_decisions(decisions)

    def _decide_row(self, table, fingerprint, grammars, roles, row_id, candidates, role_by_row) -> RepairDecision:
        if not candidates:
            return RepairDecision(RepairAction.KEEP, row_id, 1.0, "no_anomaly")
        top = candidates[0]
        second = candidates[1] if len(candidates) > 1 else None
        role = role_by_row[row_id]
        low_confidence = top.confidence < self._auto_threshold()
        close_scores = second is not None and abs(top.score - second.score) < 0.12
        changes_data = top.after_row is not None and list(top.after_row) != table.raw_rows()[row_id]
        needs_llm = self.use_llm and (
            self.mode != RepairMode.STRONG
            and (close_scores or role.role == RowRole.UNKNOWN or changes_data or low_confidence)
            and not self._csv_is_tiny(table)
        )
        if self.use_llm and self._csv_is_tiny(table) and (role.role == RowRole.UNKNOWN or close_scores):
            needs_llm = True
        if needs_llm:
            return LLMResolver(self.llm_client).resolve(table, fingerprint, grammars, roles, row_id, candidates)
        return RepairDecision(top.action, row_id, top.confidence, top.reason, top, "deterministic")

    def _apply_decisions(self, table: Table, decisions: list[RepairDecision]) -> tuple[Table, list[RepairLogEntry], list[int]]:
        raw_rows = table.raw_rows()
        log: list[RepairLogEntry] = []
        unresolved: list[int] = []
        threshold = self._auto_threshold()
        for decision in sorted(decisions, key=lambda item: item.row_id, reverse=True):
            before = list(raw_rows[decision.row_id])
            candidate = decision.candidate
            after = list(candidate.after_row) if candidate and candidate.after_row else before
            applied = False
            if decision.action == RepairAction.NEEDS_REVIEW or decision.confidence < threshold:
                unresolved.append(decision.row_id)
            elif decision.action in {RepairAction.SHIFT_LEFT, RepairAction.SHIFT_RIGHT, RepairAction.SPLIT_CELL}:
                raw_rows[decision.row_id] = after
                applied = True
            elif decision.action in {RepairAction.MERGE_WITH_PREVIOUS, RepairAction.MERGE_WITH_NEXT}:
                target = decision.row_id - 1 if decision.action == RepairAction.MERGE_WITH_PREVIOUS else decision.row_id
                raw_rows[target] = after
                if decision.action == RepairAction.MERGE_WITH_PREVIOUS:
                    raw_rows.pop(decision.row_id)
                else:
                    raw_rows.pop(decision.row_id + 1)
                applied = True
            elif decision.action in {
                RepairAction.REMOVE_CONTAMINATION,
            }:
                applied = False
                after = []
            elif decision.action in {
                RepairAction.MARK_AS_SECTION,
                RepairAction.MARK_AS_SUBTOTAL,
                RepairAction.MARK_AS_FOOTNOTE,
                RepairAction.MARK_AS_REPEATED_HEADER,
            }:
                applied = True
                after = before
            elif decision.action == RepairAction.KEEP:
                applied = False
            else:
                unresolved.append(decision.row_id)
            log.append(
                RepairLogEntry(
                    row_id=decision.row_id,
                    action=decision.action.value,
                    source=decision.source,
                    confidence=round(decision.confidence, 3),
                    reason_code=decision.reason_code,
                    before=before,
                    after=[] if decision.action == RepairAction.REMOVE_CONTAMINATION else after if applied else None,
                    applied=applied,
                )
            )
        return table.clone_with_raw_rows(raw_rows), list(reversed(log)), sorted(set(unresolved))

    def _strongest_contamination_decisions(self, table: Table, roles) -> list[RepairDecision]:
        if self.mode != RepairMode.STRONGEST:
            return []

        return self.contamination_agent.decisions(table, roles, RepairDecision, RepairAction)

    def _append_post_repair_review(
        self,
        table: Table,
        log: list[RepairLogEntry],
        unresolved: list[int],
    ) -> tuple[Table, list[RepairLogEntry], list[int]]:
        fingerprint = self.fingerprint_agent.create(table)
        grammars = self.grammar_agent.infer(table, fingerprint)
        roles = self.row_role_agent.classify(table, fingerprint)
        existing_review_rows = {
            entry.row_id
            for entry in log
            if entry.action == RepairAction.NEEDS_REVIEW.value and not entry.applied
        }
        for decision in self.missing_cell_review_agent.decisions(table, grammars, roles):
            if decision.row_id in existing_review_rows:
                continue
            before = table.raw_rows()[decision.row_id]
            unresolved.append(decision.row_id)
            log.append(
                RepairLogEntry(
                    row_id=decision.row_id,
                    action=decision.action.value,
                    source=decision.source,
                    confidence=round(decision.confidence, 3),
                    reason_code=decision.reason_code,
                    before=list(before),
                    after=None,
                    applied=False,
                )
            )
        return table, log, sorted(set(unresolved))

    def _dedupe_decisions(self, decisions: list[RepairDecision]) -> list[RepairDecision]:
        deduped: dict[int, RepairDecision] = {}
        for decision in decisions:
            old = deduped.get(decision.row_id)
            if old is None or self._decision_rank(decision) > self._decision_rank(old):
                deduped[decision.row_id] = decision
        return list(deduped.values())

    def _decision_rank(self, decision: RepairDecision) -> tuple[int, float]:
        destructive_structural = {
            RepairAction.REMOVE_CONTAMINATION,
        }
        if decision.action in destructive_structural:
            return (3, decision.confidence)
        if decision.action == RepairAction.NEEDS_REVIEW:
            return (1, decision.confidence)
        return (2, decision.confidence)

    def _choose_best_table_candidate(self, repaired: Table) -> tuple[Table, list[dict]]:
        candidates = {
            "A_minimal_repair": repaired,
            "B_row_merge_heavy": self._row_merge_heavy_variant(repaired),
            "C_shift_corrected": repaired,
            "D_split_cell_corrected": self._split_cell_variant(repaired),
            "E_column_merge_corrected": self._column_merge_variant(repaired),
        }
        summaries = [
            {
                "candidate": name,
                "score": self.judge.score(candidate).total,
                "row_count": candidate.row_count,
                "column_count": candidate.col_count,
            }
            for name, candidate in candidates.items()
        ]
        chosen_name = self._llm_choose_candidate_summary(summaries) if self.use_llm else None
        if chosen_name not in candidates:
            chosen_name = max(summaries, key=lambda item: item["score"])["candidate"]
        for summary in summaries:
            summary["selected"] = summary["candidate"] == chosen_name
        return candidates[chosen_name], summaries

    def _variant(self, table: Table, action: RepairAction) -> Table:
        raw_rows = table.raw_rows()
        if action == RepairAction.SHIFT_LEFT:
            return table.clone_with_raw_rows([[*row[1:], ""] for row in raw_rows])
        if action == RepairAction.SHIFT_RIGHT:
            return table.clone_with_raw_rows([["", *row[:-1]] for row in raw_rows])
        return table

    def _row_merge_heavy_variant(self, table: Table) -> Table:
        fingerprint = self.fingerprint_agent.create(table)
        roles = self.row_role_agent.classify(table, fingerprint)
        continuation_rows = {role.row_id for role in roles if role.role == RowRole.CONTINUATION_ROW}
        raw_rows = table.raw_rows()
        merged: list[list[str]] = []
        for row_id, row in enumerate(raw_rows):
            if row_id in continuation_rows and merged:
                merged[-1] = [self._join_cells(left, right) for left, right in zip(merged[-1], row)]
            else:
                merged.append(row)
        return table.clone_with_raw_rows(merged)

    def _split_cell_variant(self, table: Table) -> Table:
        raw_rows = table.raw_rows()
        changed: list[list[str]] = []
        for row in raw_rows:
            new_row = list(row)
            for col_id, value in enumerate(row[:-1]):
                if " | " in value and not row[col_id + 1].strip():
                    left, right = value.split(" | ", 1)
                    new_row[col_id] = left.strip()
                    new_row[col_id + 1] = right.strip()
                    break
            changed.append(new_row)
        return table.clone_with_raw_rows(changed)

    def _column_merge_variant(self, table: Table) -> Table:
        if table.col_count < 2:
            return table
        raw_rows = table.raw_rows()
        best_pair = None
        best_blank_ratio = 0.0
        for col_id in range(table.col_count - 1):
            blanks = sum(1 for row in raw_rows if not row[col_id].strip() or not row[col_id + 1].strip())
            ratio = blanks / max(len(raw_rows), 1)
            if ratio > best_blank_ratio:
                best_blank_ratio = ratio
                best_pair = col_id
        if best_pair is None or best_blank_ratio < 0.75:
            return table
        headers = list(table.headers)
        headers[best_pair] = f"{headers[best_pair]} {headers[best_pair + 1]}".strip()
        headers.pop(best_pair + 1)
        rows = []
        for row in raw_rows:
            merged_cell = self._join_cells(row[best_pair], row[best_pair + 1])
            rows.append([*row[:best_pair], merged_cell, *row[best_pair + 2:]])
        new_table = table.clone_with_raw_rows(rows)
        new_table.headers = headers
        return new_table

    def _llm_choose_candidate_summary(self, summaries: list[dict]) -> str | None:
        if self.llm_client is None:
            return None
        prompt = (
            "Choose the best CSV table repair candidate from summaries only. "
            "Return JSON like {\"candidate\":\"A_minimal_repair\",\"confidence\":0.0}.\n"
            f"{summaries}"
        )
        try:
            import json

            response = self.llm_client.generate(prompt, system="Prefer minimal high-scoring repairs. Return only JSON.", options={"temperature": 0})
            return str(json.loads(response).get("candidate"))
        except Exception:
            return None

    def _join_cells(self, left: str, right: str) -> str:
        if left.strip() and right.strip():
            return f"{left.strip()} {right.strip()}"
        return left if left.strip() else right

    def _same_action_candidate(self, candidates, action):
        return next((candidate for candidate in candidates if candidate.action == action), None)

    def _auto_threshold(self) -> float:
        return {RepairMode.STRONG: 0.9, RepairMode.STRONGER: 0.82, RepairMode.STRONGEST: 0.78}[self.mode]

    def _csv_is_tiny(self, table: Table) -> bool:
        return table.row_count * table.col_count <= 120
