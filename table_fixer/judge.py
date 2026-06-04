from __future__ import annotations

from collections import Counter

from .anomalies import SignatureAnomalyAgent
from .fingerprint import TableFingerprintAgent
from .grammar import ColumnGrammarAgent
from .models import RepairLogEntry, RowRole, Table, TableScore
from .row_roles import RowRoleAgent


class RepairJudge:
    def __init__(self) -> None:
        self.fingerprint_agent = TableFingerprintAgent()
        self.grammar_agent = ColumnGrammarAgent()
        self.role_agent = RowRoleAgent()
        self.anomaly_agent = SignatureAnomalyAgent()

    def score(self, table: Table) -> TableScore:
        fingerprint = self.fingerprint_agent.create(table)
        grammars = self.grammar_agent.infer(table, fingerprint)
        roles = self.role_agent.classify(table, fingerprint)
        anomalies = self.anomaly_agent.detect(table, fingerprint, grammars, roles)
        type_consistency = self._type_consistency(fingerprint)
        role_distribution = self._role_distribution_score(roles)
        anomaly_penalty = min(1.0, len(anomalies) / max(table.row_count, 1))
        totals_consistency = self._totals_consistency(table, roles)
        total = type_consistency * 0.45 + role_distribution * 0.2 + totals_consistency * 0.15 + (1 - anomaly_penalty) * 0.2
        return TableScore(round(total, 4), round(type_consistency, 4), round(role_distribution, 4), round(anomaly_penalty, 4), round(totals_consistency, 4))

    def rollback_worse_repairs(self, original: Table, repaired: Table, log: list[RepairLogEntry]) -> Table:
        current_rows = repaired.raw_rows()
        original_rows = original.raw_rows()
        baseline = self.score(original).total
        current = self.score(repaired).total
        if current >= baseline:
            return repaired
        for entry in reversed(log):
            if not entry.applied or entry.after is None:
                continue
            current_rows[entry.row_id] = original_rows[entry.row_id]
            trial = original.clone_with_raw_rows(current_rows)
            trial_score = self.score(trial).total
            if trial_score >= current:
                current = trial_score
                entry.rolled_back = True
            else:
                current_rows[entry.row_id] = entry.after
            if current >= baseline:
                break
        return original.clone_with_raw_rows(current_rows)

    def _type_consistency(self, fingerprint) -> float:
        scores: list[float] = []
        for profile in fingerprint.column_profiles:
            nonblank = sum(count for cell_type, count in profile.type_counts.items() if cell_type != "blank")
            if nonblank == 0:
                scores.append(1.0)
                continue
            scores.append(profile.type_counts.get(profile.dominant_type, 0) / nonblank)
        return sum(scores) / max(len(scores), 1)

    def _role_distribution_score(self, roles) -> float:
        counts = Counter(role.role for role in roles)
        risky = counts[RowRole.UNKNOWN] + counts[RowRole.NOISE]
        return max(0.0, 1.0 - risky / max(len(roles), 1))

    def _totals_consistency(self, table: Table, roles) -> float:
        total_rows = [role.row_id for role in roles if role.role in {RowRole.SUBTOTAL_ROW, RowRole.GRAND_TOTAL_ROW}]
        if not total_rows:
            return 1.0
        # CSV-only extraction often lacks enough semantic information for exact total validation.
        return 0.8
