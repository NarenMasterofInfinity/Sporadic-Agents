from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ollama_client import OllamaClientError, OllamaLLMClient

from .models import RepairAction, RepairCandidate, RepairDecision, RowClassification, Table, TableFingerprint


@dataclass
class LLMResolver:
    client: OllamaLLMClient

    def resolve(
        self,
        table: Table,
        fingerprint: TableFingerprint,
        grammars: list,
        roles: list[RowClassification],
        row_id: int,
        candidates: list[RepairCandidate],
    ) -> RepairDecision:
        prompt = json.dumps(
            self._build_context(table, fingerprint, grammars, roles, row_id, candidates),
            indent=2,
        )
        system = (
            "You resolve CSV table repair candidates. Return only JSON matching "
            '{"decision":"...","confidence":0.0,"reason_code":"..."}. '
            "Prefer needs_review over risky data changes."
        )
        try:
            response = self.client.generate(prompt, system=system, options={"temperature": 0})
            payload = self._parse_json(response)
            action = RepairAction(payload.get("decision", RepairAction.NEEDS_REVIEW.value))
            confidence = float(payload.get("confidence", 0.0))
            reason = str(payload.get("reason_code", "llm_response"))
        except (OllamaClientError, ValueError, KeyError, TypeError):
            action = RepairAction.NEEDS_REVIEW
            confidence = 0.0
            reason = "llm_unavailable_or_invalid"
        chosen = next((candidate for candidate in candidates if candidate.action == action), None)
        return RepairDecision(action=action, row_id=row_id, confidence=confidence, reason_code=reason, candidate=chosen, source="llm")

    def _build_context(
        self,
        table: Table,
        fingerprint: TableFingerprint,
        grammars: list,
        roles: list[RowClassification],
        row_id: int,
        candidates: list[RepairCandidate],
    ) -> dict[str, Any]:
        sig_by_row = {signature.row_id: signature for signature in fingerprint.row_signatures}
        role_by_row = {role.row_id: role for role in roles}
        neighbor_ids = [index for index in range(max(0, row_id - 2), min(table.row_count, row_id + 3)) if index != row_id]
        return {
            "headers": table.headers,
            "column_grammar_summary": [
                {
                    "col_id": grammar.col_id,
                    "header": grammar.header,
                    "dominant_type": grammar.dominant_type,
                    "blank_behavior": grammar.allowed_blank_behavior,
                    "optional_likelihood": grammar.optional_likelihood,
                    "patterns": list(grammar.common_regex_patterns),
                    "grouped_blanks_valid": grammar.blanks_valid_under_grouped_rows,
                }
                for grammar in grammars
            ],
            "problem_row": {"row_id": row_id, "raw_cells": table.raw_rows()[row_id], "role": role_by_row[row_id].role.value},
            "neighbor_signatures": [
                {
                    "row_id": neighbor_id,
                    "filled_columns": list(sig_by_row[neighbor_id].filled_columns),
                    "cell_types": list(sig_by_row[neighbor_id].cell_types),
                    "numeric_count": sig_by_row[neighbor_id].numeric_count,
                    "text_count": sig_by_row[neighbor_id].text_count,
                    "date_count": sig_by_row[neighbor_id].date_count,
                    "keyword_flags": list(sig_by_row[neighbor_id].keyword_flags),
                }
                for neighbor_id in neighbor_ids
            ],
            "candidate_repairs": [
                {
                    "decision": candidate.action.value,
                    "score": candidate.score,
                    "confidence": candidate.confidence,
                    "reason": candidate.reason,
                    "after_row": list(candidate.after_row) if candidate.after_row else None,
                }
                for candidate in candidates
            ],
        }

    def _parse_json(self, response: str) -> dict[str, Any]:
        text = response.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.I | re.M).strip()
        return json.loads(text)
