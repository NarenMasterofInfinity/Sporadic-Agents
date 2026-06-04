from __future__ import annotations

import json
from typing import Any

from ollama_client import OllamaClientError, OllamaLLMClient

from .models import CellType, RepairAction, RepairDecision, RowClassification, RowRole, Table, TableFingerprint
from .type_inference import infer_cell_type


DELETE_REVIEW_ROLES = {
    RowRole.REPEATED_HEADER,
    RowRole.SECTION_HEADER,
    RowRole.SUBTOTAL_ROW,
    RowRole.GRAND_TOTAL_ROW,
    RowRole.FOOTNOTE,
    RowRole.NOISE,
    RowRole.UNKNOWN,
}


class DeleteCandidateAgent:
    """Proposes delete candidates from local type-pattern evidence; never applies them."""

    def decisions(
        self,
        table: Table,
        fingerprint: TableFingerprint,
        grammars: list,
        roles: list[RowClassification],
        *,
        llm_client: OllamaLLMClient | None = None,
        use_llm: bool = False,
    ) -> list[RepairDecision]:
        role_by_row = {role.row_id: role for role in roles}
        decisions: list[RepairDecision] = []

        for row_id, row in enumerate(table.raw_rows()):
            role = role_by_row[row_id]
            if not any(value.strip() for value in row):
                decisions.append(self._decision(row_id, 0.95, "empty_row_delete_candidate", "delete_candidate"))
                continue

            local_context = self._local_context(table, fingerprint, roles, row_id)
            row_fit = self._row_type_fit(row, grammars)
            neighbor_fit = self._neighbor_fit(table, grammars, row_id, role_by_row)
            role_candidate = role.role in DELETE_REVIEW_ROLES
            type_outlier = neighbor_fit >= 0.72 and row_fit <= 0.45

            if not role_candidate and not type_outlier:
                continue

            confidence = self._base_confidence(role.role, row_fit, neighbor_fit)
            reason = f"type_outlier_row_fit:{row_fit:.2f}_neighbor_fit:{neighbor_fit:.2f}_{role.role.value}"

            if use_llm and llm_client is not None:
                llm_decision = self._ask_llm(
                    llm_client=llm_client,
                    table=table,
                    grammars=grammars,
                    row_id=row_id,
                    row=row,
                    role=role,
                    row_fit=row_fit,
                    neighbor_fit=neighbor_fit,
                    local_context=local_context,
                )
                if llm_decision is None:
                    decisions.append(self._decision(row_id, confidence, reason, "delete_candidate"))
                elif llm_decision["propose_delete"]:
                    decisions.append(
                        self._decision(
                            row_id,
                            min(float(llm_decision["confidence"]), 0.82),
                            str(llm_decision["reason_code"]),
                            "delete_candidate_llm",
                        )
                    )
                continue

            decisions.append(self._decision(row_id, confidence, reason, "delete_candidate"))

        return decisions

    def _decision(self, row_id: int, confidence: float, reason: str, source: str) -> RepairDecision:
        return RepairDecision(
            RepairAction.REMOVE_CONTAMINATION,
            row_id,
            max(0.0, min(confidence, 0.95)),
            reason,
            source=source,
        )

    def _row_type_fit(self, row: list[str], grammars: list) -> float:
        scored = []
        for grammar in grammars:
            if grammar.col_id >= len(row):
                continue
            value = row[grammar.col_id]
            if not value.strip():
                continue
            expected = grammar.dominant_type
            actual = infer_cell_type(value).value
            if expected in {CellType.MIXED.value, CellType.BLANK.value}:
                continue
            if expected == CellType.TEXT.value:
                scored.append(1.0 if actual == CellType.TEXT.value else 0.45)
            else:
                scored.append(1.0 if actual == expected else 0.0)
        return sum(scored) / max(len(scored), 1)

    def _neighbor_fit(self, table: Table, grammars: list, row_id: int, role_by_row: dict[int, RowClassification]) -> float:
        fits = []
        rows = table.raw_rows()
        for neighbor_id in range(max(0, row_id - 2), min(len(rows), row_id + 3)):
            if neighbor_id == row_id:
                continue
            if role_by_row[neighbor_id].role not in {RowRole.DATA_ROW, RowRole.SPARSE_DATA_ROW}:
                continue
            fits.append(self._row_type_fit(rows[neighbor_id], grammars))
        return sum(fits) / max(len(fits), 1)

    def _base_confidence(self, role: RowRole, row_fit: float, neighbor_fit: float) -> float:
        if role == RowRole.REPEATED_HEADER:
            return 0.78
        if role == RowRole.NOISE and row_fit <= 0.1:
            return 0.82
        if role in {RowRole.SECTION_HEADER, RowRole.FOOTNOTE, RowRole.SUBTOTAL_ROW, RowRole.GRAND_TOTAL_ROW}:
            return 0.64
        if neighbor_fit >= 0.8 and row_fit <= 0.25:
            return 0.7
        return 0.58

    def _local_context(
        self,
        table: Table,
        fingerprint: TableFingerprint,
        roles: list[RowClassification],
        row_id: int,
    ) -> list[dict[str, Any]]:
        signatures = {signature.row_id: signature for signature in fingerprint.row_signatures}
        role_by_row = {role.row_id: role for role in roles}
        rows = table.raw_rows()
        context = []
        for local_id in range(max(0, row_id - 2), min(table.row_count, row_id + 3)):
            signature = signatures[local_id]
            context.append(
                {
                    "row_id": local_id,
                    "relative": local_id - row_id,
                    "role": role_by_row[local_id].role.value,
                    "cells": rows[local_id],
                    "cell_types": list(signature.cell_types),
                    "filled_columns": list(signature.filled_columns),
                }
            )
        return context

    def _ask_llm(
        self,
        *,
        llm_client: OllamaLLMClient,
        table: Table,
        grammars: list,
        row_id: int,
        row: list[str],
        role: RowClassification,
        row_fit: float,
        neighbor_fit: float,
        local_context: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        prompt = {
            "task": "Decide whether this CSV row should be proposed as a delete candidate for user confirmation.",
            "rules": [
                "Never delete automatically.",
                "Prefer preserving data if unsure.",
                "A delete proposal is reasonable for repeated headers, empty spacer rows, page notes, or rows whose types conflict with surrounding data rows.",
                "Do not infer business/domain semantics.",
            ],
            "headers": table.headers,
            "column_grammar": [
                {
                    "col_id": grammar.col_id,
                    "header": grammar.header,
                    "dominant_type": grammar.dominant_type,
                    "blank_behavior": grammar.allowed_blank_behavior,
                }
                for grammar in grammars
            ],
            "candidate": {
                "row_id": row_id,
                "role": role.role.value,
                "role_confidence": role.confidence,
                "row_fit": row_fit,
                "neighbor_fit": neighbor_fit,
                "cells": row,
            },
            "surrounding_rows": local_context,
            "response_schema": {"propose_delete": True, "confidence": 0.0, "reason_code": "short_code"},
        }
        try:
            raw = llm_client.generate(
                json.dumps(prompt, indent=2),
                system="You are a cautious CSV structural delete reviewer. Return JSON only.",
                options={"temperature": 0},
            )
            data = self._parse_json(raw)
            return {
                "propose_delete": bool(data.get("propose_delete", False)),
                "confidence": max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
                "reason_code": data.get("reason_code", "llm_delete_candidate"),
            }
        except (OllamaClientError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _parse_json(self, raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        return json.loads(text)
