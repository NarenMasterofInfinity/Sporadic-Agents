from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List


class RepairEditError(RuntimeError):
    """Raised when repair edits cannot be parsed or applied."""


@dataclass
class RepairEdit:
    action: str
    target: str
    replacement: str


def parse_repair_response(raw: str) -> List[RepairEdit]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RepairEditError(f"Repair response is not valid JSON: {exc}") from exc

    edits_raw = payload.get("edits")
    if not isinstance(edits_raw, list) or not edits_raw:
        raise RepairEditError("Repair response must contain a non-empty `edits` list.")

    edits: List[RepairEdit] = []
    for item in edits_raw:
        if not isinstance(item, dict):
            raise RepairEditError("Each repair edit must be a JSON object.")
        action = item.get("action")
        target = item.get("target")
        replacement = item.get("replacement")
        if action != "replace":
            raise RepairEditError("Only `replace` edits are supported.")
        if not isinstance(target, str) or not isinstance(replacement, str):
            raise RepairEditError("Repair edit fields must be strings.")
        edits.append(RepairEdit(action=action, target=target, replacement=replacement))
    return edits


def apply_repair_edits(source: str, edits: List[RepairEdit]) -> str:
    updated = source
    for index, edit in enumerate(edits, start=1):
        if edit.target not in updated:
            raise RepairEditError(
                f"Repair edit {index} target was not found in the current source."
            )
        updated = updated.replace(edit.target, edit.replacement, 1)
    return updated
