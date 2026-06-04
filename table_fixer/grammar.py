from __future__ import annotations

from collections import Counter

from .models import ColumnGrammar, Table, TableFingerprint
from .type_inference import regex_family


class ColumnGrammarAgent:
    def infer(self, table: Table, fingerprint: TableFingerprint) -> list[ColumnGrammar]:
        raw_rows = table.raw_rows()
        grammars: list[ColumnGrammar] = []
        for profile in fingerprint.column_profiles:
            values = [row[profile.col_id] for row in raw_rows]
            blank_count = sum(1 for value in values if not value.strip())
            blank_ratio = blank_count / max(len(values), 1)
            patterns = Counter(pattern for value in values if (pattern := regex_family(value)))
            allowed_blank_behavior = "frequent" if blank_ratio >= 0.45 else "occasional" if blank_ratio else "rare"
            optional_likelihood = min(1.0, blank_ratio * 1.2)
            grouped_blanks = self._has_grouped_blank_behavior(values)
            grammars.append(
                ColumnGrammar(
                    col_id=profile.col_id,
                    header=profile.header,
                    dominant_type=profile.dominant_type,
                    allowed_blank_behavior=allowed_blank_behavior,
                    optional_likelihood=round(optional_likelihood, 3),
                    common_regex_patterns=tuple(pattern for pattern, _ in patterns.most_common(3)),
                    blanks_valid_under_grouped_rows=grouped_blanks,
                )
            )
        return grammars

    def _has_grouped_blank_behavior(self, values: list[str]) -> bool:
        nonblank_seen = False
        blank_after_nonblank = 0
        for value in values:
            if value.strip():
                nonblank_seen = True
            elif nonblank_seen:
                blank_after_nonblank += 1
        return blank_after_nonblank >= 2
