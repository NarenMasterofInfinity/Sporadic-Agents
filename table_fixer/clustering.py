from __future__ import annotations

from collections import defaultdict

from .models import Anomaly, RowSignature


class ClusteredResolution:
    def group(self, anomalies: list[Anomaly], signatures: list[RowSignature]) -> list[list[Anomaly]]:
        signature_by_row = {signature.row_id: signature for signature in signatures}
        groups: dict[tuple, list[Anomaly]] = defaultdict(list)
        for anomaly in anomalies:
            signature = signature_by_row[anomaly.row_id]
            groups[(anomaly.anomaly_type.value, signature.cluster_key(), anomaly.columns)].append(anomaly)
        return list(groups.values())
