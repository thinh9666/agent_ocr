import json
from collections import Counter
from pathlib import Path

__all__ = ["validate_count"]

KIE_UNWARP_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "kie_unwarp"

ITEM, QUANTITY, PRICE = 11, 13, 15


def validate_count(sample_ids: list[int]) -> list[int]:
    """Return sample IDs that pass count validation."""
    passed_ids = []

    for sample_id in sample_ids:
        path = KIE_UNWARP_ROOT / str(sample_id) / "result.json"
        result = json.loads(path.read_text(encoding="utf-8-sig"))

        nodes = result["closedset"]["nodes"]
        counts = Counter(node["label_id"] for node in nodes)

        n = counts[ITEM]

        if n == counts[PRICE] and counts[QUANTITY] in (0, n):
            passed_ids.append(sample_id)

    return passed_ids