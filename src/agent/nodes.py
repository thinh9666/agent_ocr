from src.agent.state import ReceiptState


def count_validation_node(state: ReceiptState) -> dict:
    nodes = state["result"]["closedset"]["nodes"]

    label_11_ids = [
        node["region_id"]
        for node in nodes
        if node["label_id"] == 11
    ]

    label_15_ids = [
        node["region_id"]
        for node in nodes
        if node["label_id"] == 15
    ]

    count_11 = len(label_11_ids)
    count_15 = len(label_15_ids)

    return {
        "count_result": {
            "count_11": count_11,
            "count_15": count_15,
            "label_11_ids": label_11_ids,
            "label_15_ids": label_15_ids,
            "difference": count_11 - count_15,
            "mismatch": count_11 != count_15,
        }
    }
