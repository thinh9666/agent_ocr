from src.agent.state import ReceiptState


def build_correction_context(state: ReceiptState) -> dict:
    result = state["result"]

    nodes = {
        node["region_id"]: node
        for node in result["closedset"]["nodes"]
    }

    regions = []

    for region in result["regions"]:
        node = nodes.get(region["region_id"], {})

        regions.append({
            "region_id": region["region_id"],
            "text": region["text"],
            "bbox": region["bbox"],
            "label_id": node.get("label_id"),
        })

    validations = {}

    if "count_result" in state:
        validations["count"] = state["count_result"]

    if "consistency_result" in state:
        validations["monetary"] = state["consistency_result"]

    return {
        "sample_id": result["sample_id"],
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "regions": regions,
        "validations": validations,
    }