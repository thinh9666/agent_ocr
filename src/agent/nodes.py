from src.agent.state import ReceiptState
from src.ocr.base import BaseOCR
from src.kie.base import BaseKIEEngine
from src.monetary.consistency import analyze_consistency


class ReceiptNodes:

    def __init__(
        self,
        ocr_engine: BaseOCR,
        kie_engine: BaseKIEEngine,
    ):
        self.ocr_engine = ocr_engine
        self.kie_engine = kie_engine

    def ocr_node(self, state: ReceiptState) -> dict:
        ocr_result = self.ocr_engine.predict(
            state["image_path"]
        )

        return {"ocr_result": ocr_result}

    def kie_node(self, state: ReceiptState) -> dict:
        kie_result = self.kie_engine.predict(
            state["ocr_result"]
        )

        return {"kie_result": kie_result}

    def validation_node(self, state: ReceiptState) -> dict:
        result = {
            "sample_id": state.get("sample_id"),
            "regions": state["ocr_result"].to_dict()["regions"],
            "closedset": state["kie_result"].to_dict(),
        }

        consistency_result = analyze_consistency(result)

        return {"consistency_result": consistency_result}