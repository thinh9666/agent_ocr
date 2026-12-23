from .state import ReceiptState

class ReceiptNodes:
    def __init__(
        self,
        ocr_engine,
        kie_engine,
        consistency_checker,
    ):
        self.ocr_engine = ocr_engine
        self.kie_engine = kie_engine
        self.consistency_checker = consistency_checker

    def ocr_node(self, state: ReceiptState) -> dict:
        ocr_result = self.ocr_engine(
            state["image_path"]
        )
        return {
            "ocr_result" : ocr_result
        }

    def kie_node(self, state: ReceiptState) -> dict:
        kie_result = self.kie_engine(
            state["image_path"],
            state["ocr_result"],
        )

        return {"kie_result": kie_result}

    def validation_node(self, state: ReceiptState) -> dict:
        consistency_result = self.consistency_checker(
            state["kie_result"]
        )

        return {
            "consistency_result": consistency_result
        }
