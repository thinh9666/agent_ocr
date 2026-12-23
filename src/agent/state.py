from typing import TypedDict, NotRequired

from src.schemas.ocr_result import OCRResult
from src.schemas.kie_result import KIEResult


class ReceiptState(TypedDict):
    image_path: str
    sample_id: NotRequired[int]

    ocr_result: NotRequired[OCRResult]
    kie_result: NotRequired[KIEResult]
    consistency_result: NotRequired[dict]

    recovery_attempts: NotRequired[int]
    recovery_history: NotRequired[list[dict]]