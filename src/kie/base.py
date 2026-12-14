from abc import ABC, abstractmethod

from src.schemas.ocr_result import OCRResult
from src.schemas.kie_result import KIEResult


class BaseKIEEngine(ABC):

    @abstractmethod
    def predict(self, ocr_result: OCRResult) -> KIEResult:
        raise NotImplementedError