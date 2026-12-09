from abc import ABC, abstractmethod
from pathlib import Path

from src.schemas.ocr_result import OCRResult


class BaseOCR(ABC):

    @abstractmethod
    def predict(self, image_path: str | Path) -> OCRResult:
        raise NotImplementedError