from pathlib import Path
from time import perf_counter

from PIL import Image
from paddleocr import PaddleOCR

from src.ocr.base import BaseOCR
from src.schemas.ocr_result import OCRRegion, OCRResult


class PaddleOCREngine(BaseOCR):

    def __init__(
        self,
        device: str = "cpu",
        detection_model: str = "PP-OCRv6_medium_det",
        recognition_model: str = "PP-OCRv6_medium_rec",
        use_doc_orientation_classify: bool = True,
        use_doc_unwarping: bool = True,
        use_textline_orientation: bool = True,
    ):
        self.model = PaddleOCR(
            device=device,
            text_detection_model_name=detection_model,
            text_recognition_model_name=recognition_model,
            use_doc_orientation_classify=use_doc_orientation_classify,
            use_doc_unwarping=use_doc_unwarping,
            use_textline_orientation=use_textline_orientation,
            text_rec_score_thresh=0.0,
            enable_mkldnn=False,
        )

    def predict(self, image_path: str | Path) -> OCRResult:

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        start = perf_counter()

        results = list(self.model.predict(str(image_path)))

        elapsed_time = perf_counter() - start

        regions: list[OCRRegion] = []

        for result in results:

            texts = result["rec_texts"]
            scores = result["rec_scores"]
            polygons = result["rec_polys"]

            for text, score, polygon in zip(
                texts, scores, polygons, strict=True
            ):
                region = OCRRegion(
                    region_id=len(regions),
                    text=text,
                    polygon=[
                        (float(x), float(y))
                        for x, y in polygon
                    ],
                    confidence=float(score),
                )

                regions.append(region)

        return OCRResult(
            image_path=str(image_path),
            image_width=image_width,
            image_height=image_height,
            regions=regions,
            elapsed_time=elapsed_time,
        )