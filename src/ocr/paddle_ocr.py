from pathlib import Path
from time import perf_counter
from uuid import uuid4

from PIL import Image

from src.ocr.base import BaseOCR
from src.schemas.ocr_result import OCRRegion, OCRResult


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_ROOT = REPO_ROOT / "artifacts"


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
        from paddleocr import PaddleOCR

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

    def predict(
        self,
        image_path: str | Path,
        *,
        processed_image_path: str | Path | None = None,
        region_id_start: int = 0,
    ) -> OCRResult:
        """Return OCR regions and the exact image used for their coordinates."""
        image_path = (REPO_ROOT / image_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if processed_image_path is None:
            output_path = ARTIFACTS_ROOT / "ocr" / uuid4().hex / "preprocessed.png"
        else:
            output_path = REPO_ROOT / processed_image_path
        output_path = output_path.resolve()

        if not output_path.is_relative_to(ARTIFACTS_ROOT.resolve()):
            raise ValueError("Processed image must be saved inside artifacts/.")
        if output_path.suffix.lower() != ".png":
            raise ValueError("Processed image must use the lossless PNG format.")
        if output_path == image_path:
            raise ValueError("Processed image must not overwrite the input image.")

        start = perf_counter()
        results = list(self.model.predict(str(image_path)))
        elapsed_time = perf_counter() - start

        if len(results) != 1:
            raise ValueError(f"Expected one OCR result, got {len(results)}.")
        raw = results[0]

        # The detected polygons refer to the document-preprocessed canvas.
        preprocessor = raw.get("doc_preprocessor_res") or {}
        processed = preprocessor.get("output_img")
        if processed is None:
            if raw["model_settings"]["use_doc_preprocessor"]:
                raise ValueError("Missing document preprocessor output.")
            import cv2

            processed = cv2.imread(str(image_path))
            if processed is None:
                raise ValueError(f"Cannot read image: {image_path}")

        if processed.ndim != 3 or processed.shape[2] != 3:
            raise ValueError(f"Expected a BGR image, got shape {processed.shape}.")
        processed_image = Image.fromarray(processed[:, :, ::-1].copy()).convert("RGB")

        regions = [
            OCRRegion(
                region_id=region_id,
                text=text,
                polygon=[(float(x), float(y)) for x, y in polygon],
                confidence=float(score),
            )
            for region_id, (text, score, polygon) in enumerate(
                zip(raw["rec_texts"], raw["rec_scores"], raw["rec_polys"], strict=True),
                start=region_id_start,
            )
        ]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(f".{uuid4().hex}.tmp.png")
        try:
            processed_image.save(temporary_path)
            temporary_path.replace(output_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        return OCRResult(
            image_path=str(output_path),
            image_width=processed_image.width,
            image_height=processed_image.height,
            regions=regions,
            elapsed_time=elapsed_time,
        )
