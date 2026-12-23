"""Regression tests for OCR image/coordinate alignment without loading a model."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.ocr import paddle_ocr
from src.ocr.paddle_ocr import PaddleOCREngine


class TestPaddleOCRCoordinates(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.artifacts = self.root / "artifacts"
        self.source = self.root / "original.png"
        Image.new("RGB", (20, 40), (10, 20, 30)).save(self.source)
        self.original_bytes = self.source.read_bytes()
        self.engine = PaddleOCREngine.__new__(PaddleOCREngine)
        self.engine.model = Mock()
        patcher = patch.object(paddle_ocr, "ARTIFACTS_ROOT", self.artifacts)
        patcher.start()
        self.addCleanup(patcher.stop)

    def raw_result(self, processed=None, preprocessing=True):
        return {
            "doc_preprocessor_res": {"output_img": processed},
            "model_settings": {"use_doc_preprocessor": preprocessing},
            "rec_texts": ["11.00"],
            "rec_scores": [0.95],
            "rec_polys": [[(2, 3), (9, 3), (9, 7), (2, 7)]],
        }

    def test_returns_exact_processed_canvas_and_coordinates(self):
        processed = np.full((12, 32, 3), (7, 20, 240), dtype=np.uint8)
        self.engine.model.predict.return_value = [self.raw_result(processed)]
        result = self.engine.predict(self.source)

        self.engine.model.predict.assert_called_once_with(str(self.source))
        self.assertEqual((result.image_width, result.image_height), (32, 12))
        self.assertTrue(Path(result.image_path).is_relative_to(self.artifacts))
        self.assertEqual(result.regions[0].bbox, (2.0, 3.0, 9.0, 7.0))
        self.assertEqual(result.regions[0].region_id, 0)

        with Image.open(result.image_path) as image:
            self.assertEqual(image.size, (32, 12))
            self.assertEqual(image.getpixel((0, 0)), (240, 20, 7))
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_explicit_output_and_evaluation_region_ids(self):
        processed = np.zeros((12, 32, 3), dtype=np.uint8)
        self.engine.model.predict.return_value = [self.raw_result(processed)]
        destination = self.artifacts / "ocr_run" / "1" / "1_processed.png"
        result = self.engine.predict(
            self.source, processed_image_path=destination, region_id_start=1
        )
        self.assertEqual(Path(result.image_path), destination)
        self.assertEqual(result.regions[0].region_id, 1)
        self.assertTrue(destination.is_file())

    def test_missing_preprocessed_image_is_an_error_if_enabled(self):
        self.engine.model.predict.return_value = [self.raw_result()]
        with self.assertRaisesRegex(ValueError, "Missing document preprocessor"):
            self.engine.predict(self.source)

    def test_without_document_preprocessing(self):
        self.engine.model.predict.return_value = [
            self.raw_result(preprocessing=False)
        ]
        # Mock the decoder as well, so tests do not need OpenCV installed.
        decoder = Mock()
        decoder.imread.return_value = np.full((40, 20, 3), (30, 20, 10), dtype=np.uint8)
        with patch.dict(sys.modules, {"cv2": decoder}):
            result = self.engine.predict(self.source)
        decoder.imread.assert_called_once_with(str(self.source))
        self.assertEqual((result.image_width, result.image_height), (20, 40))
        with Image.open(result.image_path) as image:
            self.assertEqual(image.getpixel((0, 0)), (10, 20, 30))

    def test_default_output_does_not_overwrite_previous_prediction(self):
        processed = np.zeros((12, 32, 3), dtype=np.uint8)
        self.engine.model.predict.return_value = [self.raw_result(processed)]
        first = self.engine.predict(self.source)
        second = self.engine.predict(self.source)
        self.assertNotEqual(first.image_path, second.image_path)
        self.assertTrue(Path(first.image_path).is_file())
        self.assertTrue(Path(second.image_path).is_file())

    def test_multiple_results_are_rejected(self):
        self.engine.model.predict.return_value = [self.raw_result(), self.raw_result()]
        with self.assertRaisesRegex(ValueError, "Expected one OCR result"):
            self.engine.predict(self.source)

    def test_output_outside_artifacts_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "inside artifacts"):
            self.engine.predict(self.source, processed_image_path=self.source)
        self.engine.model.predict.assert_not_called()
        self.assertEqual(self.source.read_bytes(), self.original_bytes)

    def test_input_inside_artifacts_cannot_be_overwritten(self):
        path = self.artifacts / "source.png"
        path.parent.mkdir(parents=True)
        path.write_bytes(self.original_bytes)
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            self.engine.predict(path, processed_image_path=path)
        self.engine.model.predict.assert_not_called()
        self.assertEqual(path.read_bytes(), self.original_bytes)


if __name__ == "__main__":
    unittest.main()
