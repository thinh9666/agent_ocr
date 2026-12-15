import json
from math import atan2, cos, sin, pi
from pathlib import Path
from time import perf_counter

from src.kie.base import BaseKIEEngine
from src.schemas.kie_result import KIEEdge, KIENode, KIEResult
from src.schemas.ocr_result import OCRResult


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "kie"

MODELS = {
    "closedset": "sdmgr_unet16_60e_wildreceipt",
    "openset": "sdmgr_novisual_60e_wildreceipt_openset",
}

OPENSET_CLASSES = {0: "bg", 1: "key", 2: "value", 3: "other"}


class SDMGREngine(BaseKIEEngine):
    def __init__(
        self,
        config_path: str | None = None,
        checkpoint_path: str | None = None,
        device: str = "cpu",
        *,
        mode: str = "closedset",
        save_artifacts: bool = True,
    ):
        if mode not in MODELS:
            raise ValueError(f"Unknown mode: {mode}. Choose from {tuple(MODELS)}")

        from mmocr.apis import KIEInferencer
        from mmocr.datasets import WildReceiptDataset

        self.mode = mode
        self.device = device
        self.config_path = config_path or MODELS[mode]
        self.checkpoint_path = checkpoint_path
        self.save_artifacts = save_artifacts

        # Model aliases are not paths. Resolve only explicit local configs.
        if self.config_path.endswith(".py"):
            self.config_path = str(self._resolve_path(self.config_path))
            if checkpoint_path is None:
                raise ValueError("A local config requires an explicit checkpoint.")
        if checkpoint_path and "://" not in checkpoint_path:
            self.checkpoint_path = str(self._resolve_path(checkpoint_path))

        self.inferencer = KIEInferencer(
            model=self.config_path,
            weights=self.checkpoint_path,
            device=device,
        )

        # The official open-set config uses four classes. MMOCR 1.0.1
        # can fall back to the closed-set metadata in its visualizer.
        # Use the official mode-specific mapping instead.
        self.class_names = (
            OPENSET_CLASSES.copy()
            if mode == "openset"
            else {
                int(item["id"]): item["name"]
                for item in WildReceiptDataset.METAINFO["category"]
            }
        )

        head_cfg = self.inferencer.cfg.model.kie_head
        if head_cfg.num_classes != len(self.class_names):
            raise ValueError("Checkpoint/config does not match the selected mode.")

    @staticmethod
    def _resolve_path(path: str) -> Path:
        path = Path(path).expanduser()
        return (path if path.is_absolute() else REPO_ROOT / path).resolve()

    def _prepare_input(self, ocr_result: OCRResult) -> dict:
        instances = []
        seen_ids = set()

        for region in ocr_result.regions:
            if region.region_id in seen_ids:
                raise ValueError(f"Duplicate region_id: {region.region_id}")
            seen_ids.add(region.region_id)

            if not region.polygon:
                raise ValueError(f"Empty polygon: {region.region_id}")
            x1, y1, x2, y2 = region.bbox
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid bbox: {region.region_id}")

            instances.append({
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "text": region.text,
            })

        return {
            "img": str(self._resolve_path(ocr_result.image_path)),
            "instances": instances,
        }

    def _parse_nodes(self, prediction: dict, ocr_result: OCRResult) -> list[KIENode]:
        labels = prediction["labels"]
        scores = prediction["scores"]
        if len(labels) != ocr_result.num_regions or len(scores) != len(labels):
            raise ValueError("Node predictions do not match OCR regions.")

        return [
            KIENode(
                region_id=region.region_id,
                label_id=int(label),
                label_name=self.class_names[int(label)],
                confidence=float(score),
            )
            for region, label, score in zip(
                ocr_result.regions, labels, scores, strict=True
            )
        ]

    def _parse_edges(self, prediction: dict, ocr_result: OCRResult) -> list[KIEEdge]:
        # Closed-set edges are not semantic key-to-value relations.
        if self.mode != "openset":
            return []

        labels = prediction["edge_labels"]
        scores = prediction["edge_scores"]
        n = ocr_result.num_regions
        if any(len(matrix) != n or any(len(row) != n for row in matrix)
               for matrix in (labels, scores)):
            raise ValueError("Edge predictions do not match OCR regions.")

        return [
            KIEEdge(
                source_id=source.region_id,
                target_id=target.region_id,
                label_id=1,
                confidence=float(scores[i][j]),
            )
            for i, source in enumerate(ocr_result.regions)
            for j, target in enumerate(ocr_result.regions)
            if i != j and int(labels[i][j]) == 1
        ]

    def predict(
        self, ocr_result: OCRResult, *, sample_id: int | None = None
    #* means all the following parameter has to be clearly named
    ) -> KIEResult:
        if self.save_artifacts:
            self._validate_sample_id(sample_id)

        start = perf_counter()
        image_path = self._resolve_path(ocr_result.image_path)
        #"data/wildreceipt/image_files/image_1/123/abc.jpg"

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        result = KIEResult(image_path=ocr_result.image_path)

        if ocr_result.regions:
            prediction = self.inferencer(
                self._prepare_input(ocr_result),
                return_vis=False,
                progress_bar=False,
            )["predictions"][0]
            #if return_vis= True, there will exist ["visualization
            # [0] because we only input 1 image
            result.nodes = self._parse_nodes(prediction, ocr_result)
            result.edges = self._parse_edges(prediction, ocr_result)
            #list of KIENode
            #list of KIEEdge

        result.elapsed_time = perf_counter() - start

        if self.save_artifacts:
            self.visualize(ocr_result, result, sample_id=sample_id)

        return result
        #KIEResult

    @staticmethod
    def _validate_sample_id(sample_id: int | None) -> int:
        if type(sample_id) is not int or sample_id < 1:
            raise ValueError("Provide the positive sample_id from ocr_run.json.")
        return sample_id

    def visualize(
        self, ocr_result: OCRResult, result: KIEResult, *, sample_id: int | None = None
    ) -> Path:
        """Save numbered artifacts using the original OCR run's sample ID."""
        from PIL import Image, ImageDraw, ImageFont

        sample_id = self._validate_sample_id(sample_id)
        #make sure id is int

        image_path = self._resolve_path(ocr_result.image_path)
        #C:\AI-ENGINEER\agent_ocr\agent_ocr\artifacts\ocr_run\1\1_processed.png

        output_dir = ARTIFACTS_DIR / self.mode / str(sample_id)
        #output_dir = REPO_ROOT / "artifacts" / "kie" / "train" / 1
        output_dir.mkdir(parents=True, exist_ok=True)

        with Image.open(image_path) as source:
            image = source.convert("RGB")
        #C:\AI-ENGINEER\agent_ocr\agent_ocr\artifacts\ocr_run\1\1_processed.png

        regions = {region.region_id: region for region in ocr_result.regions}
        '''
        regions = {
            1: OCRRegion(region_id=1, text="Total", polygon=[(10, 20), (60, 20), (60, 40), (10, 40)], confidence=0.98),
            2: OCRRegion(region_id=2, text="25.00", polygon=[(100, 20), (150, 20), (150, 40), (100, 40)], confidence=0.95),
        }
        '''
        nodes = {node.region_id: node for node in result.nodes}
        '''
        {
            1: KIENode(region_id=1, label_id=2, label_name="value", confidence=0.98),
            2: KIENode(region_id=2, label_id=1, label_name="key", confidence=0.95),
            3: KIENode(region_id=3, label_id=2, label_name="value", confidence=0.92)
        }
        '''
        font_size = max(12, min(24, image.width // 45))
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except OSError:
            font = ImageFont.load_default(size=font_size)

        palette = ("#2563eb", "#dc2626", "#059669", "#9333ea",
                   "#b45309", "#0891b2", "#be185d", "#4d7c0f")

        def color(node):
            if node is None or node.label_id == 0:
                return "#64748b"
            return palette[(node.label_id - 1) % len(palette)]

        boxes = image.copy()
        box_draw = ImageDraw.Draw(boxes)
        width = max(2, image.width // 450)
        for region in regions.values():
            box_draw.rectangle(region.bbox, outline=color(nodes.get(region.region_id)),
                               width=width)
        boxes.save(output_dir / "boxes.png")

        # Reserve an external left gutter so long labels do not cover receipt text.
        labels = {
            node.region_id: f"[{node.region_id}] {node.label_name} {node.confidence:.2f}"
            for node in result.nodes
        }
        probe = ImageDraw.Draw(image)
        label_width = max(
            (probe.textbbox((0, 0), label, font=font)[2] for label in labels.values()),
            default=0,
        )
        gutter = max(80, label_width + 42)
        row_height = font_size + 12
        ordered = sorted(result.nodes, key=lambda n: (
            regions[n.region_id].center[1], regions[n.region_id].center[0]
        ))
        positions = {}
        next_y = 8
        for node in ordered:
            cy = int(regions[node.region_id].center[1])
            y = max(next_y, cy - row_height // 2)
            positions[node.region_id] = y
            next_y = y + row_height

        canvas = Image.new("RGB", (gutter + image.width, max(image.height, next_y + 8)),
                           "white")
        canvas.paste(image, (gutter, 0))
        draw = ImageDraw.Draw(canvas)

        # Draw directed key -> value links only for positive open-set edges.
        for edge in result.edges:
            sx, sy = regions[edge.source_id].center
            tx, ty = regions[edge.target_id].center
            sx, tx = sx + gutter, tx + gutter
            if (sx, sy) == (tx, ty):
                continue
            link_color = "#b45309"
            draw.line((sx, sy, tx, ty), fill=link_color, width=width)
            angle = atan2(ty - sy, tx - sx)
            length = max(8, width * 4)
            points = [(tx, ty)] + [
                (tx - length * cos(angle + offset),
                 ty - length * sin(angle + offset))
                for offset in (-pi / 6, pi / 6)
            ]
            draw.polygon(points, fill=link_color)

        for region in regions.values():
            x1, y1, x2, y2 = region.bbox
            node = nodes.get(region.region_id)
            stroke = color(node)
            draw.rectangle((x1 + gutter, y1, x2 + gutter, y2),
                           outline=stroke, width=width)

            if node is None:
                continue

            y = positions[node.region_id]
            cy = (y1 + y2) / 2
            label = labels[node.region_id]
            text_width = draw.textbbox((0, 0), label, font=font)[2]
            draw.line((text_width + 16, y + row_height / 2,
                       gutter - 6, y + row_height / 2,
                       x1 + gutter, cy), fill=stroke, width=1)
            draw.text((8, y), label, fill=stroke, font=font)

        canvas.save(output_dir / "visualization.png")

        # Retain original OCR geometry and model predictions for debugging.
        payload = {
            "sample_id": sample_id,
            "mode": self.mode,
            "model": self.config_path,
            **result.to_dict(),
            "boxes": [
                {
                    "region_id": region.region_id,
                    "text": region.text,
                    "polygon": region.polygon,
                    "bbox": list(region.bbox),
                    "ocr_confidence": region.confidence,
                    "label_id": nodes[region.region_id].label_id if region.region_id in nodes else None,
                    "label_name": nodes[region.region_id].label_name if region.region_id in nodes else None,
                    "kie_confidence": nodes[region.region_id].confidence if region.region_id in nodes else None,
                }
                for region in regions.values()
            ],
        }
        with (output_dir / "result.json").open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

        return output_dir
