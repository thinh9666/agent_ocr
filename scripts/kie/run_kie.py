"""Run both SDMGR models on cached OCR results and save combined artifacts."""
import argparse
import json
import sys
from math import atan2, cos, sin, pi
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.kie.sdmgr import SDMGREngine
from src.schemas.ocr_result import OCRRegion, OCRResult
from src.schemas.kie_result import KIEResult

OCR_ROOT = REPO_ROOT / 'artifacts' / 'ocr_run'
OUTPUT_ROOT = REPO_ROOT / 'artifacts' / 'kie'
PALETTE = ('#2563eb', '#dc2626', '#059669', '#9333ea', '#b45309',
           '#0891b2', '#be185d', '#4d7c0f')


def load_ocr(directory: Path) -> tuple[dict, OCRResult]:
    '''
        take in Path
        return:
            json of artifacts/ocr_run/2/ocr_run.json
            OCRResult
    '''
    #Path("artifacts/ocr_run/2")
    sample_id = int(directory.name) # sample_id = 2
    payload = json.loads((directory / 'ocr_run.json').read_text(encoding='utf-8'))
    if payload['sample_id'] != sample_id:
        raise ValueError('OCR sample ID does not match its directory')
    image_path = directory / f'{sample_id}_processed.png'
    #artifacts/ocr_run/ 2 / "2_processed.png"
    with Image.open(image_path) as image:
        width, height = image.size
    if (width, height) != (payload['processed_image_width'],
                           payload['processed_image_height']):
        raise ValueError('Processed image dimensions do not match OCR metadata')
    regions = [OCRRegion(region_id=r['region_id'], text=r['text'],
                         polygon=[tuple(p) for p in r['polygon']],
                         confidence=r['confidence']) for r in payload['regions']]
    #list of OCRRegion
    if len(regions) != payload['num_regions']:
        raise ValueError('OCR region count mismatch')
    return payload, OCRResult(image_path=str(image_path), image_width=width,
                              image_height=height, regions=regions,
                              elapsed_time=payload['elapsed_time'])


def visualize(ocr: OCRResult, closed: KIEResult, opened: KIEResult) -> Image.Image:
    with Image.open(ocr.image_path) as source:
        image = source.convert('RGB')
    regions = {r.region_id: r for r in ocr.regions}
    nodes = {n.region_id: n for n in closed.nodes}
    font_size = max(10, min(18, image.width // 60))
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', font_size)
    except OSError:
        font = ImageFont.load_default()
    probe = ImageDraw.Draw(image)
    labels = {n.region_id: f'[{n.region_id}] {n.label_name} {n.confidence:.2f}'
              for n in closed.nodes}
    # Put labels in a left gutter, linked to their boxes, to preserve receipt text.
    label_width = max((probe.textbbox((0, 0), s, font=font)[2] for s in labels.values()), default=0)
    gutter = max(70, label_width + 35)
    row_height = font_size + 10
    positions = {}
    next_y = 6
    for r in sorted(ocr.regions, key=lambda r: (r.center[1], r.center[0])):
        y = max(next_y, int(r.center[1] - row_height / 2))
        positions[r.region_id] = y
        next_y = y + row_height
    canvas = Image.new('RGB', (gutter + image.width, max(image.height, next_y + 6)), 'white')
    canvas.paste(image, (gutter, 0))
    draw = ImageDraw.Draw(canvas)
    width = max(2, image.width // 450)
    for edge in opened.edges:
        sx, sy = regions[edge.source_id].center
        tx, ty = regions[edge.target_id].center
        sx += gutter
        tx += gutter
        if (sx, sy) == (tx, ty):
            continue
        color = '#e67e22'
        draw.line((sx, sy, tx, ty), fill=color, width=width)
        angle = atan2(ty - sy, tx - sx)
        length = max(8, width * 4)
        draw.polygon([(tx, ty)] + [(tx - length * cos(angle + offset),
                     ty - length * sin(angle + offset)) for offset in (-pi/6, pi/6)], fill=color)
    for r in ocr.regions:
        n = nodes[r.region_id]
        color = '#64748b' if n.label_id == 0 else PALETTE[(n.label_id - 1) % len(PALETTE)]
        x1, y1, x2, y2 = r.bbox
        draw.rectangle((x1 + gutter, y1, x2 + gutter, y2), outline=color, width=width)
        y = positions[r.region_id]
        label = labels[r.region_id]
        right = draw.textbbox((6, y), label, font=font)[2]
        draw.line((right + 5, y + row_height/2, gutter - 4, y + row_height/2,
                   x1 + gutter, (y1+y2)/2), fill=color, width=1)
        draw.text((6, y), label, font=font, fill=color)
    return canvas


def save_sample(directory: Path , closed_engine: SDMGREngine, open_engine: SDMGREngine) -> None:
    #directory: Path("artifacts/ocr_run/2")
    payload, ocr = load_ocr(directory)
    #payload: json of artifacts/ocr_run/2/ocr_run.json
    #OCRResult


    sample_id = payload['sample_id']
    output = OUTPUT_ROOT / str(sample_id)
    #REPO_ROOT / 'artifacts' / 'kie' / 2

    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'result.json'
    #    #REPO_ROOT / 'artifacts' / 'kie' / 2 / 'result.json'

    marker.unlink(missing_ok=True) #delete file

    closed = closed_engine.predict(ocr)
    opened = open_engine.predict(ocr)
    image = visualize(ocr, closed, opened)
    image.save(output / 'visualization.tmp.png')
    (output / 'visualization.tmp.png').replace(output / 'visualization.png')
    record = {
        'sample_id': sample_id,
        'split': payload['split'],
        'file_name': payload['file_name'],
        'processed_image_path': Path(ocr.image_path).relative_to(REPO_ROOT).as_posix(),
        'image_width': ocr.image_width,
        'image_height': ocr.image_height,
        'polygon_coordinate_space': 'OCR preprocessed image',
        'regions': [dict(region_id=r.region_id, text=r.text, polygon=r.polygon,
                         bbox=r.bbox, confidence=r.confidence) for r in ocr.regions],
        'closedset': {**closed.to_dict(), 'model': closed_engine.config_path},
        'openset': {**opened.to_dict(), 'model': open_engine.config_path},
    }
    temp = output / 'result.tmp.json'
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(marker)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--sample-id', type=int, nargs='+')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.sample_id and any(i < 1 for i in args.sample_id):
        parser.error('--sample-id must be positive')
    if not OCR_ROOT.is_dir():
        parser.error(f'OCR artifacts not found: {OCR_ROOT}')
    if args.sample_id:
        directories = [OCR_ROOT / str(i) for i in dict.fromkeys(args.sample_id)]
    #OCR_ROOT = REPO_ROOT / 'artifacts' / 'ocr_run'

    else:
        directories = sorted((p for p in OCR_ROOT.iterdir() if p.is_dir() and
                              p.name.isascii() and p.name.isdigit() and int(p.name) > 0
                              and str(int(p.name)) == p.name), key=lambda p: int(p.name))
        '''
        [
            Path("OCR_ROOT/artifacts/ocr_run/1"),
            Path("artifacts/ocr_run/2"),
            Path("artifacts/ocr_run/3"),
            Path("artifacts/ocr_run/10")
        ]
        '''
    directories = directories[:args.limit]
    if not directories:
        parser.error('No numbered OCR artifact folders found')
    engines = None
    failed = 0
    for directory in directories:
        output = OUTPUT_ROOT / directory.name
        ## Path("artifacts/kie/1")
        if not args.overwrite and all((output / name).is_file() for name in ('result.json', 'visualization.png')):
            print(f'[{directory.name}] Skipped (use --overwrite to rerun)', flush=True)
            continue
        try:
            if engines is None:
                engines = (SDMGREngine(device=args.device, mode='closedset', save_artifacts=False),
                           SDMGREngine(device=args.device, mode='openset', save_artifacts=False))
            save_sample(directory, *engines)
            #Path("artifacts/ocr_run/2")
            print(f'[{directory.name}] Saved {output}', flush=True)
        except Exception as exc:
            failed += 1
            print(f'[{directory.name}] {type(exc).__name__}: {exc}', file=sys.stderr)
            if engines is None:
                break
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
