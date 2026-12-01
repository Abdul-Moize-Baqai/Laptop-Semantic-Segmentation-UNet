"""Append newly labelled COCO laptop images to an existing prepared dataset."""
import argparse
import hashlib
import json
import math
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def digest(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def read_rgb(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='?', help='Folder containing the new COCO JSON and images')
    parser.add_argument('--labels', type=Path, help='New COCO JSON only; relative to source or an absolute path')
    parser.add_argument('--images', type=Path, help='Optional separate image folder')
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('data_expanded'))
    args = parser.parse_args()
    source = args.source or Path(input('Path to the folder with the new JSON: ').strip().strip('"'))
    source, base, output = source.resolve(), args.data.resolve(), args.output.resolve()
    if not source.is_dir():
        parser.error(f'Folder not found: {source}')
    if not (base / 'annotations.json').is_file():
        parser.error(f'Original prepared dataset not found: {base}')
    if output.exists() or base in output.parents or output in base.parents:
        parser.error(f'Choose a new output folder outside the original dataset: {output}')
    if args.labels:
        labels = args.labels if args.labels.is_absolute() else source / args.labels
    else:
        candidates = [p for p in source.glob('*.json') if p.stem.lower() not in {'set1', 'set2', 'set3', 'annotations', 'dataset_report', 'configuration', 'splits'}]
        if len(candidates) != 1:
            parser.error('Could not identify one new annotation file. Use --labels "new_filename.json". Found: ' + ', '.join(p.name for p in candidates))
        labels = candidates[0]
    coco = json.loads(labels.read_text(encoding='utf-8-sig'))
    for key in ('images', 'annotations', 'categories'):
        if key not in coco:
            parser.error(f'{labels.name} is not a COCO annotation file (missing {key}).')
    categories = {c['id'] for c in coco['categories'] if c['name'].strip().lower() == 'laptop'}
    if not categories:
        parser.error('No laptop category in the new COCO file.')
    annotations = defaultdict(list)
    for ann in coco['annotations']:
        if ann['category_id'] in categories:
            annotations[ann['image_id']].append(ann)
    records = json.loads((base / 'annotations.json').read_text(encoding='utf-8'))
    seen = {}
    for r in records:
        if not (base / r['mask']).is_file():
            parser.error(f'Missing original mask: {r["mask"]}')
        seen[digest(read_rgb(base / r['image']))] = r['image']
    image_root = (args.images or source).resolve()
    if not image_root.is_dir():
        parser.error(f'Image folder not found: {image_root}')
    index = defaultdict(list)
    for p in image_root.rglob('*'):
        if p.is_file() and p.suffix.lower() in EXTENSIONS and base not in p.parents:
            index[p.name.casefold()].append(p)
    pending, duplicates, errors = [], [], []
    image_ids = set()
    for item in sorted(coco['images'], key=lambda im: im['id']):
        name = str(item['file_name']).replace('\\', '/')
        try:
            if item['id'] in image_ids:
                raise ValueError('duplicate image ID in COCO JSON')
            image_ids.add(item['id'])
            size = (item['width'], item['height'])
            direct = image_root / name
            if direct.is_file() and direct.resolve().is_relative_to(image_root) and base not in direct.resolve().parents:
                paths = [direct]
            else:
                paths = index[Path(name).name.casefold()]
            matches = []
            for path in paths:
                image = read_rgb(path)
                if image.size == size:
                    matches.append((path, image))
            if not matches:
                raise ValueError(f'no image matching filename and dimensions {size}')
            if len({digest(im) for _, im in matches}) > 1:
                raise ValueError('ambiguous filename: multiple different images match; use --images to select a narrower folder')
            path, image = matches[0]
            anns = annotations[item['id']]
            if not anns:
                raise ValueError('missing laptop polygon annotations')
            mask = Image.new('L', image.size, 0)
            draw = ImageDraw.Draw(mask)
            for ann in anns:
                polygons = ann.get('segmentation')
                if not isinstance(polygons, list) or not polygons:
                    raise ValueError('polygon segmentation required; bounding boxes and RLE are not supported')
                for polygon in polygons:
                    if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in polygon):
                        raise ValueError('invalid polygon coordinates')
                    draw.polygon(list(zip(polygon[::2], polygon[1::2])), fill=255)
            if not mask.getbbox():
                raise ValueError('empty mask')
            key = digest(image)
            if key in seen:
                duplicates.append({'excluded': name, 'retained': seen[key]})
                continue
            stem = f'set4_{int(item["id"]):03d}'
            image_path = f'images/{stem}{path.suffix.lower()}'
            mask_path = f'masks/{stem}.png'
            if (base / image_path).exists() or (base / mask_path).exists():
                raise ValueError('generated filename already exists in the original data')
            record = {'image': image_path, 'mask': mask_path, 'source': name, 'set': 'set4', 'annotation_count': len(anns), 'width': image.width, 'height': image.height}
            pending.append((record, path, mask))
            seen[key] = image_path
        except (ValueError, OSError, KeyError, TypeError) as exc:
            errors.append(f'{name}: {exc}')
    if errors:
        print('\nDataset not changed. Resolve these errors:')
        for error in errors:
            print(' -', error)
        raise SystemExit(1)
    if not pending:
        raise SystemExit('No new unique labelled images found. Original dataset unchanged.')
    report = {'original_images': len(records), 'new_annotated_images': len(coco['images']), 'new_unique_images': len(pending), 'retained_images': len(records) + len(pending), 'exact_duplicates': duplicates, 'new_annotation_file': labels.name}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='expand_', dir=output.parent) as temp:
        staging = Path(temp) / 'dataset'
        shutil.copytree(base, staging)
        for record, path, mask in pending:
            shutil.copy2(path, staging / record['image'])
            mask.save(staging / record['mask'])
            records.append(record)
        (staging / 'source_annotations').mkdir(exist_ok=True)
        shutil.copy2(labels, staging / 'source_annotations' / 'set4.json')
        (staging / 'annotations.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
        (staging / 'expansion_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        old_report = staging / 'dataset_report.json'
        if old_report.exists():
            old_report.rename(staging / 'original_dataset_report.json')
        staging.rename(output)
    print(json.dumps(report, indent=2))
    print(f'Expanded dataset saved to: {output}')


if __name__ == '__main__':
    main()
