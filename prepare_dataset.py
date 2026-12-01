"""Convert COCO laptop polygons into binary masks, excluding exact duplicates."""
import argparse, hashlib, json
from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from PIL import Image, ImageDraw

def prepare(archive, output):
    records, duplicates, excluded = [], [], []
    seen = {}
    for folder in ('images', 'masks', 'source_annotations'):
        (output / folder).mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        names = set(z.namelist())
        for label_file in sorted(n for n in names if n.endswith('.json')):
            folder = PurePosixPath(label_file).parent
            dataset = folder.name
            raw = z.read(label_file)
            coco = json.loads(raw)
            (output / 'source_annotations' / f'{dataset}.json').write_bytes(raw)
            categories = {c['id'] for c in coco['categories'] if c['name'].lower() == 'laptop'}
            by_image = defaultdict(list)
            for ann in coco['annotations']:
                if ann['category_id'] in categories:
                    by_image[ann['image_id']].append(ann)
            declared = {str(folder / im['file_name']) for im in coco['images']}
            excluded.extend(sorted(n for n in names if PurePosixPath(n).parent == folder and PurePosixPath(n).suffix.lower() in {'.jpg','.jpeg','.png'} and n not in declared))
            for item in sorted(coco['images'], key=lambda im: im['id']):
                source = str(folder / item['file_name'])
                image = Image.open(BytesIO(z.read(source))).convert('RGB')
                if image.size != (item['width'], item['height']):
                    raise ValueError(f'Dimension mismatch: {source}')
                mask = Image.new('L', image.size, 0)
                draw = ImageDraw.Draw(mask)
                annotations = by_image[item['id']]
                if not annotations:
                    raise ValueError(f'Missing annotations: {source}')
                for ann in annotations:
                    for polygon in ann['segmentation']:
                        if len(polygon) < 6 or len(polygon) % 2:
                            raise ValueError(f'Invalid polygon: {source}')
                        draw.polygon(list(zip(polygon[::2], polygon[1::2])), fill=255)
                if not mask.getbbox():
                    raise ValueError(f'Empty mask: {source}')
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                if digest in seen:
                    duplicates.append({'excluded': source, 'retained': seen[digest]})
                    continue
                seen[digest] = source
                stem = f'{dataset}_{item["id"]:03d}'
                suffix = PurePosixPath(source).suffix.lower()
                image_path = f'images/{stem}{suffix}'
                mask_path = f'masks/{stem}.png'
                (output / image_path).write_bytes(z.read(source))
                mask.save(output / mask_path)
                records.append({'image': image_path, 'mask': mask_path, 'source': source, 'set': dataset, 'annotation_count': len(annotations), 'width': image.width, 'height': image.height})
    (output / 'annotations.json').write_text(json.dumps(records, indent=2)+'\n')
    report = {'annotated_images': len(records)+len(duplicates), 'retained_images': len(records), 'exact_duplicates': duplicates, 'unlabelled_images': excluded}
    (output / 'dataset_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data'))
    args = parser.parse_args()
    prepare(args.archive, args.output)
