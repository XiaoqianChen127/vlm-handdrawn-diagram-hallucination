from __future__ import annotations
import argparse
import os
from PIL import Image
from utils import DIRECTED_TYPES, SHAPE_TYPES, TEXT_TYPE, UNDIRECTED_TYPES, load_config, parse_annotation, resolve, write_csv

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the hdFlowmind dataset and build the image index.")
    parser.add_argument('--config', default='configs/config.yaml')
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    root = resolve(cfg['data']['dataset_root'])
    splits = cfg['data']['splits']
    excluded = cfg['data'].get('exclude_splits', [])
    if not os.path.isdir(root):
        raise SystemExit(f'Dataset not found at {root}\nSee data/README.md for download instructions.')
    index, skipped = ([], [])
    for split in splits:
        image_dir = os.path.join(root, split, 'images')
        anno_dir = os.path.join(root, split, 'annotations')
        if not (os.path.isdir(image_dir) and os.path.isdir(anno_dir)):
            print(f"  ! split '{split}' missing images/ or annotations/, skipping")
            continue
        for xml_name in sorted(os.listdir(anno_dir)):
            if not xml_name.endswith('.xml'):
                continue
            stem = xml_name[:-4]
            image_path = os.path.join(image_dir, stem + '.jpg')
            xml_path = os.path.join(anno_dir, xml_name)
            if not os.path.exists(image_path):
                skipped.append((stem, 'image file missing'))
                continue
            try:
                with Image.open(image_path) as img:
                    img.verify()
                pixel_w, pixel_h = Image.open(image_path).size
            except Exception as exc:
                skipped.append((stem, f'unreadable image: {exc}'))
                continue
            try:
                ann = parse_annotation(xml_path)
            except Exception as exc:
                skipped.append((stem, f'unparsable XML: {exc}'))
                continue
            n_shapes = len(ann['shapes'])
            n_text = len(ann['texts'])
            n_dir = sum((1 for c in ann['connectors'] if c['directed']))
            n_undir = len(ann['connectors']) - n_dir
            if n_shapes < cfg['data']['min_shapes']:
                skipped.append((stem, f'too few shapes ({n_shapes})'))
                continue
            index.append({'split': split, 'image_name': stem + '.jpg', 'image_path': os.path.relpath(image_path, resolve('.')), 'anno_path': os.path.relpath(xml_path, resolve('.')), 'width': int(ann['width']), 'height': int(ann['height']), 'pixel_width': pixel_w, 'pixel_height': pixel_h, 'exif_rotated': int((pixel_w, pixel_h) != (int(ann['width']), int(ann['height']))), 'num_shapes': n_shapes, 'num_text': n_text, 'num_nodes': n_shapes + n_text, 'num_directed': n_dir, 'num_undirected': n_undir, 'num_edges': n_dir + n_undir, 'shape_types': '|'.join(sorted({s['type'] for s in ann['shapes']}))})
    out = resolve(os.path.join(cfg['data']['dataset_root'], '..', 'dataset_index.csv'))
    out = os.path.normpath(out)
    write_csv(out, index)
    print(f'valid diagrams : {len(index)}')
    print(f'skipped        : {len(skipped)}')
    print(f'exif_rotated   : {sum((r['exif_rotated'] for r in index))}')
    by_split: dict[str, int] = {}
    for row in index:
        by_split[row['split']] = by_split.get(row['split'], 0) + 1
    print(f'by split       : {by_split}')
    if excluded:
        print(f'excluded splits: {excluded} (not indexed)')
    reasons: dict[str, int] = {}
    for _, reason in skipped:
        key = reason.split(':')[0]
        reasons[key] = reasons.get(key, 0) + 1
    print(f'skip reasons   : {reasons}')
    print(f'wrote {out}')
if __name__ == '__main__':
    main()
