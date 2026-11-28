from __future__ import annotations
import argparse
import json
import os
from utils import PLACEHOLDER_TEXTS, SHAPE_TYPES, anchor_tier, iou, load_config, normalise_bbox, normalise_text, open_image, parse_annotation, resolve, write_csv

def crop_region(image, box, pad: float=0.05):
    width, height = image.size
    x1, y1, x2, y2 = box
    dx, dy = (abs(x2 - x1) * pad, abs(y2 - y1) * pad)
    left = max(0, min(width - 1, int(min(x1, x2) - dx)))
    right = max(left + 1, min(width, int(max(x1, x2) + dx)))
    top = max(0, min(height - 1, int(min(y1, y2) - dy)))
    bottom = max(top + 1, min(height, int(max(y1, y2) + dy)))
    if right - left < 8 or bottom - top < 8:
        return None
    return image.crop((left, top, right, bottom))

def transcribe(names: list[str], samples: dict, cfg: dict) -> dict:
    import torch
    from tqdm import tqdm
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    model_dir = resolve(cfg['trocr']['model_dir'])
    processor = TrOCRProcessor.from_pretrained(model_dir)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir).to('cuda').eval()
    out, skipped = ({}, 0)
    for name in tqdm(names, desc='TrOCR'):
        ann = parse_annotation(resolve(samples[name]['anno_path']))
        image = open_image(resolve(samples[name]['image_path']), exif=True)
        crops, kept = ([], [])
        for box in ann['texts']:
            crop = crop_region(image, box)
            if crop is None:
                skipped += 1
                continue
            crops.append(crop)
            kept.append(box)
        texts = []
        with torch.no_grad():
            for start in range(0, len(crops), 16):
                batch = processor(images=crops[start:start + 16], return_tensors='pt').pixel_values.to(model.device)
                ids = model.generate(batch, max_new_tokens=cfg['trocr']['max_new_tokens'])
                texts += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
        out[name] = [{'box': b, 'trocr_text': t} for b, t in zip(kept, texts)]
    print(f'transcribed {len(out)} diagrams | {sum((len(v) for v in out.values()))} regions | {skipped} regions skipped (too small or out of bounds)')
    return out

def build_worklist(names, samples, outputs, references, cfg) -> list[dict]:
    ev, ann_cfg = (cfg['evaluation'], cfg['annotation'])
    long_edge = cfg['inference']['long_edge']
    rows = []
    for name in names:
        entry = outputs.get(name)
        if not entry or not entry.get('json_ok'):
            continue
        sample = samples[name]
        ann = parse_annotation(resolve(sample['anno_path']))
        width, height = (ann['width'], ann['height'])
        gold = [[b[0] / width, b[1] / height, b[2] / width, b[3] / height] for b in [s['box'] for s in ann['shapes']]]
        shape_ref = []
        for box in [s['box'] for s in ann['shapes']]:
            parts = [r['trocr_text'] for r in references.get(name, []) if box[0] <= (r['box'][0] + r['box'][2]) / 2 <= box[2] and box[1] <= (r['box'][1] + r['box'][3]) / 2 <= box[3]]
            shape_ref.append(' '.join((p for p in parts if p)).strip())
        used = set()
        for node in (entry['parsed_output'] or {}).get('nodes') or []:
            label = str(node.get('text', '')).strip()
            pred = normalise_bbox(node.get('bbox'), width, height, long_edge)
            if pred is None:
                rows.append(_row(name, node, label, 'no_bbox', '', '', 'no_bbox', sample))
                continue
            best, best_idx = (-1.0, None)
            for gi, gb in enumerate(gold):
                if gi in used:
                    continue
                score = iou(pred, gb)
                if score > best:
                    best, best_idx = (score, gi)
            centre = False
            cx, cy = ((pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2)
            for gb in gold:
                dx = (gb[2] - gb[0]) * ev['centre_pad']
                dy = (gb[3] - gb[1]) * ev['centre_pad']
                if gb[0] - dx <= cx <= gb[2] + dx and gb[1] - dy <= cy <= gb[3] + dy:
                    centre = True
                    break
            tier = anchor_tier(best, centre, iou_hi=ev['iou_threshold'], iou_lo=ann_cfg['min_anchor_iou'])
            if best_idx is not None and best >= ann_cfg['min_anchor_iou']:
                used.add(best_idx)
            reference = shape_ref[best_idx] if best_idx is not None and best >= ann_cfg['min_anchor_iou'] else ''
            if label == '' or label.lower() in PLACEHOLDER_TEXTS:
                category = 'PLACEHOLDER_ECHO'
            elif tier == 'E_unsupported':
                category = 'FABRICATION_candidate'
            elif not reference:
                category = 'NEEDS_EYES'
            elif normalise_text(label) == normalise_text(reference):
                category = 'TEXT_AGREE'
            else:
                category = 'TEXT_MISMATCH'
            rows.append(_row(name, node, label, tier, round(best, 3), reference, category, sample, pred_bbox=';'.join((f'{v:.4f}' for v in pred))))
    return rows

def _row(name, node, label, tier, best_iou, reference, category, sample, pred_bbox: str='') -> dict:
    return {'image_name': name, 'node_id': node.get('id', ''), 'model_text': label, 'tier': tier, 'best_iou': best_iou, 'shape_reference': reference, 'category': category, 'image_path': sample['image_path'], 'pred_bbox': pred_bbox, 'human_correct': '', 'error_type': '', 'second_pass': ''}

def main() -> None:
    parser = argparse.ArgumentParser(description="Produce TrOCR reference transcriptions and the annotation worklist.")
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--worklist-only', action='store_true', help='reuse an existing trocr_reference_text.json')
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    out_dir = resolve(cfg['evaluation']['output_dir'])
    ref_path = os.path.join(out_dir, 'trocr_reference_text.json')
    with open(resolve(cfg['sampling']['output']), encoding='utf-8') as fh:
        samples = {s['image_name']: s for s in json.load(fh)['samples']}
    with open(resolve(cfg['inference']['output']), encoding='utf-8') as fh:
        outputs = {e['image_name']: e for e in json.load(fh)}
    names = [r['image_name'] for r in list(outputs.values()) if r.get('json_ok')][:cfg['annotation']['subset_size']]
    if args.worklist_only and os.path.exists(ref_path):
        with open(ref_path, encoding='utf-8') as fh:
            references = {r['image_name']: r['regions'] for r in json.load(fh)}
    else:
        references = transcribe(names, samples, cfg)
        os.makedirs(out_dir, exist_ok=True)
        with open(ref_path, 'w', encoding='utf-8') as fh:
            json.dump([{'image_name': k, 'regions': v} for k, v in references.items()], fh, indent=2, ensure_ascii=False)
    rows = build_worklist(names, samples, outputs, references, cfg)
    path = resolve(cfg['annotation']['output'])
    write_csv(path, rows)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row['category']] = counts.get(row['category'], 0) + 1
    print(f'\nworklist {len(rows)} rows over {len(names)} diagrams -> {path}')
    for key in sorted(counts, key=counts.get, reverse=True):
        print(f'  {key:24s} {counts[key]:4d}  ({counts[key] / len(rows):.3f})')
    needs_eyes = sum((v for k, v in counts.items() if k != 'TEXT_AGREE'))
    no_review = counts.get('PLACEHOLDER_ECHO', 0)
    print(f'\nrows requiring human adjudication: {needs_eyes - no_review} (PLACEHOLDER_ECHO rows are already decided)')
    print('fill: human_correct (1/0), error_type (wrong_char|fabricated|language_switch|template_echo), second_pass (>=12 h later)')
if __name__ == '__main__':
    main()
