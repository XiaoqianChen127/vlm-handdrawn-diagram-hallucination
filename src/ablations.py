from __future__ import annotations
import argparse
import csv
import json
import os
import numpy as np
from utils import attribute_endpoints, gold_boxes_norm, iou, load_config, match_nodes, normalise_bbox, paired_test, parse_annotation, resolve, wilson

def read_per_image(path: str) -> dict:
    with open(path, encoding='utf-8') as fh:
        return {r['image_name']: r for r in csv.DictReader(fh) if r.get('status', 'ok') == 'ok'}

def ratio(row: dict, num: str, den: str) -> float:
    try:
        d = float(row[den])
    except (KeyError, TypeError, ValueError):
        return float('nan')
    if not d:
        return float('nan')
    try:
        return float(row[num]) / d
    except (KeyError, TypeError, ValueError):
        return float('nan')

def exif_ablation(results_dir: str) -> dict:
    v2_path = os.path.join(results_dir, 'per_image_v2.csv')
    v3_path = os.path.join(results_dir, 'per_image_v3.csv')
    if not (os.path.exists(v2_path) and os.path.exists(v3_path)):
        return {'error': 'per_image_v2.csv / per_image_v3.csv missing - run evaluate.py for both tags'}
    v2, v3 = (read_per_image(v2_path), read_per_image(v3_path))
    affected = sorted((n for n, r in v3.items() if str(r.get('exif_affected', '0')) == '1' and n in v2))
    control = sorted((n for n, r in v3.items() if str(r.get('exif_affected', '0')) != '1' and n in v2))
    if not affected:
        return {'error': 'no diagrams flagged exif_affected - check that evaluate.py can read the images (it derives the flag from the EXIF tag)'}
    out = {'n_affected': len(affected), 'n_control': len(control)}
    for key, num, den in [('node_count_ratio', 'pred_nodes', 'gold_nodes'), ('node_precision_iou05', 'matched_iou05', 'pred_nodes'), ('loose_agreement', 'matched_loose', 'pred_nodes')]:
        out[key] = paired_test([ratio(v2[n], num, den) for n in affected], [ratio(v3[n], num, den) for n in affected])
        out[key + '_control_v3'] = round(float(np.nanmean([ratio(v3[n], num, den) for n in control])), 4) if control else None

    def proportion(table, names, field, want):
        vals = [int(str(table[n].get(field, '')) == want) for n in names if n in table and str(table[n].get(field, '')) != '']
        return round(sum(vals) / len(vals), 4) if vals else None
    out['proportions'] = {'exact_node_count': {'affected_v2': proportion(v2, affected, 'exact_node', '1'), 'affected_v3': proportion(v3, affected, 'exact_node', '1'), 'control_v3': proportion(v3, control, 'exact_node', '1')}, 'under_detect': {'affected_v2': proportion(v2, affected, 'under_detect', '1'), 'affected_v3': proportion(v3, affected, 'under_detect', '1'), 'control_v3': proportion(v3, control, 'under_detect', '1')}}
    pool = {}
    for tag, table in (('v2', v2), ('v3', v3)):
        num = sum((int(r['matched_iou05']) for r in table.values()))
        den = sum((int(r['pred_nodes']) for r in table.values()))
        pool[tag] = round(num / den, 4) if den else None
    out['pooled_node_precision_iou05'] = pool
    out['pooled_delta'] = round(pool['v3'] - pool['v2'], 4) if pool['v2'] is not None and pool['v3'] is not None else None
    return out

def coordinate_scale_control(results_dir: str, samples_path: str, long_edge: int=512) -> dict:
    out_path = os.path.join(results_dir, 'qwen25vl_3b_512_outputs.json')
    if not os.path.exists(out_path):
        return {'error': f'{out_path} missing'}
    with open(out_path, encoding='utf-8') as fh:
        outputs = json.load(fh)
    with open(samples_path, encoding='utf-8') as fh:
        samples = {s['image_name']: s for s in json.load(fh)['samples']}

    def score(round28: bool) -> tuple[int, int]:
        matched = predicted = 0
        for entry in outputs:
            if not entry.get('json_ok'):
                continue
            sample = samples.get(entry['image_name'])
            if not sample:
                continue
            ann_path = resolve(sample['anno_path'])
            if not os.path.exists(ann_path):
                continue
            ann = parse_annotation(ann_path)
            if not ann['shapes']:
                continue
            nodes = (entry['parsed_output'] or {}).get('nodes') or []
            if not nodes:
                continue
            w, h = (ann['width'], ann['height'])
            scale = long_edge / max(w, h)
            dw, dh = (int(w * scale), int(h * scale))
            if round28:
                dw = max(28, round(dw / 28) * 28)
                dh = max(28, round(dh / 28) * 28)
            gold = gold_boxes_norm(ann)
            pred = []
            for node in nodes:
                bb = node.get('bbox')
                if not isinstance(bb, list) or len(bb) != 4:
                    pred.append(None)
                    continue
                pred.append([bb[0] / dw, bb[1] / dh, bb[2] / dw, bb[3] / dh] if max(bb) > 1.0 else [float(v) for v in bb])
            matched += len(match_nodes(pred, gold, 0.5))
            predicted += len(nodes)
        return (matched, predicted)
    naive = score(False)
    rounded = score(True)
    return {'naive_denominator': {'matched': naive[0], 'predicted': naive[1], 'precision': round(naive[0] / naive[1], 4) if naive[1] else None}, 'round_to_28': {'matched': rounded[0], 'predicted': rounded[1], 'precision': round(rounded[0] / rounded[1], 4) if rounded[1] else None}, 'interpretation': 'A negligible difference rules out smart_resize rounding as the cause of the low-resolution localisation collapse.'}

def neutral_placeholder_control(results_dir: str, samples_path: str) -> dict:
    path = os.path.join(results_dir, 'qwen25vl_3b_neutral_directed_outputs.json')
    if not os.path.exists(path):
        return {'skipped': f'{os.path.basename(path)} not present in results/'}
    with open(path, encoding='utf-8') as fh:
        outputs = json.load(fh)
    with open(samples_path, encoding='utf-8') as fh:
        samples = {s['image_name']: s for s in json.load(fh)['samples']}
    directed = undirected = other = 0
    gold_dir = gold_undir = 0
    for entry in outputs:
        if not entry.get('json_ok'):
            continue
        for edge in (entry['parsed_output'] or {}).get('edges') or []:
            value = edge.get('directed', None)
            if value is True or str(value).lower() == 'true':
                directed += 1
            elif value is False or str(value).lower() == 'false':
                undirected += 1
            else:
                other += 1
        sample = samples.get(entry['image_name'])
        if not sample:
            continue
        ann_path = resolve(sample['anno_path'])
        if not os.path.exists(ann_path):
            continue
        for _, _, is_dir in attribute_endpoints(parse_annotation(ann_path)):
            gold_dir += int(is_dir)
            gold_undir += int(not is_dir)
    total = directed + undirected + other
    try:
        from scipy.stats import fisher_exact
        p_value = float(fisher_exact([[gold_dir, gold_undir], [directed, undirected]])[1])
    except Exception:
        p_value = None
    return {'predicted_edges': total, 'directed': directed, 'undirected': undirected, 'unparseable_flag': other, 'directed_rate': round(directed / total, 4) if total else None, 'directed_rate_ci95': [round(v, 4) for v in wilson(directed, total)[1:]], 'reference_undirected_share': round(gold_undir / max(gold_dir + gold_undir, 1), 4), 'fisher_exact_p': p_value, 'interpretation': 'directed_rate near 1.0 under a neutral example means the bias is model behaviour, not imitation of the schema demonstration.'}

def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the EXIF paired ablation and the two negative controls.")
    parser.add_argument('--config', default='configs/config.yaml')
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    results_dir = resolve(cfg['evaluation']['output_dir'])
    samples_path = resolve(cfg['sampling']['output'])
    report = {'exif_orientation_ablation': exif_ablation(results_dir), 'coordinate_scale_control': coordinate_scale_control(results_dir, samples_path, long_edge=512), 'neutral_placeholder_control': neutral_placeholder_control(results_dir, samples_path)}
    out = os.path.join(results_dir, 'ablations.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f'\nwrote {out}')
    exif = report['exif_orientation_ablation']
    if 'error' not in exif:
        print('\n--- paste-ready (Table 2) ---')
        for key in ('node_count_ratio', 'node_precision_iou05', 'loose_agreement'):
            t = exif[key]
            print(f'{key:24s} {t['a']:.3f} -> {t['b']:.3f}  delta {t['delta']:+.3f} [{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}]  p={t['p']:.5f}  better {t['better']} / worse {t['worse']} / equal {t['equal']}')
        print(f'pooled node precision @0.5: {exif['pooled_node_precision_iou05']} (delta {exif['pooled_delta']:+.4f}) <- aggregation conceals the subset effect')
if __name__ == '__main__':
    main()
