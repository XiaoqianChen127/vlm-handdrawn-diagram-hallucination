from __future__ import annotations
import argparse
import json
import os
from utils import PLACEHOLDER_TEXTS, anchor_tier, attribute_endpoints, cluster_bootstrap, gold_boxes_norm, iou, load_config, match_nodes, normalise_bbox, normalise_text, paired_test, parse_annotation, resolve, wilson, write_csv

def score_one(entry: dict, sample: dict, cfg: dict) -> dict | None:
    if not entry.get('json_ok'):
        return {'image_name': entry['image_name'], 'status': 'json_parse_failed'}
    parsed = entry.get('parsed_output') or {}
    nodes = parsed.get('nodes') or []
    edges = parsed.get('edges') or []
    if not nodes:
        return {'image_name': entry['image_name'], 'status': 'empty_output'}
    ann = parse_annotation(resolve(sample['anno_path']))
    if not ann['shapes']:
        return {'image_name': entry['image_name'], 'status': 'no_reference_shapes'}
    ev = cfg['evaluation']
    long_edge = int(entry.get('resolution') or cfg['inference']['long_edge'])
    width, height = (ann['width'], ann['height'])
    pred_boxes = [normalise_bbox(n.get('bbox'), width, height, long_edge) for n in nodes]
    gold_boxes = gold_boxes_norm(ann)
    mapping = match_nodes(pred_boxes, gold_boxes, ev['iou_threshold'])
    loose = match_nodes(pred_boxes, gold_boxes, min(ev['iou_secondary']), centre_pad=ev['centre_pad'], allow_centre=True)
    mid = match_nodes(pred_boxes, gold_boxes, max(ev['iou_secondary']))
    ref_edges = attribute_endpoints(ann, ev['endpoint_pad'], ev['nearest_centre_frac'])
    ref_set = {(a, b) if d else tuple(sorted((a, b))): d for a, b, d in ref_edges}
    id_to_gold = {str(nodes[pi].get('id', f'N{pi + 1}')): gi for pi, gi in mapping.items()}
    matched_edges = reversed_edges = unsupported_edges = 0
    claimed = set()
    for edge in edges:
        a = id_to_gold.get(str(edge.get('from', '')))
        b = id_to_gold.get(str(edge.get('to', '')))
        if a is None or b is None:
            unsupported_edges += 1
            continue
        directed = bool(edge.get('directed', True))
        key = (a, b) if directed else tuple(sorted((a, b)))
        if key in ref_set and key not in claimed:
            claimed.add(key)
            matched_edges += 1
        elif (b, a) in ref_set and (b, a) not in claimed and ref_set[b, a]:
            claimed.add((b, a))
            matched_edges += 1
            reversed_edges += 1
        else:
            unsupported_edges += 1
    tiers = []
    for pi, box in enumerate(pred_boxes):
        if box is None:
            tiers.append('no_bbox')
            continue
        cx, cy = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        best = max((iou(box, gb) for gb in gold_boxes), default=0.0)
        centre = False
        for gb in gold_boxes:
            dx = (gb[2] - gb[0]) * ev['centre_pad']
            dy = (gb[3] - gb[1]) * ev['centre_pad']
            if gb[0] - dx <= cx <= gb[2] + dx and gb[1] - dy <= cy <= gb[3] + dy:
                centre = True
                break
        tiers.append(anchor_tier(best, centre))
    exif_flag = sample.get('exif_rotated')
    if exif_flag is None:
        try:
            from PIL import Image
            with Image.open(resolve(sample['image_path'])) as probe:
                exif_flag = int(probe.getexif().get(274, 1) != 1)
        except Exception as exc:
            print(f'  ! EXIF probe failed for {entry['image_name']}: {exc}')
            exif_flag = 0
    n_pred, n_gold = (len(nodes), len(ann['shapes']))
    n_matched = len(mapping)
    labels = [str(n.get('text', '')).strip() for n in nodes]
    placeholder = sum((1 for t in labels if t == '' or t.lower() in PLACEHOLDER_TEXTS))
    return {'image_name': entry['image_name'], 'status': 'ok', 'split': sample.get('split', ''), 'exif_affected': int(exif_flag), 'resolution': long_edge, 'pred_nodes': n_pred, 'gold_nodes': n_gold, 'matched_iou05': n_matched, 'matched_iou03': len(mid), 'matched_loose': len(loose), 'fabricated_nodes': n_pred - n_matched, 'omitted_nodes': n_gold - n_matched, 'pred_edges': len(edges), 'gold_edges': len(ref_edges), 'edges_matched': matched_edges, 'edges_reversed': reversed_edges, 'edges_unsupported': unsupported_edges, 'gold_directed': sum((1 for _, _, d in ref_edges if d)), 'gold_undirected': sum((1 for _, _, d in ref_edges if not d)), 'pred_directed': sum((1 for e in edges if e.get('directed', True))), 'pred_undirected': sum((1 for e in edges if not e.get('directed', True))), 'placeholder_labels': placeholder, 'tier_A': tiers.count('A_iou>=0.5'), 'tier_B': tiers.count('B_iou_0.3-0.5'), 'tier_C': tiers.count('C_centre_ok'), 'tier_D': tiers.count('D_weak_overlap'), 'tier_E': tiers.count('E_unsupported'), 'tier_nobbox': tiers.count('no_bbox'), 'diagram_type_pred': parsed.get('diagram_type', '')}

def summarise(rows: list[dict], label: str, cfg: dict) -> dict:
    ok = [r for r in rows if r.get('status') == 'ok']
    if not ok:
        return {'label': label, 'n_images': 0}
    ev = cfg['evaluation']
    iters, seed = (ev['bootstrap_iters'], ev['seed'])

    def ratio(num: str, den: str) -> dict:
        est, lo, hi = cluster_bootstrap([r[num] for r in ok], [r[den] for r in ok], iters, seed)
        return {'estimate': round(est, 4), 'ci95': [round(lo, 4), round(hi, 4)], 'numerator': int(sum((r[num] for r in ok))), 'denominator': int(sum((r[den] for r in ok))), 'unit': 'per node/edge', 'ci_method': 'cluster bootstrap over images'}

    def proportion(count: int) -> dict:
        est, lo, hi = wilson(count, len(ok))
        return {'estimate': round(est, 4), 'ci95': [round(lo, 4), round(hi, 4)], 'numerator': count, 'denominator': len(ok), 'unit': 'per image', 'ci_method': 'Wilson score'}
    node_dev = [r['pred_nodes'] - r['gold_nodes'] for r in ok]
    edge_dev = [r['pred_edges'] - r['gold_edges'] for r in ok]
    gold_dir = sum((r['gold_directed'] for r in ok))
    gold_undir = sum((r['gold_undirected'] for r in ok))
    pred_dir = sum((r['pred_directed'] for r in ok))
    pred_undir = sum((r['pred_undirected'] for r in ok))
    try:
        from scipy.stats import fisher_exact
        fisher_p = float(fisher_exact([[gold_dir, gold_undir], [pred_dir, pred_undir]])[1])
    except Exception:
        fisher_p = None
    return {'label': label, 'n_images': len(ok), 'n_json_failed': sum((1 for r in rows if r.get('status') == 'json_parse_failed')), 'loose_agreement': ratio('matched_loose', 'pred_nodes'), 'node_precision_iou03': ratio('matched_iou03', 'pred_nodes'), 'node_precision_iou05': ratio('matched_iou05', 'pred_nodes'), 'node_recall_iou05': ratio('matched_iou05', 'gold_nodes'), 'unmatched_pred_at_iou05': ratio('fabricated_nodes', 'pred_nodes'), 'unmatched_gold_at_iou05': ratio('omitted_nodes', 'gold_nodes'), 'fabrication_candidate_rate': ratio('tier_E', 'pred_nodes'), 'localisation_failure_rate': ratio('tier_D', 'pred_nodes'), 'edge_precision': ratio('edges_matched', 'pred_edges'), 'edge_recall': ratio('edges_matched', 'gold_edges'), 'arrow_direction_error': ratio('edges_reversed', 'edges_matched'), 'under_detect_rate': proportion(sum((1 for d in node_dev if d < 0))), 'exact_node_count': proportion(sum((1 for d in node_dev if d == 0))), 'edge_over_predict': proportion(sum((1 for d in edge_dev if d > 0))), 'exact_edge_count': proportion(sum((1 for d in edge_dev if d == 0))), 'aggregate_node_ratio': round(sum((r['pred_nodes'] for r in ok)) / max(sum((r['gold_nodes'] for r in ok)), 1), 4), 'aggregate_edge_ratio': round(sum((r['pred_edges'] for r in ok)) / max(sum((r['gold_edges'] for r in ok)), 1), 4), 'placeholder_label_rate': round(sum((r['placeholder_labels'] for r in ok)) / max(sum((r['pred_nodes'] for r in ok)), 1), 4), 'tiers': {t: sum((r[f'tier_{t}'] for r in ok)) for t in ('A', 'B', 'C', 'D', 'E', 'nobbox')}, 'connectors': {'gold_directed': gold_dir, 'gold_undirected': gold_undir, 'gold_undirected_share': round(gold_undir / max(gold_dir + gold_undir, 1), 4), 'pred_directed': pred_dir, 'pred_undirected': pred_undir, 'pred_undirected_share': round(pred_undir / max(pred_dir + pred_undir, 1), 4), 'fisher_exact_p': fisher_p}}

def flatten(summary: dict) -> list[dict]:
    out = []
    for key, value in summary.items():
        if isinstance(value, dict) and 'estimate' in value:
            out.append({'metric': key, 'estimate': value['estimate'], 'ci_low': value['ci95'][0], 'ci_high': value['ci95'][1], 'numerator': value['numerator'], 'denominator': value['denominator'], 'unit': value['unit'], 'ci_method': value['ci_method']})
    return out

def main() -> None:
    parser = argparse.ArgumentParser(description="Compute structural metrics, confidence intervals and paired tests.")
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--outputs', default=None)
    parser.add_argument('--tag', default='v3')
    parser.add_argument('--compare', default=None, help='second outputs file for a paired comparison (e.g. the 512-px run)')
    parser.add_argument('--compare-tag', default='512')
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    outputs_path = resolve(args.outputs or cfg['inference']['output'])
    with open(outputs_path, encoding='utf-8') as fh:
        outputs = json.load(fh)
    with open(resolve(cfg['sampling']['output']), encoding='utf-8') as fh:
        samples = {s['image_name']: s for s in json.load(fh)['samples']}
    rows = [r for r in (score_one(e, samples[e['image_name']], cfg) for e in outputs if e['image_name'] in samples) if r]
    out_dir = resolve(cfg['evaluation']['output_dir'])
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, f'per_image_{args.tag}.csv'), rows)
    summary = summarise(rows, f'{args.tag} @ {cfg['inference']['long_edge']}px', cfg)
    write_csv(os.path.join(out_dir, 'table1_metrics.csv'), flatten(summary))
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    payload = {'runs': {args.tag: summary}, 'paired': {}}
    by_name = {r['image_name']: r for r in rows if r.get('status') == 'ok'}
    if args.compare:
        with open(resolve(args.compare), encoding='utf-8') as fh:
            other = json.load(fh)
        other_rows = [r for r in (score_one(e, samples[e['image_name']], cfg) for e in other if e['image_name'] in samples) if r]
        other_by_name = {r['image_name']: r for r in other_rows if r.get('status') == 'ok'}
        write_csv(os.path.join(out_dir, f'per_image_{args.compare_tag}.csv'), other_rows)
        payload['runs'][args.compare_tag] = summarise(other_rows, f'{args.compare_tag} (paired condition)', cfg)
        common = sorted(set(by_name) & set(other_by_name))
        pairs = [('node_count_ratio', lambda r: r['pred_nodes'] / r['gold_nodes'] if r['gold_nodes'] else float('nan')), ('node_precision_iou05', lambda r: r['matched_iou05'] / r['pred_nodes'] if r['pred_nodes'] else float('nan')), ('loose_agreement', lambda r: r['matched_loose'] / r['pred_nodes'] if r['pred_nodes'] else float('nan')), ('predicted_edges', lambda r: float(r['pred_edges']))]
        for name, fn in pairs:
            payload['paired'][f'{args.tag}_vs_{args.compare_tag}:{name}'] = paired_test([fn(by_name[n]) for n in common], [fn(other_by_name[n]) for n in common])
        print('\npaired comparisons')
        for key, value in payload['paired'].items():
            print(f'  {key}: {value}')
    with open(os.path.join(out_dir, 'statistics_final.json'), 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
    print(f'\nwrote per_image_{args.tag}.csv, table1_metrics.csv, statistics_final.json')
if __name__ == '__main__':
    main()
