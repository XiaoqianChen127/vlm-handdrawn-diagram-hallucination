from __future__ import annotations
import argparse
import csv
import json
import os
import numpy as np
from utils import load_config, open_image, resolve, write_csv

def proxies_for(image_path: str) -> dict:
    import cv2
    image = open_image(image_path, exif=True)
    original_w, original_h = image.size
    grey = cv2.resize(np.array(image.convert('L')), (512, 512))
    laplacian = float(cv2.Laplacian(grey, cv2.CV_64F).var())
    _, binary = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = float(binary.mean()) / 255.0
    edges = float(cv2.Canny(grey, 50, 150).mean()) / 255.0
    return {'lap_var': laplacian, 'ink_coverage': ink, 'edge_density': edges, 'megapixel': original_w * original_h / 1000000.0}

def main() -> None:
    parser = argparse.ArgumentParser(description="Compute image-quality proxies and Bonferroni-corrected associations.")
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--per-image', default=None, help='per_image_*.csv produced by evaluate.py')
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    out_dir = resolve(cfg['evaluation']['output_dir'])
    per_image_path = args.per_image or os.path.join(out_dir, 'per_image_v3.csv')
    if not os.path.exists(per_image_path):
        raise SystemExit(f'{per_image_path} not found - run src/evaluate.py first')
    with open(per_image_path, encoding='utf-8') as fh:
        metrics = {r['image_name']: r for r in csv.DictReader(fh) if r.get('status', 'ok') == 'ok'}
    with open(resolve(cfg['sampling']['output']), encoding='utf-8') as fh:
        samples = {s['image_name']: s for s in json.load(fh)['samples']}
    records = []
    for name, row in metrics.items():
        if name not in samples:
            continue
        rec = {'image_name': name}
        rec.update(proxies_for(resolve(samples[name]['image_path'])))
        pred_nodes = float(row['pred_nodes'])
        gold_nodes = float(row['gold_nodes'])
        pred_edges = float(row['pred_edges'])
        gold_edges = float(row['gold_edges'])
        rec['rel_node_err'] = abs(pred_nodes - gold_nodes) / max(gold_nodes, 1)
        rec['under_detect'] = int(pred_nodes < gold_nodes)
        rec['node_p05'] = float(row['matched_iou05']) / pred_nodes if pred_nodes else float('nan')
        rec['loose'] = float(row['matched_loose']) / pred_nodes if pred_nodes else float('nan')
        rec['edge_excess'] = (pred_edges - gold_edges) / max(gold_edges, 1)
        records.append(rec)
    print(f'computed proxies for {len(records)} diagrams')
    write_csv(os.path.join(out_dir, 'noise_per_image.csv'), records)
    print(f'wrote {os.path.join(out_dir, 'noise_per_image.csv')}')
    from scipy.stats import spearmanr
    spec = cfg['noise']
    n_tests = len(spec['proxies']) * len(spec['outcomes'])
    rows, significant = ([], 0)
    for proxy in spec['proxies']:
        for outcome in spec['outcomes']:
            x = np.array([r[proxy] for r in records], dtype=float)
            y = np.array([r[outcome] for r in records], dtype=float)
            keep = ~np.isnan(y)
            rho, p_value = spearmanr(x[keep], y[keep])
            adjusted = min(1.0, float(p_value) * n_tests)
            significant += int(adjusted < 0.05)
            rows.append({'proxy': proxy, 'outcome': outcome, 'n': int(keep.sum()), 'spearman_rho': round(float(rho), 4), 'p': float(p_value), 'p_bonferroni': round(adjusted, 4), 'alpha_bonferroni': round(0.05 / n_tests, 5), 'significant_after_correction': int(adjusted < 0.05)})
    path = resolve(spec['output'])
    write_csv(path, rows)
    print(f'\n{n_tests} tests, Bonferroni alpha = {0.05 / n_tests:.4f}')
    print(f'{'proxy':16s} {'outcome':14s} {'rho':>8s} {'p':>11s} {'p_corr':>8s}  sig')
    for row in sorted(rows, key=lambda r: r['p']):
        flag = 'yes' if row['significant_after_correction'] else ''
        print(f'{row['proxy']:16s} {row['outcome']:14s} {row['spearman_rho']:+8.3f} {row['p']:11.2e} {row['p_bonferroni']:8.3f}  {flag}')
    print(f'\nsignificant after correction: {significant}/{n_tests}')
    print(f'wrote {path}')
    print('\nReport these as ASSOCIATIONS. The causal claim rests on the paired resolution experiment, not on this analysis.')
if __name__ == '__main__':
    main()
