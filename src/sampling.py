from __future__ import annotations
import argparse
import json
import os
import random
from utils import load_config, resolve

def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the stratified 200-diagram evaluation sample (seed 42).")
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--index', default=None, help='dataset_index.csv from preprocessing.py')
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    root = resolve('.')
    index_path = args.index or os.path.join(root, 'dataset_index.csv')
    if not os.path.exists(index_path):
        index_path = resolve('data/dataset_index.csv')
    if not os.path.exists(index_path):
        raise SystemExit('dataset_index.csv not found - run src/preprocessing.py first')
    import csv
    with open(index_path, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key in ('num_shapes', 'num_text', 'num_nodes', 'num_edges', 'num_directed', 'num_undirected', 'exif_rotated'):
            row[key] = int(row[key])
    spec = cfg['sampling']
    rng = random.Random(spec['seed'])
    with_edges = [r for r in rows if r['num_edges'] > 0]
    without_edges = [r for r in rows if r['num_edges'] == 0]
    n_with = min(spec['n_with_edges'], len(with_edges))
    n_without = min(spec['n_without_edges'], len(without_edges))
    if n_without < spec['n_without_edges']:
        n_with = min(spec['n_total'] - n_without, len(with_edges))
    if n_with < spec['n_with_edges']:
        n_without = min(spec['n_total'] - n_with, len(without_edges))
    selected = rng.sample(with_edges, n_with) + rng.sample(without_edges, n_without)
    rng.shuffle(selected)
    out = resolve(spec['output'])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    payload = {'random_seed': spec['seed'], 'sampling': 'stratified by presence of annotated connectors', 'population': len(rows), 'strata': {'with_edges': len(with_edges), 'without_edges': len(without_edges)}, 'selected_count': len(selected), 'selected_with_edges': n_with, 'selected_without_edges': n_without, 'samples': selected}
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    nodes = [r['num_nodes'] for r in selected]
    edges = [r['num_edges'] for r in selected]
    print(f'population        : {len(rows)}')
    print(f'selected          : {len(selected)} (with edges {n_with}, without {n_without})')
    print(f'nodes per diagram : min {min(nodes)}, median {sorted(nodes)[len(nodes) // 2]}, mean {sum(nodes) / len(nodes):.1f}, max {max(nodes)}')
    print(f'edges per diagram : min {min(edges)}, mean {sum(edges) / len(edges):.1f}, max {max(edges)}')
    print(f'exif-rotated      : {sum((r['exif_rotated'] for r in selected))}')
    print(f'wrote {out}')
if __name__ == '__main__':
    main()
