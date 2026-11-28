#!/usr/bin/env bash

set -euo pipefail

CONFIG="${1:-configs/config.yaml}"

echo "== 1/7 validate dataset and build index =="
python src/preprocessing.py --config "$CONFIG"

echo "== 2/7 stratified sampling (seed 42) =="
python src/sampling.py --config "$CONFIG"

echo "== 3/7 primary inference: 1024 px, zero-shot =="
python src/inference.py --config "$CONFIG"

echo "== 4/7 paired degradation condition: 512 px on the same 50 diagrams =="
python src/inference.py --config "$CONFIG" --long-edge 512 \
    --output results/qwen25vl_3b_512_outputs.json --limit 50

echo "== 5/7 evaluate (metrics, intervals, paired tests) =="
python src/evaluate.py --config "$CONFIG" \
    --compare results/qwen25vl_3b_512_outputs.json --compare-tag 512

echo "== 6/7 TrOCR reference transcriptions + annotation worklist =="
python src/trocr_reference.py --config "$CONFIG"

echo "== 7/7 noise proxies, associations and figures =="
python src/noise_features.py --config "$CONFIG"
python src/make_figures.py --config "$CONFIG"

echo
echo "Done. Headline metrics: results/table1_metrics.csv"
echo "Figures:               figures/"
echo "Human annotation:      results/annotation_worklist_v3.csv (see results/README.md)"
