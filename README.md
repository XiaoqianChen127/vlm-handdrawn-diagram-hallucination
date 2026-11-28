# VLM Hallucination in Parsing Hand-drawn Mind Maps and Flowcharts

An empirical audit of how a vision-language model parses **real hand-drawn** mind maps and
flowcharts: which structural elements it fabricates, omits, mis-connects or mis-transcribes,
and how those errors relate to image quality.

**This project performs no training and no fine-tuning.** Every model is used off-the-shelf
under a zero-shot protocol. That is why there is no `train.py` in `src/` — its absence is a
design consequence, not an omission. The components required by the assignment map onto this
project as follows:

| Assignment component | This project |
|---|---|
| data preparation | `src/preprocessing.py`, `src/sampling.py` |
| training | **not applicable** — zero-shot inference study |
| inference | `src/inference.py` |
| evaluation | `src/evaluate.py`, `src/trocr_reference.py`, `src/noise_features.py` |
| configuration | `configs/config.yaml` |
| utilities | `src/utils.py` |

---

## 1. Research problem

VLMs are increasingly used to digitise classroom blackboards, hand-drawn mind maps and
flowcharts. Published evaluations of diagram understanding, however, are dominated by neat,
machine-generated or paper-quality figures, while hallucination benchmarks are dominated by
natural photographs. Real hand-drawn diagrams — photographed at an angle, with erasures,
broken strokes, overlapping text and uneven layout — sit in the gap between the two literatures.

**Research questions**

1. Under a unified zero-shot protocol, what proportion of a VLM's parsed output consists of
   fabricated nodes, omitted nodes, incorrect connections, and text-transcription errors?
2. Which measurable image properties are associated with higher hallucination rates?
3. How do structural hallucinations (counted over nodes and edges) differ in incidence from
   textual hallucinations (counted over text instances)?

## 2. Repository structure

```
.
├── README.md                  this file
├── requirements.txt           pinned dependencies
├── LICENSE                    MIT
├── .gitignore
├── AI_DISCLOSURE.md           what generative AI was used for, and what was not
├── configs/
│   └── config.yaml            single source of truth for all experimental parameters
├── data/
│   └── README.md              how to obtain and lay out hdFlowmind
├── src/
│   ├── preprocessing.py       unzip / validate images and XML annotations
│   ├── sampling.py            stratified random selection of the evaluation set
│   ├── inference.py           zero-shot VLM inference, resumable
│   ├── evaluate.py            gold parsing, IoU matching, metrics, confidence intervals
│   ├── ablations.py           EXIF paired ablation + two negative controls
│   ├── trocr_reference.py     TrOCR reference transcriptions + annotation worklist
│   ├── score_annotation.py    text-error rate, two kappas, same-subset structural metrics
│   ├── noise_features.py      image-quality proxies and Spearman correlations
│   ├── make_figures.py        fig1-fig6 (PNG 300 dpi + PDF vector)
│   └── utils.py               shared XML / geometry / statistics helpers
├── scripts/
│   └── run_all.sh             the full chain in order
├── results/
│   ├── table1_metrics.csv     36 headline metrics with confidence intervals
│   ├── experiment_log.csv     every run, including the two aborted attempts
│   └── README.md              what each file contains and how it was produced
└── figures/
    └── README.md              figure list and captions
```

Datasets and model weights are **not** committed (see `data/README.md`).

### 2.1 Module map

Source files carry **no inline comments or docstrings**. Every module, entry point and
output is documented here and in section 15, so the code can be read top to bottom
without decoding annotations. Total source: 1,259 lines across 10 modules.

| Module | Lines | Entry point | Reads | Writes |
|---|---|---|---|---|
| `utils.py` | 209 | imported by all others | config, XML, images | — |
| `preprocessing.py` | 72 | `main()` | dataset root | `data/dataset_index.csv` |
| `sampling.py` | 52 | `main()` | dataset index | `data/selected_samples.json` |
| `inference.py` | 109 | `main()` | samples, model dir | `results/qwen25vl_3b_v3_outputs.json` |
| `evaluate.py` | 153 | `main()` | outputs, XML, images | `per_image_*.csv`, `table1_metrics.csv`, `statistics_final.json` |
| `ablations.py` | 159 | `main()` | v2/v3/512/neutral outputs | `ablations.json`, paired-test JSONs |
| `trocr_reference.py` | 141 | `main()` | samples, outputs, TrOCR | `trocr_reference_text.json`, `annotation_worklist_v3.csv` |
| `score_annotation.py` | 117 | `main()` | filled worklist, per-image CSV | `text_error_metrics.csv`, `annotation_kappa.json`, `annotation_subset_metrics.csv` |
| `noise_features.py` | 77 | `main()` | images, per-image CSV | `noise_per_image.csv`, `noise_correlation.csv` |
| `make_figures.py` | 170 | `main()` | result CSVs/JSONs | `figures/fig1..fig6.{png,pdf}` |

Key functions in `utils.py`, in the order they are used:

| Function | Purpose |
|---|---|
| `load_config`, `resolve` | read YAML; resolve every path relative to the repository root |
| `open_image` | open, apply EXIF orientation, convert to RGB, resize to the configured long edge |
| `parse_annotation` | read Pascal-VOC-style XML into shapes, text regions and connectors |
| `attribute_endpoints` | derive the reference edge set from arrow endpoint coordinates |
| `normalise_bbox` | convert a model-emitted box to 0-1 fractions using the inference resolution |
| `iou`, `match_nodes` | axis-aligned overlap; one-to-one greedy assignment in descending IoU |
| `anchor_tier` | five-tier anchoring; only tier E is a fabrication candidate |
| `wilson` | Wilson score interval, unit = one image |
| `cluster_bootstrap` | 95% interval resampling images, for node- and edge-level ratios |
| `paired_test` | Wilcoxon signed-rank plus bootstrap CI on the mean paired difference |

## 3. Hardware

| Item | Value |
|---|---|
| Course-specified GPU | NVIDIA RTX A5000 (24 GB) |
| GPU actually used | NVIDIA Tesla T4 (16 GB), Google Colab free tier |
| Peak VRAM measured | 7.0 GB (Qwen2.5-VL-3B, float16, 1024-px long edge) |
| CPU / RAM | Colab default (2 vCPU, 12.7 GB) |
| Disk | ~30 GB free for dataset + weights |

No course GPU allocation was available to the author. The configuration was therefore
validated on a T4. Because peak usage is 7.0 GB, **the same configuration runs unchanged on
the course-provided RTX A5000 (24 GB)**; no parameter in `configs/config.yaml` needs editing.

A larger variant was attempted first and failed — see `results/experiment_log.csv` run `E01`.

## 4. Software requirements

- Python 3.10+ (developed on 3.13)
- CUDA 12.x
- ~30 GB disk (7 GB model + ~2 GB dataset + outputs)

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If your CUDA build differs, install PyTorch first, then the rest:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Tested on Python 3.13, CUDA 12.x, Google Colab Tesla T4 (16 GB). `requirements.txt` lists
lower bounds only and carries no comments. For the annotation-scoring stage alone, only
`numpy`, `PyYAML` and `scikit-learn` are needed — no GPU, no dataset, no model weights.

## 5. Dataset

**hdFlowmind** (from *Flowmind2Digital*), 1,776 hand-drawn mind maps and flowcharts with
XML annotations.

- Hugging Face: `caijanfeng/hdflowmind`
- Paper: arXiv [2401.03742](https://arxiv.org/abs/2401.03742)

```bash
huggingface-cli download caijianfeng/hdflowmind --repo-type dataset --local-dir data/hdflowmind
```

Expected layout — see `data/README.md` for the full description, including the annotation
schema and one critical limitation (annotations contain **no text strings**).

## 6. Models

| Role | Model | Identifier | Size |
|---|---|---|---|
| Main VLM | Qwen2.5-VL-3B-Instruct | `Qwen/Qwen2.5-VL-3B-Instruct` | ~7 GB |
| Text baseline | TrOCR (handwritten, large) | `microsoft/trocr-large-handwritten` | ~2.3 GB |

```bash
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen2.5-VL-3B-Instruct
hf download microsoft/trocr-large-handwritten --local-dir models/trocr-large-handwritten
```

## 7. Reproduce

```bash
python src/preprocessing.py  --config configs/config.yaml
python src/sampling.py       --config configs/config.yaml
python src/inference.py      --config configs/config.yaml                 # 1024 px, ~64 min on T4
python src/inference.py      --config configs/config.yaml --long-edge 512 # degradation condition
python src/evaluate.py       --config configs/config.yaml
python src/trocr_reference.py --config configs/config.yaml
python src/noise_features.py --config configs/config.yaml
python src/make_figures.py   --config configs/config.yaml
```

Or `bash scripts/run_all.sh`.

Expected wall-clock on one NVIDIA Tesla T4 (16 GB), measured:

| Stage | Duration |
|---|---|
| preprocessing + sampling | ~3 min |
| inference, 1024 px, 200 diagrams | ~64 min (peak VRAM 7.0 GB, 19.10 s/diagram) |
| inference, 512 px, 50 diagrams | ~13 min |
| evaluate | ~2 min |
| ablations | ~1 min |
| TrOCR reference + worklist | ~1 min |
| score annotation (after human labelling) | seconds |
| noise features + figures | ~2 min |

Every stage is **resumable**: inference writes partial results every 10 images and skips
images already present in the output file, so an interrupted run continues where it stopped.

Three stages need inputs that are not produced by the chain itself:

```bash
python src/ablations.py --config configs/config.yaml
python src/trocr_reference.py --config configs/config.yaml --worklist-only
python src/score_annotation.py --config configs/config.yaml --per-image results/per_image_v3.csv
```

`ablations.py` needs the v2 (uncorrected-EXIF) and neutral-placeholder output files.
`--worklist-only` reuses an existing `trocr_reference_text.json` instead of re-running TrOCR.
`score_annotation.py` needs the worklist with `human_correct` filled by hand.

## 8. Reported results

Headline numbers live in `results/table1_metrics.csv` and are reproduced in
`results/README.md`. Summary (Qwen2.5-VL-3B, zero-shot, 1024-px long edge, 198 diagrams):

| Metric | Estimate | 95% CI |
|---|---|---|
| Loose node agreement (IoU ≥ 0.2 or centre-in-padded-box) | 0.723 | [0.680, 0.766] |
| Node precision @ IoU 0.5 | 0.371 | [0.320, 0.423] |
| Node recall @ IoU 0.5 | 0.308 | [0.264, 0.354] |
| Per-image node under-detection | 0.510 | [0.441, 0.579] |
| Per-image edge over-prediction | 0.667 | [0.598, 0.729] |
| Undirected connectors in reference vs model output | 0.362 vs **0.000** | Fisher p = 8.7e-75 |
| Text-transcription error (50-diagram subset, human adjudicated) | 0.3431 | [0.2814, 0.4106] |
| Test-retest Cohen's kappa, template echoes excluded | 0.901 | raw agreement 0.956, n = 204 |

Human adjudication also showed that geometric anchoring is a poor proxy for fabrication.
Cross-tabulating error type against anchor category (`error_type_by_category` in
`results/annotation_kappa.json`): only 14 of 43 tier-E candidates are fabrications
(precision 0.326), while 14 of all 28 fabrications occur inside boxes that did anchor
(recall 0.500). Localisation and content fabrication are close to independent failure modes.

Two controlled checks are included because both changed the conclusions:

- **EXIF orientation ablation** (paired, n = 23): node precision @0.5 rises 0.051 -> 0.375,
  Wilcoxon p = 0.0016.
- **Resolution degradation** (paired, n = 50, 1024 -> 512 px): node count ratio 0.866 -> 0.767,
  p = 0.038; predicted edges per image 3.72 -> 3.10, p = 0.0035.

## 9. Preprocessing correctness — read before reproducing

Three decisions materially change the numbers, and **all three fail silently**: reproducing
them incorrectly does not raise an error, it just degrades the metrics.

1. **EXIF orientation.** Captured diagrams carry an EXIF orientation tag and PIL does *not*
   apply it in `Image.open`. 23 of 198 evaluated diagrams have `Orientation != 1` while the
   annotations are written in the upright frame. Without `ImageOps.exif_transpose` the model is
   shown a sideways or upside-down image. `src/inference.py` and `src/utils.py` always apply it.

2. **Bounding-box coordinate scale.** The prompt requests coordinates normalised to 0–1000.
   **The model does not comply**: it emits absolute pixel coordinates in the *resized input*
   frame, so the scale must be recovered from the inference resolution, not assumed. Measured
   per-image maximum coordinate: median 802 at 1024 px, median 400 at 512 px — exactly
   proportional. Assuming a fixed 1000 denominator works at 1024 px (2.4 % error, absorbed by
   the IoU threshold) and collapses IoU to near zero at 512 px. `src/evaluate.py` derives the
   denominator per image from the configured long edge.

3. **Model residency within one session.** Reloading a 7 GB model into a live kernel without
   releasing the previous reference exhausts VRAM and triggers silent CPU offloading:
   15 s/image becomes 88 s/image. `src/inference.py` deletes prior references and calls
   `torch.cuda.empty_cache()` before loading.

Two further prompt-level artefacts were detected and are reported rather than hidden:

- The schema example originally contained `"directed":true`. A control run with a neutral
  placeholder instruction still produced `directed=true` for 171/171 connectors, so the
  direction bias is model behaviour, not example imitation.
- The schema example contained `"text":"exact handwritten text"`. **6.4 % of predicted node
  labels reproduce that placeholder verbatim.** These are excluded from text-error rates and
  reported separately as an instruction-following failure, not a visual hallucination.

## 10. Matching and scoring protocol

- Predicted nodes are matched to annotated shapes by axis-aligned IoU, one-to-one greedy
  assignment in descending IoU, threshold 0.5. Looser criteria (IoU ≥ 0.3; IoU ≥ 0.2 **or**
  centre inside a 10 %-padded box) are reported separately to distinguish *detection* from
  *localisation*.
- Reference connectors are **not** annotated as node pairs. They are derived by attributing each
  arrow endpoint to the smallest enclosing region (shapes plus text regions, 25 % padding) with
  a nearest-centre fallback within 12 % of the image diagonal. The reference edge set is
  therefore a derived quantity and edge-level rates inherit this uncertainty.
- **Edge-level rates are conditioned on node matching** and are not a standalone measure of
  relation-parsing ability: a predicted edge scores only if both endpoints map to matched nodes.
- Node- and edge-level intervals use a **95 % cluster bootstrap over images** (10,000 resamples,
  seed 42), because multiple nodes inside one diagram are not independent draws. Per-image
  proportions use Wilson score intervals.
- A tiered anchor scheme separates localisation failure from fabrication:
  `A IoU≥0.5`, `B 0.3–0.5`, `C centre-in-box`, `D weak overlap`, `E unsupported`.
  Only tier E is treated as a fabrication candidate. Using a single hard IoU 0.3 cut-off
  misclassified 26 % of nodes as fabricated.

## 11. Attribution

| Component | Origin |
|---|---|
| hdFlowmind dataset and its XML schema | Liu et al., *Flowmind2Digital*, arXiv 2401.03742 |
| Qwen2.5-VL-3B-Instruct weights | Alibaba Qwen team, Hugging Face |
| TrOCR-large-handwritten weights | Microsoft, Hugging Face |
| `transformers`, `qwen-vl-utils`, `bitsandbytes`, `opencv-python`, `scipy`, `matplotlib` | respective open-source projects, see `requirements.txt` |
| All experiment design, prompting, evaluation code, annotation and analysis | the author |
| AI-assisted portions | see `AI_DISCLOSURE.md` |

No third-party repository was forked or vendored. All code in `src/` was written for this
project; library APIs are used as documented.

## 12. Known limitations

See §Limitations in the accompanying paper. The three that most affect reproduction:

1. Reference annotations contain **no text strings**, so text-transcription errors cannot be
   scored automatically and require human adjudication (`results/annotation_worklist_v3.csv`).
2. TrOCR-large-handwritten is trained on English handwriting; on the Chinese-language diagrams
   in this dataset its reference transcriptions are unreliable and are used only as a prompt for
   human review, never as ground truth.
3. The observational noise analysis is weak: of 20 Spearman tests under Bonferroni correction
   (α = 0.0025) only one survives. Causal claims rest on the controlled resolution experiment.

## 13. AI disclosure

See [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md).

## 14. License

MIT — see [`LICENSE`](LICENSE). Model weights and the dataset retain their own upstream licences.

## 15. Configuration reference

`configs/config.yaml` is the single source of truth. It carries no comments; every key is
documented below. No value is machine-specific.

| Key | Value | Meaning |
|---|---|---|
| `data.dataset_root` | `data/hdflowmind` | relative to repository root |
| `data.splits` | train, validation, test | real photographed diagrams |
| `data.exclude_splits` | simple | small machine-like images, out of scope |
| `data.min_shapes` | 2 | drop diagrams with fewer than two shape nodes |
| `sampling.n_total` | 200 | follows MHaluBench (200 instances per task) |
| `sampling.n_with_edges` | 150 | stratum with at least one annotated connector |
| `sampling.n_without_edges` | 50 | stratum where connector fabrication is observable |
| `sampling.seed` | 42 | fixed across sampling, inference and bootstrap |
| `inference.model_id` | `Qwen/Qwen2.5-VL-3B-Instruct` | 7B exceeds T4 memory; see section 3 |
| `inference.long_edge` | 1024 | 512 for the paired degradation condition |
| `inference.dtype` | float16 | no quantisation; `bitsandbytes` unavailable |
| `inference.max_new_tokens` | 2048 | schema output budget |
| `inference.temperature` | 0.1 | near-greedy, single run per condition |
| `inference.top_p` | 0.9 | |
| `inference.apply_exif_transpose` | true | **must stay true**; see section 9.1 |
| `inference.save_every` | 10 | resumable checkpoint interval |
| `evaluation.iou_threshold` | 0.5 | primary matching criterion |
| `evaluation.iou_secondary` | 0.2, 0.3 | threshold-sensitivity criteria |
| `evaluation.centre_pad` | 0.10 | padding for the centre-containment criterion |
| `evaluation.endpoint_pad` | 0.25 | padding when attributing arrow endpoints |
| `evaluation.nearest_centre_frac` | 0.12 | fallback radius, fraction of image diagonal |
| `evaluation.bootstrap_iters` | 10000 | cluster-bootstrap resamples |
| `annotation.subset_size` | 50 | diagrams taken for human adjudication |
| `annotation.kappa_second_pass` | 15 | minimum doubly-annotated rows for kappa |
| `annotation.min_anchor_iou` | 0.3 | worklist anchoring, deliberately looser than 0.5 |
| `noise.proxies` | lap_var, ink_coverage, edge_density, megapixel | four automatic image-quality proxies |
| `noise.outcomes` | rel_node_err, under_detect, node_p05, loose, edge_excess | five outcomes -> 20 tests |
| `noise.correction` | bonferroni | alpha = 0.05 / 20 = 0.0025 |
| `figures.dpi` | 300 | print resolution |
| `figures.formats` | png, pdf | raster plus vector |
| `figures.palette` | okabe_ito | colour-blind safe |
