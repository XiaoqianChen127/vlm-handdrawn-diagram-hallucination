# results/

Every number reported in the paper comes from a file in this directory. Nothing is
transcribed by hand.

## Files produced by the pipeline

| File | Produced by | Contents |
|---|---|---|
| `experiment_log.csv` | maintained by hand from run logs | every run including aborted ones, with resolution, seed, runtime, s/image, peak VRAM, JSON success and failure counts |
| `per_image_v3.csv` | `src/evaluate.py` | one row per diagram for the primary run: predicted/reference/matched counts at three criteria, tier counts, connector direction counts, EXIF flag |
| `per_image_v2.csv` | `src/evaluate.py` | same, for the run without EXIF correction (control arm of the ablation) |
| `per_image_512.csv` | `src/evaluate.py` | same, for the 512-px degradation condition |
| `table1_metrics.csv` | `src/evaluate.py` | headline metrics with intervals, units and the estimator used for each |
| `statistics_final.json` | `src/evaluate.py` | machine-readable summary plus the paired tests |
| `trocr_reference_text.json` | `src/trocr_reference.py` | TrOCR transcription of every annotated text region in the 50-diagram subset |
| `annotation_worklist_v3.csv` | `src/trocr_reference.py` | one row per predicted node with its anchor tier, reference string, category, and three blank columns for human judgement |
| `noise_correlation.csv` | `src/noise_features.py` | 20 Spearman tests with Bonferroni-adjusted p-values |
| `annotation_kappa.json` | `src/score_annotation.py` | text-error rate with interval, error-type breakdown, two kappas, error type by anchor category |
| `text_error_metrics.csv` | `src/score_annotation.py` | error rate with Wilson interval and per-category rates |
| `annotation_subset_metrics.csv` | `src/score_annotation.py` | structural metrics restricted to the same 50 annotated diagrams |
| `ablations.py` outputs: `ablations.json` | `src/ablations.py` | EXIF paired ablation, coordinate-scale negative control, neutral-placeholder control |
| `exif_ablation_paired.json` | `src/evaluate.py` | paired EXIF test detail |
| `resolution_paired.json` | `src/evaluate.py` | paired resolution test detail |
| `headline_metrics_ci.json` | `src/evaluate.py` | headline estimates with intervals, machine-readable |
| `noise_per_image.csv` | `src/noise_features.py` | four image-quality proxies and five outcomes, one row per diagram |
| `qwen25vl_3b_v3_outputs.json` | `src/inference.py` | raw generations, primary run (E04) |
| `qwen25vl_3b_v2_outputs.json` | `src/inference.py` | raw generations, uncorrected-EXIF control arm (E03) |
| `qwen25vl_3b_512_outputs.json` | `src/inference.py` | raw generations, 512-px condition (E06) |
| `qwen25vl_3b_neutral_directed_outputs.json` | `src/inference.py` | raw generations, neutral-placeholder control (E05) |

## Reading `table1_metrics.csv`

Three columns matter and are easy to get wrong:

- **`unit`** — whether the denominator is a node, an edge, or an image. Mixing them is the
  single most common error in this kind of audit.
- **`ci_method`** — node- and edge-level rates use a **cluster bootstrap over images**,
  because nodes inside one diagram are not independent. Per-image proportions use **Wilson
  score intervals**. A Wilson interval computed over 855 nodes from 198 diagrams would be
  about twice too narrow.
- **`numerator` / `denominator`** — stated for every rate so the definition can be checked
  without reading the code.

Two rows need care when quoting:

- `edge_precision_conditioned` and `edge_recall_conditioned` are **conditioned on node
  matching**: a predicted edge scores only if both endpoints map to nodes that were matched
  at IoU 0.5. With node precision at 0.371, the ceiling on edge precision is roughly
  0.371² ≈ 0.14 before any relation error is counted. These numbers therefore describe
  end-to-end structural recovery, **not** the model's ability to perceive a connector.
- `fabrication_candidate_rate_tierE` (0.163, 139/855) and `localisation_failure_rate_tierCD`
  (0.248, 212/855) come from the five-tier anchoring scheme over all 198 diagrams. Rows
  prefixed `subset_` are restricted to the 50 annotated diagrams and must not be quoted
  interchangeably with them. Do **not** substitute `1 - node_precision_iou05` for the
  fabrication rate: that figure (0.629) counts every imprecisely drawn box as an invented
  node and overstates fabrication by a factor of 3.9.
- Even tier E is an imperfect proxy. Human adjudication assigns `fabricated` to only 14 of 43
  tier-E candidates (precision 0.326), while 14 of all 28 fabrications occur inside boxes that
  did anchor (recall 0.500). See `fabrication_precision_of_tierE`, `fabrication_recall_of_tierE`
  and `error_type_by_category` in `annotation_kappa.json`.

## Human annotation (completed)

The reference annotations contain no text strings, so `text_error_rate` cannot be derived
automatically. It was obtained by human adjudication of `annotation_worklist_v3.csv`:

1. Each row was judged against the original image; `pred_bbox` marks the predicted location.
2. `human_correct` = 1 if the label matches the handwriting (punctuation, case and spacing
   differences tolerated), 0 otherwise.
3. Errors carry `error_type` in {`wrong_char`, `fabricated`, `language_switch`, `template_echo`}.
4. The full 50-diagram subset was re-annotated independently 23 hours later (`second_pass`).
5. Scored with `python src/score_annotation.py --config configs/config.yaml`.

Result: **text_error_rate 0.3431 [0.2814, 0.4106] (70/204)**, template echoes 24/228 excluded,
error types `wrong_char` 42 / `fabricated` 28 / `language_switch` 0,
**Cohen's kappa 0.901** (raw agreement 0.956, n=204 adjudicated labels).

Two kappa values are reported on purpose. Template echoes are decided by literal string
matching, so both passes agree by construction; including them yields 0.767 and inflates the
statistic. The echo-excluded value is the defensible test-retest figure.

### Files produced

| File | Content |
|---|---|
| `annotation_worklist_v3.csv` | 228 rows, both passes filled, with `pred_bbox` |
| `text_error_metrics.csv` | error rate + Wilson interval + per-category rates |
| `annotation_kappa.json` | both kappa values, error-type breakdown, error type by category |
| `annotation_subset_metrics.csv` | structural metrics restricted to the same 50 diagrams |

`annotation_subset_metrics.csv` exists because Table 1 covers 198 diagrams while the
annotation covers 50. Comparing rates across the two would mix populations, so the RQ3
comparison in the paper uses this file instead.

### Two coding-consistency rules enforced by the tooling

- Rows whose `category` is `PLACEHOLDER_ECHO` are forced to `human_correct=0`,
  `error_type=template_echo` at export. This is objective string matching, not a judgement,
  and allowing manual overrides silently changed the denominator once (24 -> 11).
- The second pass is never pre-filled. An earlier version of the annotation helper pre-filled
  both passes, which produced a spurious kappa of 0.0; see `AI_DISCLOSURE.md`.
