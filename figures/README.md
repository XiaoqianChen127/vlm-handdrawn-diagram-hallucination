# figures/

Six figures, each regenerated from `results/*.csv` by `src/make_figures.py`. They are never
edited by hand, so a figure cannot drift out of agreement with the tables.

```bash
python src/make_figures.py --config configs/config.yaml
```

Each figure is written as PNG (300 dpi) and PDF (vector). Palette is Okabe-Ito
(colour-blind safe); background white; every panel states its n and its error-bar definition.

| File | What it shows | Supports |
|---|---|---|
| `fig1_exif_paired_ablation` | Paired dot-and-line plot, 23 diagrams whose EXIF orientation differs from the annotation frame; rotated input vs corrected | Table 2; the protocol-validity argument |
| `fig2_matching_criteria` | Node agreement under four criteria (loose, IoU 0.3, IoU 0.5, recall) with per-image dots | The detection-vs-localisation distinction |
| `fig3_connector_direction` | Stacked composition of connector types, reference vs model | The direction-bias finding |
| `fig4_deviation_distributions` | Histograms of per-image node and edge count deviations | Systematic under-detection and edge over-production |
| `fig5_resolution_paired` | Four paired panels, 1024 px vs 512 px on the same 50 diagrams | The only causal evidence in the study |
| `fig6_noise_association` | Laplacian variance vs loose node agreement, log-x, with the confound annotated on the plot | RQ2, reported as an association only |

## Captions (paste into the paper)

**Figure 1.** Paired EXIF orientation ablation on the 23 diagrams whose embedded orientation
differs from the annotation coordinate frame. Each line is one diagram; dashed segments are
medians. Differences and p-values from Wilcoxon signed-rank tests with bootstrap confidence
intervals. Node count ratio rises from 0.684 to 0.904 (p = 0.00042) and node precision at
IoU 0.5 from 0.051 to 0.375 (p = 0.0016).

**Figure 2.** Node agreement under four matching criteria (n = 198 diagrams, 855 predicted
nodes). Bars are pooled rates; whiskers are 95 % cluster-bootstrap intervals over images;
dots are per-image values. The gap between loose agreement (0.723) and precision at IoU 0.5
(0.371) separates detection from localisation.

**Figure 3.** Connector direction composition. 36.2 % of reference connectors are undirected
(153 of 423); none of the 703 predicted connectors is. Fisher exact p = 8.7 × 10⁻⁷⁵. The
pattern is reproduced when the schema example is replaced by a neutral instruction
(171 of 171 connectors still directed), ruling out example imitation.

**Figure 4.** Per-image deviation in node and edge counts. Both distributions are shifted
away from zero: nodes are under-predicted in 51.0 % of diagrams and edges over-predicted in
66.7 %.

**Figure 5.** Paired resolution degradation on the same 50 diagrams. Reducing the long edge
from 1024 to 512 px lowers node count ratio (p = 0.038), node precision at IoU 0.5
(p < 0.001), loose agreement (p < 0.001) and predicted edges per image (p = 0.004).

**Figure 6.** Association between image high-frequency energy (Laplacian variance, log scale)
and loose node agreement, n = 198. Spearman ρ = −0.241, p = 6.1 × 10⁻⁴, Bonferroni-adjusted
p = 0.012 — the only one of 20 tests to survive correction. Because Laplacian variance rises
with stroke density as well as with sharpness, the sign cannot be read as evidence about blur.

## Before committing

The PNG and PDF files themselves are generated on the machine that runs the pipeline. Copy
them from `figures/` after running `src/make_figures.py`; they are not produced by the
repository checkout alone.
