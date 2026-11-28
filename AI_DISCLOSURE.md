# AI Use Disclosure

Course: CPS 5801 Advanced Artificial Intelligence — Semester Research Project
Author: Xiaoqian Chen (Student ID 1663208)

## 1. Which tools were used

A conversational generative-AI assistant was used across the project. No AI tool was used to
generate, analyse or interpret experimental results in place of the author's own work; the model
outputs that constitute the data were produced by the open-weight VLMs named in `README.md`
running under the author's own scripts.

## 2. What it was used for

| Activity | AI-assisted? | How the output was checked |
|---|---|---|
| Choosing the research topic and research questions | No | Author-defined from the course topic list |
| Literature searching and reference metadata | Partly | **Every reference was opened and verified by the author** against Crossref / the publisher page before being cited; two venue errors found in AI-supplied metadata were corrected (POPE is EMNLP 2023, not NeurIPS; VALOR-Eval is Findings of ACL 2024, not NeurIPS) |
| Writing dataset-exploration scripts | Yes | Author ran them and inspected the printed dataset structure before relying on it |
| Writing inference / evaluation / plotting code | Yes, heavily | Author ran every script, inspected intermediate outputs, and manually verified 5 diagrams per matching rule to confirm the IoU pairing was correct |
| Debugging environment errors | Yes | Each fix was verified by re-running the failing step |
| Statistical design (cluster bootstrap, Wilson intervals, Bonferroni correction, paired Wilcoxon) | Discussed with AI, decided by author | Author confirmed the denominator of every reported rate against the raw CSVs |
| Manual annotation of text-transcription errors | **No** | Performed entirely by the author, twice, 23 h apart, over all 50 diagrams / 228 labels; test-retest kappa 0.901 |
| Interpretation of results and all conclusions | Author | AI drafts were rewritten after checking each number against `results/*.csv` |
| Language polishing of the report | Yes | Author verified all technical claims remained accurate after editing |

## 3. Which parts are entirely the author's own work

- The research design, including the decision to audit an existing VLM rather than train a model.
- Selection and validation of the hdFlowmind dataset; inspection of its XML schema; the finding
  that annotations carry no text strings, which forced the human-adjudication design.
- The stratified sampling scheme and the choice of a 200-diagram evaluation budget, with the
  sample size justified against published benchmarks rather than chosen arbitrarily.
- **All manual annotation**, including both passes used for the inter-rater agreement check.
- Every decision to re-run an experiment after a defect was found (EXIF orientation, coordinate
  scale, schema fields), and the decision to retract an earlier over-claim about fabricated edges.
- The interpretation of results, the limitations section, and all conclusions.

## 4. Errors introduced by AI assistance, and how they were caught

Disclosed because they materially affected results and because the author considers the detection
process part of the work:

1. **Prompt schema lacked a `directed` field**, so undirected mind-map links were forced into a
   directed representation. Detected by the instructor's feedback; fixed by adding the field.
2. **Prompt schema lacked a `bbox` field**, making IoU-based node matching impossible. Detected
   when the first evaluation attempt could not compute precision/recall; fixed by re-running
   inference with an extended schema.
3. **Schema example values were imitated by the model.** `"directed":true` was echoed for 100 %
   of connectors; `"exact handwritten text"` was echoed verbatim in 6.4 % of node labels. The
   first was tested with a neutral-placeholder control run; the second is reported as a separate
   error category and excluded from text-error rates.
4. **A hard-coded coordinate convention** ("long edge = 1000") was wrong; it appeared to work only
   because 1024 ≈ 1000. Detected when the 512-px condition produced near-zero IoU; verified by
   measuring per-image maximum coordinate values (median 802 vs 400).
5. **Missing `ImageOps.exif_transpose`**, so 23 diagrams were fed to the model rotated. Detected
   from a PIL crop error whose traceback was inconsistent with the annotation coordinates.
6. **An over-strict gold-edge attribution rule** initially yielded only ~106 reference edges
   instead of 423, inflating an apparent edge-fabrication rate to 90.9 %. The claim was retracted
   and re-derived after widening the attribution rule.
7. **Wilson intervals computed over nodes rather than images**, understating uncertainty.
   Replaced by a cluster bootstrap over images for all node- and edge-level rates.
8. **A single hard IoU cut-off classified localisation failures as fabrications** (46.1 % vs a
   corrected 18.9 %). Replaced by a five-tier anchoring scheme.
9. **A computed EXIF flag was never used.** `evaluate.py` derived `exif_flag` from the image but
   the returned record still read a non-existent `sample["exif_rotated"]`, so every diagram was
   silently flagged 0 and the paired ablation reported "no diagrams affected". Detected because
   the ablation printed an explicit error branch instead of an empty result; fixed by using the
   computed value and by failing loudly when the EXIF probe cannot read the image.
10. **The annotation helper pre-filled the second pass.** Placeholder rows were auto-filled in
    both passes, so `second_pass` contained 24 machine-generated values rather than human
    judgements. Because those values were constant, Cohen's kappa came out as exactly 0.0, which
    would have been misread as unreliable annotation and triggered a needless re-annotation of
    178 rows. Detected because the doubly-annotated count (24) equalled the placeholder-row count
    exactly. Fixed in three places: no second-pass pre-fill, auto-filled entries dropped when
    restoring local storage, and placeholder coding enforced at export.
11. **Placeholder coding was inconsistently applied.** Only 11 of 24 `PLACEHOLDER_ECHO` rows
    carried `error_type=template_echo`; the other 13 were scored as ordinary transcriptions,
    which lowered the reported error rate from 0.3431 to 0.3272. Detected by reconciling
    per-category counts against the known 24 placeholder rows; fixed by enforcing the coding at
    export and re-scoring. The corrected figure was verified by hand (70/204) before re-running.
12. **Two of the paper's own summary claims were initially imprecise, and one was retracted.**
    An early draft described the geometric fabrication rule as overstating fabrication "by a
    factor of two", then "by a factor of 1.4", both inferred from ratios of totals with different
    denominators. The error-type-by-category cross-tabulation later showed this framing was
    wrong: only 14 of 43 tier-E candidates are fabrications (precision 0.326), while 14 of all 28
    fabrications occur inside boxes that did anchor (recall 0.500). The rule therefore both
    over-flags and under-detects. The claim was replaced by the cross-tabulation itself, so the
    reader can verify it rather than rely on the summary. This is the second conclusion retracted
    during the project; both retractions came from finer accounting overturning coarser
    accounting, not from an algorithmic bug.

## 5. Verification statement

All numerical results reported in the paper and in `results/` were produced by the scripts in
`src/` from the author's own inference runs, and were re-read from the generated CSV/JSON files
before being written into any document. All cited references were personally opened and verified.
No result, citation or figure in this project was fabricated or taken from AI output without
verification.

## 6. Author's ability to explain the work

The author can explain, without reference to any AI tool: the dataset annotation schema and its
limitation; why the study is zero-shot and has no training split; the IoU matching rule and why
the threshold was chosen; the denominator of every reported metric; why edge-level rates are
conditioned on node matching; the purpose of each controlled check (EXIF ablation, neutral
placeholder, coordinate-scale negative control); and the reason each re-run was necessary.
