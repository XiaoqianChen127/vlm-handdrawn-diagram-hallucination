# Dataset: hdFlowmind

## Source

| Field | Value |
|---|---|
| Name | hdFlowmind (released with *Flowmind2Digital*) |
| Hugging Face | `caijanfeng/hdflowmind` |
| Paper | Liu et al., *Flowmind2Digital: The First Comprehensive Flowmind Recognition and Conversion Approach*, arXiv [2401.03742](https://arxiv.org/abs/2401.03742) |
| Size | 1,776 images + 1,776 XML annotations (~2 GB compressed) |
| Licence | see the upstream repository; **not redistributed here** |

## Download

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download caijanfeng/hdflowmind --repo-type dataset --local-dir data/hdflowmind
```

If the download is slow, set a mirror first:

```bash
export HF_ENDPOINT=https://hf-mirror.com     # Linux / macOS
set HF_ENDPOINT=https://hf-mirror.com        # Windows cmd
```

## Expected directory structure

```
data/hdflowmind/
├── simple/          485 pairs — small synthetic/简化 diagrams, EXCLUDED from this study
│   ├── images/      1211_0001.jpg …  (512×512 or 768×768)
│   └── annotations/ 1211_0001.xml …
├── train/           775 pairs — real photographed hand-drawn diagrams
│   ├── images/      0109_0001.jpg …
│   └── annotations/ 0109_0001.xml …
├── validation/      258 pairs
└── test/            258 pairs
```

Real hand-drawn photographs total **1,291** (train + validation + test). The `simple/` split is
excluded because those images are small, clean and machine-like, and therefore do not exhibit the
hand-drawn noise this study is about.

## Annotation schema (Pascal-VOC style XML)

```xml
<annotation>
  <filename>1212_0296.jpg</filename>
  <size><width>2408</width><height>3216</height><depth>3</depth></size>
  <object>
    <name>rectangle</name>              <!-- shape, text, arrow, double_arrow, line, point_* -->
    <bndbox><xmin>1353</xmin><ymin>651</ymin><xmax>1638</xmax><ymax>798</ymax></bndbox>
    <properties>                        <!-- arrows only -->
      <property><key>x_from</key><value>1576</value></property>
      <property><key>y_from</key><value>1864</value></property>
      <property><key>x_to</key><value>1197</value></property>
      <property><key>y_to</key><value>1690</value></property>
    </properties>
  </object>
</annotation>
```

Object types observed across the whole dataset:

| `name` | Count | Role in this study |
|---|---|---|
| `text` | 6,360 | text region bounding box (**no string content**) |
| `arrow` | 3,309 | directed connector, carries endpoint coordinates |
| `rectangle` | 2,289 | node shape |
| `line` | 1,358 | undirected connector |
| `circle` | 1,116 | node shape |
| `parallelogram` | 758 | node shape |
| `double_arrow` | 709 | bidirectional connector |
| `triangle` | 671 | node shape |
| `diamonds` | 628 | node shape |
| `hexagon` | 607 | node shape |
| `long_oval` | 545 | node shape |
| `trapezoid` | 512 | node shape |
| `point_from` / `point_to` | 172 each | arrow endpoint markers |

## Two limitations that shape the evaluation design

1. **No text ground truth.** `text` objects carry a bounding box only — the written string is
   never recorded. Text-transcription errors therefore cannot be scored automatically and require
   human adjudication (`src/trocr_reference.py` produces the worklist; TrOCR output is a *prompt
   for review*, not ground truth).

2. **Connectors are not annotated as node pairs.** Arrows carry raw endpoint coordinates, and
   those endpoints frequently fall outside every shape box (the arrow's own `bndbox` covers only
   the arrowhead). Reference edges must therefore be *derived* by attributing each endpoint to a
   region — see `src/utils.py: attribute_endpoints()`. Edge-level metrics inherit the uncertainty
   of this derivation, which is disclosed in the paper.

## Coordinate frames — a reproduction trap

The XML `<size>` and all box coordinates are expressed in the **upright** image frame. Many
photographs carry an EXIF `Orientation` tag of 3, 6 or 8, so `PIL.Image.open(...).size` returns
**transposed** dimensions and the pixel array is rotated. In this dataset 23 of 198 evaluated
diagrams are affected. Always apply `PIL.ImageOps.exif_transpose` before using an image, or
annotations and pixels will disagree.
