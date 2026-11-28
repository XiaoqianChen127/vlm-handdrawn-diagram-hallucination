from __future__ import annotations
import csv
import os
from typing import Any, Iterable, Sequence
import numpy as np
import yaml
from PIL import Image, ImageOps
SHAPE_TYPES = {'rectangle', 'circle', 'parallelogram', 'diamonds', 'hexagon', 'long_oval', 'trapezoid', 'triangle'}
TEXT_TYPE = 'text'
DIRECTED_TYPES = {'arrow'}
UNDIRECTED_TYPES = {'double_arrow', 'line'}
POINT_TYPES = {'point_from', 'point_to'}
PLACEHOLDER_TEXTS = {'exact handwritten text', 'the text content of this node', 'rectangle', 'mindmap or flowchart', 'flowchart', 'mindmap', '[x1,y1,x2,y2]', 'x1', 'n1', 'label', '...'}

def load_config(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as fh:
        return yaml.safe_load(fh)

def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(repo_root(), path)

def open_image(path: str, long_edge: int | None=None, exif: bool=True) -> Image.Image:
    img = Image.open(path)
    if exif:
        img = ImageOps.exif_transpose(img)
    img = img.convert('RGB')
    if long_edge:
        w, h = img.size
        scale = long_edge / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img

def _bndbox(node) -> list[float]:
    box = node.find('bndbox')
    return [float(box.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')]

def _property(node, key: str) -> float | None:
    props = node.find('properties')
    if props is None:
        return None
    for item in props.findall('property'):
        if item.find('key').text == key:
            return float(item.find('value').text)
    return None

def parse_annotation(xml_path: str) -> dict[str, Any]:
    import xml.etree.ElementTree as ET
    root = ET.parse(xml_path).getroot()
    shapes, texts, connectors = ([], [], [])
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name in SHAPE_TYPES:
            shapes.append({'type': name, 'box': _bndbox(obj)})
        elif name == TEXT_TYPE:
            texts.append(_bndbox(obj))
        elif name in DIRECTED_TYPES or name in UNDIRECTED_TYPES:
            connectors.append({'directed': name in DIRECTED_TYPES, 'from': (_property(obj, 'x_from'), _property(obj, 'y_from')), 'to': (_property(obj, 'x_to'), _property(obj, 'y_to'))})
    return {'width': float(root.find('size/width').text), 'height': float(root.find('size/height').text), 'shapes': shapes, 'texts': texts, 'connectors': connectors}

def attribute_endpoints(ann: dict, pad: float=0.25, nearest_frac: float=0.12) -> list[tuple[int, int, bool]]:
    shapes = [s['box'] for s in ann['shapes']]
    regions = [('shape', b) for b in shapes] + [('text', b) for b in ann['texts']]
    if not regions:
        return []
    w, h = (ann['width'], ann['height'])
    diagonal = (w * w + h * h) ** 0.5

    def owner(point) -> int | None:
        px_coord, py_coord = point
        if px_coord is None or py_coord is None:
            return None
        best, best_area = (None, float('inf'))
        for idx, (kind, box) in enumerate(regions):
            dx = (box[2] - box[0]) * pad
            dy = (box[3] - box[1]) * pad
            if box[0] - dx <= px_coord <= box[2] + dx and box[1] - dy <= py_coord <= box[3] + dy:
                area = (box[2] - box[0]) * (box[3] - box[1])
                if kind == 'shape' or best is None:
                    if area < best_area:
                        best, best_area = (idx, area)
        if best is not None:
            return best
        nearest, best_dist = (None, float('inf'))
        for idx, (_, box) in enumerate(regions):
            cx, cy = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            dist = ((cx - px_coord) ** 2 + (cy - py_coord) ** 2) ** 0.5
            if dist < best_dist:
                nearest, best_dist = (idx, dist)
        return nearest if best_dist < nearest_frac * diagonal else None
    edges = []
    for conn in ann['connectors']:
        a, b = (owner(conn['from']), owner(conn['to']))
        if a is None or b is None or a == b:
            continue
        edges.append((a, b, conn['directed']))
    return edges

def normalise_bbox(bbox: Sequence[float], width: float, height: float, long_edge: int) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if max(bbox) <= 1.0:
        return [float(v) for v in bbox]
    scale = long_edge / max(width, height)
    resized_w, resized_h = (int(width * scale), int(height * scale))
    if resized_w <= 0 or resized_h <= 0:
        return None
    return [bbox[0] / resized_w, bbox[1] / resized_h, bbox[2] / resized_w, bbox[3] / resized_h]

def gold_boxes_norm(ann: dict) -> list[list[float]]:
    w, h = (ann['width'], ann['height'])
    return [[b[0] / w, b[1] / h, b[2] / w, b[3] / h] for b in [s['box'] for s in ann['shapes']]]

def iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def match_nodes(pred_boxes: list, gold_boxes: list, threshold: float, centre_pad: float=0.0, allow_centre: bool=False) -> dict[int, int]:
    candidates = []
    for pi, pb in enumerate(pred_boxes):
        if pb is None:
            continue
        cx, cy = ((pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2)
        for gi, gb in enumerate(gold_boxes):
            score = iou(pb, gb)
            ok = score >= threshold
            if allow_centre and (not ok):
                dx = (gb[2] - gb[0]) * centre_pad
                dy = (gb[3] - gb[1]) * centre_pad
                ok = gb[0] - dx <= cx <= gb[2] + dx and gb[1] - dy <= cy <= gb[3] + dy
            if ok:
                candidates.append((score, pi, gi))
    candidates.sort(reverse=True)
    used_pred, used_gold, mapping = (set(), set(), {})
    for _, pi, gi in candidates:
        if pi in used_pred or gi in used_gold:
            continue
        used_pred.add(pi)
        used_gold.add(gi)
        mapping[pi] = gi
    return mapping

def anchor_tier(best_iou: float, centre_inside: bool, iou_hi: float=0.5, iou_lo: float=0.3) -> str:
    if best_iou >= iou_hi:
        return 'A_iou>=0.5'
    if best_iou >= iou_lo:
        return 'B_iou_0.3-0.5'
    if centre_inside:
        return 'C_centre_ok'
    if best_iou >= 0.1:
        return 'D_weak_overlap'
    return 'E_unsupported'

def wilson(k: int, n: int, z: float=1.96) -> tuple[float, float, float]:
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))

def cluster_bootstrap(num: Iterable[float], den: Iterable[float], iters: int=10000, seed: int=42) -> tuple[float, float, float]:
    num = np.asarray(list(num), dtype=float)
    den = np.asarray(list(den), dtype=float)
    if den.sum() == 0 or len(num) == 0:
        return (0.0, 0.0, 0.0)
    observed = float(num.sum() / den.sum())
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(iters):
        idx = rng.integers(0, len(num), len(num))
        d = den[idx].sum()
        if d > 0:
            draws.append(num[idx].sum() / d)
    if not draws:
        return (observed, observed, observed)
    draws = np.asarray(draws)
    return (observed, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))

def paired_test(a: Sequence[float], b: Sequence[float], seed: int=42) -> dict:
    from scipy.stats import wilcoxon
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = (a[keep], b[keep])
    diff = b - a
    if len(diff) < 6:
        return {'n': int(len(diff)), 'a': None, 'b': None, 'delta': None, 'ci': None, 'p': None, 'worse': 0, 'better': 0, 'equal': 0}
    p_value = float(wilcoxon(b, a)[1]) if np.any(diff != 0) else float('nan')
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(10000)])
    return {'n': int(len(diff)), 'a': round(float(a.mean()), 4), 'b': round(float(b.mean()), 4), 'delta': round(float(diff.mean()), 4), 'ci': [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)], 'p': round(p_value, 6), 'worse': int((diff < 0).sum()), 'better': int((diff > 0).sum()), 'equal': int((diff == 0).sum())}

def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def normalise_text(value: Any) -> str:
    return ''.join((ch for ch in str(value).lower() if ch.isalnum()))
