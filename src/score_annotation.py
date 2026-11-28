from __future__ import annotations
import argparse
import csv
import json
import os
from utils import cluster_bootstrap, load_config, resolve, wilson, write_csv
VALID_ERROR_TYPES = {'wrong_char', 'fabricated', 'language_switch', 'template_echo'}

def main() -> None:
    parser = argparse.ArgumentParser(description="Score the human annotation: error rate, two kappas, same-subset metrics.")
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--worklist', default=None)
    parser.add_argument('--per-image', default=None, help='per-image CSV used to restrict structural metrics to the annotated diagrams')
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    path = args.worklist or resolve(cfg['annotation']['output'])
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found - run src/trocr_reference.py first')
    with open(path, encoding='utf-8-sig') as fh:
        rows = list(csv.DictReader(fh))
    annotated = [r for r in rows if str(r.get('human_correct', '')).strip() != '']
    print(f'worklist rows {len(rows)} | annotated {len(annotated)}')
    if not annotated:
        raise SystemExit('no rows annotated yet - fill the human_correct column first')
    echoes = [r for r in annotated if str(r.get('error_type', '')).strip().lower() == 'template_echo']
    scored = [r for r in annotated if r not in echoes]
    errors = [r for r in scored if str(r['human_correct']).strip() == '0']
    rate, lo, hi = wilson(len(errors), len(scored))
    breakdown: dict[str, int] = {}
    for row in errors:
        key = str(row.get('error_type', '')).strip().lower() or 'unspecified'
        breakdown[key] = breakdown.get(key, 0) + 1
    unknown = [k for k in breakdown if k not in VALID_ERROR_TYPES and k != 'unspecified']
    if unknown:
        print(f'  ! unknown error_type values: {unknown} (expected one of {sorted(VALID_ERROR_TYPES)})')
    categories: dict[str, dict] = {}
    for row in scored:
        cat = row.get('category', '')
        bucket = categories.setdefault(cat, {'n': 0, 'errors': 0})
        bucket['n'] += 1
        bucket['errors'] += int(str(row['human_correct']).strip() == '0')
    paired = [(str(r['human_correct']).strip(), str(r['second_pass']).strip()) for r in rows if str(r.get('second_pass', '')).strip() != '' and str(r.get('human_correct', '')).strip() != '']
    kappa = agreement = None
    if len(paired) >= 10:
        from sklearn.metrics import cohen_kappa_score
        first = [p[0] for p in paired]
        second = [p[1] for p in paired]
        agreement = sum((1 for a, b in paired if a == b)) / len(paired)
        kappa = float(cohen_kappa_score(first, second))
        label = 'almost perfect' if kappa >= 0.81 else 'substantial' if kappa >= 0.61 else 'moderate' if kappa >= 0.41 else 'LOW - tighten the coding rules'
        print(f"\nsecond pass: n={len(paired)} | raw agreement={agreement:.3f} | Cohen's kappa={kappa:.3f} ({label})")
        disagreements = [(r['image_name'], r['node_id'], r['human_correct'], r['second_pass']) for r in rows if str(r.get('second_pass', '')).strip() and str(r['human_correct']).strip() != str(r['second_pass']).strip()]
        if disagreements:
            print(f'  disagreements ({len(disagreements)}):')
            for item in disagreements[:15]:
                print(f'    {item}')
    else:
        print(f'\n! only {len(paired)} doubly-annotated rows; at least {cfg['annotation']['kappa_second_pass']} are needed for a meaningful kappa')
    out_dir = resolve(cfg['evaluation']['output_dir'])
    paired_clean = [(str(r['human_correct']).strip(), str(r['second_pass']).strip()) for r in scored if str(r.get('second_pass', '')).strip() != '']
    kappa_clean = agreement_clean = None
    if len(paired_clean) >= 10:
        from sklearn.metrics import cohen_kappa_score
        agreement_clean = sum((1 for a, b in paired_clean if a == b)) / len(paired_clean)
        kappa_clean = float(cohen_kappa_score([a for a, _ in paired_clean], [b for _, b in paired_clean]))
        print(f'second pass excluding echoes: n={len(paired_clean)} | raw agreement={agreement_clean:.3f} | kappa={kappa_clean:.3f}')
    cross: dict[str, dict] = {}
    for row in errors:
        cat = row.get('category', '')
        key = str(row.get('error_type', '')).strip().lower() or 'unspecified'
        cross.setdefault(cat, {})
        cross[cat][key] = cross[cat].get(key, 0) + 1
    per_path = args.per_image
    if per_path is None:
        guess = os.path.join(out_dir, 'per_image_v3.csv')
        per_path = guess if os.path.exists(guess) else None
    if per_path and os.path.exists(resolve(per_path)):
        names = []
        for r in rows:
            if r['image_name'] not in names:
                names.append(r['image_name'])
        with open(resolve(per_path), encoding='utf-8') as fh:
            per = {r['image_name']: r for r in csv.DictReader(fh)}
        sub = [per[n] for n in names if n in per]
        if sub:

            def col(k):
                return [int(r[k]) for r in sub]
            specs = [('node_recall_iou05', 'matched_iou05', 'gold_nodes'), ('node_omission_rate', 'omitted_nodes', 'gold_nodes'), ('loose_agreement', 'matched_loose', 'pred_nodes'), ('fabrication_candidates_tierE', 'tier_E', 'pred_nodes'), ('edge_precision', 'edges_matched', 'pred_edges'), ('edge_recall', 'edges_matched', 'gold_edges')]
            subset_rows = []
            print(f'\nstructural metrics on the same {len(sub)} annotated diagrams:')
            for label, nk, dk in specs:
                nu, de = (col(nk), col(dk))
                est, lo2, hi2 = cluster_bootstrap(nu, de)
                print(f'  {label:30s} {est:.4f} [{lo2:.4f}, {hi2:.4f}]  {sum(nu)}/{sum(de)}')
                subset_rows.append({'metric': label, 'estimate': round(est, 4), 'ci_low': round(lo2, 4), 'ci_high': round(hi2, 4), 'numerator': sum(nu), 'denominator': sum(de), 'unit': 'per node/edge, cluster bootstrap over images', 'note': f'restricted to the {len(sub)} annotated diagrams'})
            for label, fn in (('per_image_node_under_detection', lambda r: int(r['pred_nodes']) < int(r['gold_nodes'])), ('per_image_edge_over_prediction', lambda r: int(r['pred_edges']) > int(r['gold_edges']))):
                flags = [int(fn(r)) for r in sub]
                est, lo2, hi2 = wilson(sum(flags), len(flags))
                print(f'  {label:30s} {est:.4f} [{lo2:.4f}, {hi2:.4f}]  {sum(flags)}/{len(flags)}')
                subset_rows.append({'metric': label, 'estimate': round(est, 4), 'ci_low': round(lo2, 4), 'ci_high': round(hi2, 4), 'numerator': sum(flags), 'denominator': len(flags), 'unit': 'per image, Wilson', 'note': ''})
            write_csv(os.path.join(out_dir, 'annotation_subset_metrics.csv'), subset_rows)
    else:
        print('\n! per-image CSV not found; subset structural comparison skipped (pass --per-image results/per_image_v3.csv)')
    write_csv(os.path.join(out_dir, 'text_error_metrics.csv'), [{'metric': 'text_error_rate', 'estimate': round(rate, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4), 'numerator': len(errors), 'denominator': len(scored), 'unit': 'per adjudicated predicted node', 'note': 'template echoes excluded; see annotation_kappa.json'}, {'metric': 'template_echo_rate', 'estimate': round(len(echoes) / max(len(annotated), 1), 4), 'ci_low': '', 'ci_high': '', 'numerator': len(echoes), 'denominator': len(annotated), 'unit': 'per adjudicated predicted node', 'note': 'instruction-following failure, reported separately'}] + [{'metric': f'error_rate[{cat}]', 'estimate': round(v['errors'] / v['n'], 4) if v['n'] else '', 'ci_low': '', 'ci_high': '', 'numerator': v['errors'], 'denominator': v['n'], 'unit': 'per node in category', 'note': ''} for cat, v in sorted(categories.items())])
    payload = {'n_worklist_rows': len(rows), 'n_annotated': len(annotated), 'n_scored': len(scored), 'n_template_echo': len(echoes), 'n_errors': len(errors), 'text_error_rate': {'estimate': round(rate, 4), 'ci95': [round(lo, 4), round(hi, 4)], 'unit': 'per adjudicated predicted node', 'ci_method': 'Wilson score'}, 'error_type_breakdown': breakdown, 'per_category': categories, 'second_pass': {'n': len(paired), 'raw_agreement': agreement, 'cohen_kappa': kappa}, 'second_pass_excluding_echoes': {'n': len(paired_clean), 'raw_agreement': agreement_clean, 'cohen_kappa': kappa_clean}, 'error_type_by_category': cross, 'coding_rules': {'correct': 'model_text matches the handwriting; punctuation, case and spacing differ', 'wrong_char': 'the right word is targeted but characters are wrong, truncated or added', 'fabricated': 'no legible text at that location, or the label matches nothing in the image', 'language_switch': 'transcribed into a different writing system, e.g. Chinese read as kana', 'template_echo': "model_text reproduces the prompt's example string verbatim"}}
    kappa_path = os.path.join(out_dir, 'annotation_kappa.json')
    with open(kappa_path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f'\ntext error rate {rate:.3f} [{lo:.3f}, {hi:.3f}]  ({len(errors)}/{len(scored)} scored nodes)')
    print(f'error types: {breakdown}')
    print(f'template echoes excluded: {len(echoes)}')
    for cat, v in sorted(categories.items()):
        print(f'  {cat:24s} {v['errors']}/{v['n']}')
    print(f'\nwrote text_error_metrics.csv and {kappa_path}')
if __name__ == '__main__':
    main()
