from __future__ import annotations
import argparse
import gc
import json
import os
import time
from utils import load_config, open_image, resolve
SYSTEM_PROMPT = 'You are a diagram parsing assistant. Analyze the hand-drawn diagram and extract its structure.\nOutput ONLY valid JSON, no markdown, no explanation.\n{"diagram_type":"mindmap or flowchart","nodes":[{"id":"N1","text":"exact handwritten text","shape":"rectangle","bbox":[x1,y1,x2,y2]}],"edges":[{"from":"N1","to":"N2","directed":true,"label":""}]}\nRules:\n- Assign IDs N1, N2, N3...\n- bbox = normalized coordinates 0-1000, origin top-left, format [x1,y1,x2,y2]\n- Include EVERY node and EVERY connector visible in the image\n- Set directed=true only when the connector has an arrowhead; use false for plain mind-map lines\n- Copy each node\'s text exactly; if unreadable, give your best guess'
SYSTEM_PROMPT_NEUTRAL_DIRECTED = SYSTEM_PROMPT.replace('"directed":true', '"directed":"SET true if the connector ends in an arrowhead, otherwise false"')

def strip_code_fence(raw: str) -> str:
    text = raw.strip()
    if text.startswith('```'):
        lines = text.split('\n')
        if lines[0].startswith('```'):
            lines = lines[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        text = '\n'.join(lines)
    if text.startswith('json'):
        text = text[4:]
    return text.strip()

def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot Qwen2.5-VL inference over the sampled diagrams.")
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--long-edge', type=int, default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--limit', type=int, default=None, help='smoke test on N diagrams')
    parser.add_argument('--neutral-directed', action='store_true', help='use the neutral-placeholder control prompt')
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    inf = cfg['inference']
    long_edge = args.long_edge or inf['long_edge']
    out_path = resolve(args.output or inf['output'])
    samples_path = resolve(cfg['sampling']['output'])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(samples_path, encoding='utf-8') as fh:
        samples = json.load(fh)['samples']
    if args.limit:
        samples = samples[:args.limit]
    results, done = ([], set())
    if os.path.exists(out_path):
        with open(out_path, encoding='utf-8') as fh:
            results = json.load(fh)
        done = {r['image_name'] for r in results}
    todo = [s for s in samples if s['image_name'] not in done]
    print(f'total {len(samples)} | already done {len(done)} | to run {len(todo)}')
    if not todo:
        print('nothing to do')
        return
    import torch
    from tqdm import tqdm
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    torch.manual_seed(inf['seed'])
    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[inf['dtype']]
    prompt = SYSTEM_PROMPT_NEUTRAL_DIRECTED if args.neutral_directed else SYSTEM_PROMPT
    for name in ('model', 'processor'):
        if name in globals():
            del globals()[name]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model_dir = resolve(inf['model_dir'])
    if not os.path.isdir(model_dir):
        raise SystemExit(f'model not found at {model_dir}\nSee README §6 for the download command.')
    print(f'loading {inf['model_id']} from {model_dir}')
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_dir, device_map='auto', trust_remote_code=True, torch_dtype=dtype).eval()
    if torch.cuda.is_available():
        print(f'GPU {torch.cuda.get_device_name(0)} | VRAM {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GB')
    started = time.time()
    json_ok = sum((1 for r in results if r.get('json_ok')))
    from tqdm import tqdm as _tqdm
    for step, sample in enumerate(_tqdm(todo)):
        record = {'image_name': sample['image_name'], 'resolution': long_edge, 'exif_transposed': bool(inf['apply_exif_transpose']), 'prompt_variant': 'neutral_directed' if args.neutral_directed else 'v2', 'ts': time.strftime('%Y-%m-%d %H:%M:%S')}
        try:
            image = open_image(resolve(sample['image_path']), long_edge=long_edge, exif=bool(inf['apply_exif_transpose']))
            messages = [{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors='pt').to(model.device)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=inf['max_new_tokens'], temperature=inf['temperature'], do_sample=True, top_p=inf['top_p'])
            raw = processor.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            record['raw_output'] = raw
            try:
                record['parsed_output'] = json.loads(strip_code_fence(raw))
                record['json_ok'] = True
                json_ok += 1
            except (json.JSONDecodeError, ValueError):
                record['parsed_output'] = None
                record['json_ok'] = False
        except Exception as exc:
            record.update({'raw_output': f'ERROR:{exc}', 'parsed_output': None, 'json_ok': False, 'error': str(exc)})
        results.append(record)
        if (step + 1) % inf['save_every'] == 0:
            with open(out_path, 'w', encoding='utf-8') as fh:
                json.dump(results, fh, indent=2, ensure_ascii=False)
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    elapsed = time.time() - started
    print(f'\nwrote {out_path}')
    print(f'records {len(results)} | json_ok {json_ok} ({json_ok / max(len(results), 1):.3f}) | {elapsed / 60:.1f} min | {elapsed / max(len(todo), 1):.2f} s/image')
    if torch.cuda.is_available():
        print(f'peak VRAM {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB')
if __name__ == '__main__':
    main()
