#!/usr/bin/env python3
"""Validate managed CLIP retrieval, ViT classification and English Whisper on local media.

Cases JSON contains clip [{image, caption}], vit [{image, labels}], and
whisper [{audio, transcript}]. Relative media paths are relative to the JSON.
All models must be already imported, fully validated managed folders. No downloads.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

WORKER = Path(__file__).resolve().parents[1] / "Python/worker.py"


def words(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.casefold(), re.UNICODE)


def wer(reference, hypothesis):
    a, b = words(reference), words(hypothesis)
    if not a:
        raise ValueError("reference transcript has no words")
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1] / len(a)


def load_model(folder, task, family, packages):
    folder = Path(folder).resolve(strict=True)
    manifest = json.loads((folder / 'bridge.json').read_text())
    if (manifest.get('task') != task or manifest.get('family', '').lower() != family
            or manifest.get('status') != 'full' or manifest.get('hasSource') is not True
            or manifest.get('validated') is not True or not (folder / 'source').is_dir()):
        raise ValueError(f'{folder}: wrong, unvalidated, or incomplete managed model')
    components = manifest.get('components')
    if not isinstance(components, list) or not set(packages).issubset(components):
        raise ValueError(f'{folder}: missing validated components {packages}')
    for name in packages:
        if not (folder / name).is_dir():
            raise ValueError(f'{folder}: missing package {name}')
    return folder, manifest


def load_cases(path, speech_settings):
    from PIL import Image
    import numpy as np
    import soundfile as sf
    path = Path(path).resolve(strict=True)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError('cases must be an object')
    def media(value, audio=False):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('media path must be nonempty')
        p = Path(value).expanduser()
        p = (p if p.is_absolute() else path.parent / p).resolve(strict=True)
        if not p.is_file():
            raise ValueError(f'not a file: {p}')
        if audio:
            samples, rate = sf.read(str(p), dtype='float32', always_2d=True)
            if (rate != speech_settings['rate'] or not len(samples)
                    or len(samples) > speech_settings['samples'] or not np.isfinite(samples).all()
                    or np.max(np.abs(samples)) < 1e-5):
                raise ValueError(f'invalid, silent, or unsupported audio: {p}')
        else:
            with Image.open(p) as image:
                image.verify()
        return str(p)
    for key, minimum in [('clip', 2), ('vit', 1), ('whisper', 1)]:
        if not isinstance(data.get(key), list) or len(data[key]) < minimum:
            raise ValueError(f'{key} requires at least {minimum} cases')
        for case in data[key]:
            if not isinstance(case, dict):
                raise ValueError(f'invalid {key} case')
            field = 'audio' if key == 'whisper' else 'image'
            case[field] = media(case.get(field), key == 'whisper')
            if key == 'clip' and (not isinstance(case.get('caption'), str) or not words(case['caption'])):
                raise ValueError('CLIP captions must contain words')
            if key == 'vit' and (not isinstance(case.get('labels'), list) or not case['labels']
                                  or any(not isinstance(x, str) or not x.strip() for x in case['labels'])):
                raise ValueError('ViT labels must be a nonempty list of strings')
            if key == 'whisper' and (not isinstance(case.get('transcript'), str) or not words(case['transcript'])):
                raise ValueError('Whisper transcript must contain words')
    if len({x['image'] for x in data['clip']}) != len(data['clip']) or len({x['caption'].casefold().strip() for x in data['clip']}) != len(data['clip']):
        raise ValueError('CLIP images and captions must be distinct')
    return data


def call(worker, folder, engine, media, text='', limit=128):
    request = dict(op='run', folder=str(folder), engine=engine, media=media, text=text, limit=limit, policy='cpuOnly')
    proc = subprocess.run([sys.executable, '-I', '-B', str(worker)], input=json.dumps(request), text=True,
                          stdout=subprocess.PIPE, timeout=600, env={**os.environ, 'HF_HUB_OFFLINE': '1',
                          'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1', 'TOKENIZERS_PARALLELISM': 'false'})
    events = [json.loads(line) for line in proc.stdout.splitlines()]
    if proc.returncode or not events or 'result' not in events[-1] or not isinstance(events[-1]['result'], dict):
        raise RuntimeError(f'worker failed: {events[-1] if events else proc.returncode}')
    result = events[-1]['result']
    if not isinstance(result.get('text'), str) or not isinstance(result.get('plan'), str):
        raise ValueError('malformed worker result')
    return result


def route(result, engine, task):
    plan = result['plan']
    if engine == 'coreml':
        if task == 'clip':
            ok = 'Image: Core ML' in plan and 'Text: Core ML' in plan and 'PyTorch' not in plan
        elif task == 'whisper':
            ok = 'Core ML encoder and decoder' in plan and 'PyTorch' not in plan
        else:
            ok = plan.startswith('Core ML') and 'PyTorch' not in plan
    else:
        ok = ('PyTorch CPU' in plan or 'Transformers local source; CPU' in plan) and 'Core ML' not in plan
    if not ok:
        raise ValueError(f'unexpected {engine} route: {plan}')


def clip_score(result):
    match = re.fullmatch(r'Image–text cosine similarity: ([+-]?(?:\d+(?:\.\d*)?|\.\d+))', result['text'])
    if not match:
        raise ValueError('malformed CLIP score')
    score = float(match.group(1))
    if not math.isfinite(score) or not -1.00001 <= score <= 1.00001:
        raise ValueError('invalid CLIP score')
    return score


def retrieval(matrix):
    n = len(matrix)
    # Strict maximum rejects ties rather than awarding ambiguous retrievals.
    return (sum(all(row[i] > row[j] for j in range(n) if j != i) for i, row in enumerate(matrix)) / n,
            sum(all(matrix[j][j] > matrix[k][j] for k in range(n) if k != j) for j in range(n)) / n)


def validate(cases, models, worker=WORKER, *, runner=call, whisper_token_limit=None):
    matrices = {}
    for engine in ('source', 'coreml'):
        matrix = []
        for image in cases['clip']:
            row = []
            for caption in cases['clip']:
                r = runner(worker, models['clip'], engine, image['image'], caption['caption'])
                route(r, engine, 'clip')
                row.append(clip_score(r))
            matrix.append(row)
        matrices[engine] = matrix
    n = len(cases['clip'])
    error = max(abs(matrices['source'][i][j] - matrices['coreml'][i][j]) for i in range(n) for j in range(n))
    clip_metrics = {engine: retrieval(matrices[engine]) for engine in matrices}
    if error > .01 or any(min(v) < 1.0 for v in clip_metrics.values()):
        raise ValueError(f'CLIP retrieval/parity failed: {clip_metrics}, max cosine error {error:.5f}')
    vit_results, speech_results = [], []
    for case in cases['vit']:
        pair = []
        for engine in ('source', 'coreml'):
            r = runner(worker, models['vit'], engine, case['image'])
            route(r, engine, 'vit')
            scores = r.get('logits')
            if not isinstance(scores, list) or not scores or any(type(x) not in (int, float) or not math.isfinite(x) for x in scores):
                raise ValueError('invalid ViT logits')
            if r['text'].strip().casefold() not in [x.strip().casefold() for x in case['labels']]:
                raise ValueError(f'ViT {engine} label {r["text"]!r} not in {case["labels"]}')
            pair.append(r)
        if pair[0]['text'] != pair[1]['text'] or len(pair[0]['logits']) != len(pair[1]['logits']):
            raise ValueError('ViT source/Core ML prediction mismatch')
        a, b = pair[0]['logits'], pair[1]['logits']
        if max(range(len(a)), key=a.__getitem__) != max(range(len(b)), key=b.__getitem__):
            raise ValueError('ViT top-1 logit index mismatch')
        max_error = max(abs(x-y) for x, y in zip(a, b))
        if any(abs(x-y) > .1 + .05 * abs(x) for x, y in zip(a, b)):
            raise ValueError(f'ViT logit parity failed: max error {max_error:.4f}')
        vit_results.append({'image': case['image'], 'label': pair[1]['text'], 'max_logit_error': max_error})
    for case in cases['whisper']:
        pair = []
        for engine in ('source', 'coreml'):
            r = runner(worker, models['whisper'], engine, case['audio'], limit=whisper_token_limit or 128)
            route(r, engine, 'whisper')
            tokens = r.get('outputTokens')
            if type(tokens) is not int or tokens <= 0 or (whisper_token_limit is not None and tokens >= whisper_token_limit):
                raise ValueError('invalid or potentially truncated Whisper output')
            if not words(r['text']):
                raise ValueError('empty Whisper output')
            error_rate = wer(case['transcript'], r['text'])
            if error_rate > .30:
                raise ValueError(f'Whisper {engine} WER {error_rate:.3f} exceeds 0.30: {r["text"]!r}')
            pair.append((r['text'], error_rate))
        parity = wer(pair[0][0], pair[1][0])
        if parity > .10:
            raise ValueError(f'Whisper source/Core ML WER {parity:.3f} exceeds 0.10')
        speech_results.append({'audio': case['audio'], 'source_wer': pair[0][1], 'coreml_wer': pair[1][1], 'parity_wer': parity, 'transcript': pair[1][0]})
    return {'clip': {'retrieval_top1': clip_metrics, 'max_cosine_error': error}, 'vit': vit_results, 'whisper': speech_results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('cases', 'clip', 'vit', 'whisper'):
        p.add_argument('--' + flag, required=True, type=Path)
    p.add_argument('--worker', type=Path, default=WORKER)
    args = p.parse_args()
    try:
        clip, _ = load_model(args.clip, 'imageText', 'clip', ['Model.mlpackage', 'Text.mlpackage'])
        vit, _ = load_model(args.vit, 'imageClassification', 'vit', ['Model.mlpackage'])
        whisper, manifest = load_model(args.whisper, 'speechRecognition', 'whisper', ['Model.mlpackage', 'Decoder.mlpackage'])
        cases = load_cases(args.cases, manifest['whisper'])
        settings = manifest['whisper']
        token_limit = min(128, settings['length'] - len(settings['prompt']))
        if token_limit <= 0:
            raise ValueError('invalid Whisper decoder context')
        result = validate(cases, {'clip': clip, 'vit': vit, 'whisper': whisper}, args.worker.resolve(strict=True), whisper_token_limit=token_limit)
        print(json.dumps({'status': 'PASS', **result}, indent=2, allow_nan=False))
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
