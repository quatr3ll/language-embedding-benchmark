#!/usr/bin/env python3
"""Наборы для сравнения «живых» вопросов (2026-12-06): только ru-сплит, 162 вопроса, прошедших проверку смысла.

tech-{en,mixed}-20261206-orig162    — исходные формулировки этих 162 вопросов
tech-{en,mixed}-20261206-natural162 — переписанные (rewrite-20261206-all/rewrites.jsonl)
Корпус — симлинк на 20261205, qrels — 20261205 (A5 + добор A6), отфильтрованные по этим вопросам.
Usage: python3 -I build_natural_datasets.py
"""
import json
import os
from pathlib import Path

DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
HERE = Path(__file__).resolve().parent
RW = HERE / 'rewrite-20261206-all'
new_text = {r['id'].rsplit(':', 1)[1]: r['new'] for r in map(json.loads, open(RW / 'rewrites.jsonl'))}
excluded = {i.rsplit(':', 1)[1] for i in json.load(open(RW / 'verify-summary.json'))['excluded']}
keep = sorted(set(new_text) - excluded)
for name in ('tech-en', 'tech-mixed'):
    src = DATA / f'{name}-20261205'
    for variant in ('orig162', 'natural162'):
        dst = DATA / f'{name}-20261206-{variant}'
        dst.mkdir(exist_ok=False)
        (dst / 'corpus.jsonl.gz').symlink_to(src / 'corpus.jsonl.gz')
        qs = [q for q in map(json.loads, open(src / 'queries.jsonl')) if q['split'] == 'ru' and q['original_id'] in keep]
        ids = {q['id'] for q in qs}
        with open(dst / 'queries.jsonl', 'w') as f:
            for q in qs:
                if variant == 'natural162':
                    q = dict(q, text=new_text[q['original_id']], text_origin='rewrite:deepseek-v4.1-flash+verify:kimi-k3')
                f.write(json.dumps(q, ensure_ascii=False) + '\n')
        with open(dst / 'qrels.jsonl', 'w') as f:
            for r in map(json.loads, open(src / 'qrels.jsonl')):
                if r['query_id'] in ids:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
        m = json.loads((src / 'manifest.json').read_text())
        m['splits'] = {'ru': len(qs)}
        m['note_20261206'] = (f'{variant}: ru only, {len(qs)} questions that passed the rewrite meaning check; '
                              'see ru-tech-embed-bench/annotation/naturalness/')
        (dst / 'manifest.json').write_text(json.dumps(m, ensure_ascii=False, indent=2) + '\n')
        print(dst, len(qs))
