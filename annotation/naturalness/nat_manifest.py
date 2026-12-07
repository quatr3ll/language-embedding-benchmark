#!/usr/bin/env python3
"""Пересчитать files.sha256/bytes в manifest.json наборов tech-{en,mixed}-20261206-{orig162,natural162}."""
import hashlib, json, os
from pathlib import Path
DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
for name in ('tech-en', 'tech-mixed'):
    for v in ('orig162', 'natural162'):
        d = DATA / f'{name}-20261206-{v}'
        m = json.loads((d / 'manifest.json').read_text())
        for f in ('corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl'):
            p = d / f
            m['files'][f] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size}
        (d / 'manifest.json').write_text(json.dumps(m, ensure_ascii=False, indent=2) + '\n')
        print('ok', d.name)
