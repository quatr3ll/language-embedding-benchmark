#!/usr/bin/env python3
"""A5: extra pool for the English-only condition (decisions/2026-11-27-a5-en-only-main.md).

Main pool = top-10 of each system over the mixed en+ru subset. With ru chunks removed, deeper English chunks move
into each system's top-10; this collects those not already in the main pool, from the saved top-100 runs.
Dense scores do not depend on the corpus; BM25 IDF does slightly (ru chunks removed) — ignored, noted in the report.
Usage: python3 -I a5_pool_en.py RUN_DIR  -> RUN_DIR/pool-20261122/pool-en-extra.jsonl
"""
import collections
import gzip
import json
import os
import sys
from pathlib import Path

_DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
CORPUS = _DATA / 'a5-subset-20261122/corpus.jsonl.gz'
K = 10

run = Path(sys.argv[1]); pdir = run / 'pool-20261122'
acc = set(json.loads((run / 'accepted-qids.json').read_text()))
lang = {}
with gzip.open(CORPUS, 'rt', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line); lang[r['id']] = r['lang']
pool = {p['qid']: p for p in map(json.loads, (pdir / 'pool.jsonl').open())}
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for fn in sorted((pdir / 'runs').glob('*.trec')):
    for line in fn.open():
        q, _, d, rank, _score, _tag = line.split()
        runs[fn.stem][q].append((int(rank), d))
total = 0
with (pdir / 'pool-en-extra.jsonl').open('w', encoding='utf-8') as out:
    for q in sorted(acc):
        have = {c['id'] for c in pool[q]['candidates']}
        new = collections.defaultdict(dict)
        for sysname, by_q in runs.items():
            en = [d for _, d in sorted(by_q[q]) if lang[d] == 'en'][:K]
            for i, d in enumerate(en, 1):
                if d not in have:
                    new[d][sysname] = i
        if new:
            total += len(new)
            out.write(json.dumps({'qid': q, 'type': pool[q]['type'], 'question': pool[q]['question'],
                                  'source_chunk': pool[q]['source_chunk'],
                                  'candidates': [{'id': d, 'source': False, 'ranks_en': r} for d, r in sorted(new.items())]},
                                 ensure_ascii=False) + '\n')
print('extra pairs', total)
