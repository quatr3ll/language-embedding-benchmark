#!/usr/bin/env python3
"""A6 pool top-up: merge the A5 qrels with grades for pairs that A6 retrievers put in some top-10 unjudged.

The top-up was judged by kimi-k3 with the A5 prompt and batching (a5_judge.py --pool pool-a6-topup-20261205.jsonl
--out judge-a6-topup.jsonl). kimi-k3 was checked against the A5 judge kimi-k3.1-pro on the 540-pair stratified
sample of the second-judge check (judge2-k3-agreement.json: 2-vs-not agreement 0.915, kappa 0.795).
A5 rows are copied unchanged; top-up rows get annotation_origin llm_judge:kimi-k3 and a6_topup = true.
Usage: python3 -I a6_topup_qrels.py RUN_DIR   ->  RUN_DIR/qrels-judge-a6.jsonl (refuses to overwrite)
"""
import collections
import gzip
import json
import os
import sys
from pathlib import Path

_DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
CORPUS = _DATA / 'a5-subset-20261122/corpus.jsonl.gz'

run = Path(sys.argv[1])
base = [json.loads(l) for l in (run / 'qrels-judge.jsonl').open(encoding='utf-8')]
seen = {(r['query_id'], r['corpus_id']) for r in base}
pool = {p['qid']: p for p in map(json.loads, (run / 'pool-a6-topup-20261205.jsonl').open(encoding='utf-8'))}
wanted = {(q, c['id']) for q, p in pool.items() for c in p['candidates']}

grades = {}
for row in map(json.loads, (run / 'judge-a6-topup.jsonl').open(encoding='utf-8')):
    for g in row['grades']:
        grades[(row['qid'], g['chunk_id'])] = (g['grade'], g.get('why', ''), row['model'])
missing = sorted(wanted - set(grades))
if missing:
    raise SystemExit(f'{len(missing)} top-up pairs not judged yet, e.g. {missing[:3]}; rerun a5_judge.py')
if set(grades) & seen:
    raise SystemExit('top-up pairs overlap A5 qrels')

lang = {}
with gzip.open(CORPUS, 'rt', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        lang[r['id']] = r['lang']

out = run / 'qrels-judge-a6.jsonl'
with out.open('x', encoding='utf-8') as f:
    for r in base:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for (q, c), (g, why, model) in sorted(grades.items()):
        f.write(json.dumps({'query_id': q, 'corpus_id': c, 'relevance': g, 'judge_grade': g, 'why': why,
                            'lang': lang[c], 'source_chunk': False, 'in_mixed_pool': True, 'in_en_pool': lang[c] == 'en',
                            'best_rank': None, 'a6_topup': True, 'annotation_origin': f'llm_judge:{model}'},
                           ensure_ascii=False) + '\n')
dist = collections.Counter(g for g, _, _ in grades.values())
print(json.dumps({'a5_rows': len(base), 'topup_rows': len(grades), 'topup_grades': dict(sorted(dist.items())),
                  'topup_cost_usd': round(sum(json.loads(l)['cost_usd'] for l in (run / 'judge-a6-topup.jsonl').open()), 4),
                  'out': str(out)}, indent=1))
