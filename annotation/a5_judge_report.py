#!/usr/bin/env python3
"""A5 after the judge: merge grades, write intermediate qrels for both corpus conditions, draw the blind sample
for the user's check (decisions/2026-11-27-a5-review-by-sample.md, 2026-11-27-a5-en-only-main.md).

Inputs in RUN_DIR: accepted-qids.json, pool-20261122/{pool.jsonl,pool-en-extra.jsonl}, judge.jsonl,
judge-en-extra.jsonl. Outputs:
  qrels-judge.jsonl   — one row per judged pair: query_id, corpus_id, relevance, judge_grade, why, lang,
                        source_chunk, in_mixed_pool, in_en_pool, annotation_origin
  judge-summary.json  — coverage and grade statistics
  review-judge.json   — blind sample for the page (no judge grade), judge-sample-key.json — the grades behind it
Source chunks keep relevance 2 by design; the judge's own grade for them is kept as a calibration figure.
Usage: python3 -I a5_judge_report.py RUN_DIR
"""
import collections
import gzip
import json
import os
import random
import sys
from pathlib import Path

_DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
CORPUS = _DATA / 'a5-subset-20261122/corpus.jsonl.gz'
SEED = 20261127
SAMPLE = {'2': 20, '1': 10, '0-hard': 10}     # stratified; 0-hard = judged 0 but some system ranked it <= 3

run = Path(sys.argv[1]); pdir = run / 'pool-20261122'
acc = set(json.loads((run / 'accepted-qids.json').read_text()))
main_pool = {p['qid']: p for p in map(json.loads, (pdir / 'pool.jsonl').open()) if p['qid'] in acc}
en_extra = {p['qid']: p for p in map(json.loads, (pdir / 'pool-en-extra.jsonl').open())}

pairs = {}                                         # (qid, chunk) -> info
for q, p in main_pool.items():
    for c in p['candidates']:
        pairs[(q, c['id'])] = {'mixed': True, 'en_extra': False, 'source': c['source'],
                               'best_rank': min(c['ranks'].values(), default=999)}
for q, p in en_extra.items():
    for c in p['candidates']:
        pairs[(q, c['id'])] = {'mixed': False, 'en_extra': True, 'source': False,
                               'best_rank': min(c['ranks_en'].values())}

grades = {}
for fn in ('judge.jsonl', 'judge-en-extra.jsonl'):
    for row in map(json.loads, (run / fn).open()):
        for g in row['grades']:
            grades[(row['qid'], g['chunk_id'])] = (g['grade'], g.get('why', ''), row['model'])
missing = sorted(set(pairs) - set(grades))

texts, meta = {}, {}
need = {c for _, c in pairs}
with gzip.open(CORPUS, 'rt', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r['id'] in need:
            meta[r['id']] = r['lang']
            texts[r['id']] = (r.get('title') or '', r['text'])

# Claude's adjudication of judge disagreements (decisions/2026-12-02-a5-judge-check-without-user.md) overrides the grade
grades_raw = dict(grades)                         # the blind sample below is drawn from the raw judge grades
adj = {}
if (run / 'judge2-adjudication.jsonl').exists():
    for r in map(json.loads, (run / 'judge2-adjudication.jsonl').open()):
        adj[(r['qid'], r['chunk_id'])] = r['final']
for k, g in adj.items():
    if k in grades and grades[k][0] != g:
        grades[k] = (g, grades[k][1], 'adjudicated:claude-opus-5-5')

with (run / 'qrels-judge.jsonl').open('w', encoding='utf-8') as out:
    for (q, c), info in sorted(pairs.items()):
        if (q, c) not in grades:
            continue
        g, why, model = grades[(q, c)]
        out.write(json.dumps({
            'query_id': q, 'corpus_id': c, 'relevance': 2 if info['source'] else g, 'judge_grade': g, 'why': why,
            'lang': meta[c], 'source_chunk': info['source'], 'in_mixed_pool': info['mixed'],
            'in_en_pool': meta[c] == 'en', 'best_rank': info['best_rank'],
            'annotation_origin': 'source_chunk' if info['source'] else (model if model.startswith('adjudicated') else f'llm_judge:{model}')}, ensure_ascii=False) + '\n')

# statistics
judged = {k: v for k, v in pairs.items() if k in grades}
dist = collections.Counter(grades[k][0] for k in judged)
src = [grades[k][0] for k, v in judged.items() if v['source']]
pos = collections.defaultdict(lambda: {'mixed': 0, 'en': 0})
for (q, c), v in judged.items():
    rel = 2 if v['source'] else grades[(q, c)][0]
    if rel == 2:
        pos[q]['mixed'] += v['mixed']
        pos[q]['en'] += meta[c] == 'en'
src_lang = collections.Counter(meta[c] for (q, c), v in pairs.items() if v['source'])
summary = {
    'questions': len(main_pool), 'pairs': len(pairs), 'judged': len(judged), 'missing': len(missing),
    'missing_examples': missing[:10], 'grades': dict(sorted(dist.items())),
    'source_chunk_lang': dict(src_lang),
    'source_judged': dict(collections.Counter(src)), 'source_judged_2_share': round(src.count(2) / len(src), 3),
    'by_lang_grade': {l: dict(collections.Counter(grades[k][0] for k in judged if meta[k[1]] == l)) for l in ('en', 'ru')},
    'positives_per_question': {
        'mixed_median': sorted(p['mixed'] for p in pos.values())[len(pos) // 2],
        'en_median': sorted(p['en'] for p in pos.values())[len(pos) // 2],
        'questions_without_en_positive': sorted(q for q in main_pool if pos[q]['en'] == 0),
    },
    'cost_usd': round(sum(json.loads(l)['cost_usd'] for fn in ('judge.jsonl', 'judge-en-extra.jsonl')
                          for l in (run / fn).open()), 4),
}
(run / 'judge-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != 'missing_examples'}, ensure_ascii=False, indent=1))

# blind stratified sample (non-source pairs only)
strata = {'2': [], '1': [], '0-hard': []}
for k, v in sorted(judged.items()):
    if v['source']:
        continue
    g = grades_raw[k][0]
    if g == 2: strata['2'].append(k)
    elif g == 1: strata['1'].append(k)
    elif v['best_rank'] <= 3: strata['0-hard'].append(k)
rng = random.Random(SEED)
picked = [(s, k) for s, n in SAMPLE.items() for k in rng.sample(strata[s], min(n, len(strata[s])))]
rng.shuffle(picked)
qtext = {q: p['question'] for q, p in main_pool.items()}
page, key = [], {}
for i, (s, (q, c)) in enumerate(picked, 1):
    pid = f'p{i:02d}'
    page.append({'pid': pid, 'qid': q, 'question': qtext[q], 'chunk_id': c, 'title': texts[c][0], 'text': texts[c][1]})
    key[pid] = {'qid': q, 'chunk_id': c, 'stratum': s, 'judge_grade': grades_raw[(q, c)][0], 'why': grades_raw[(q, c)][1],
                'stratum_size': len(strata[s])}
(run / 'review-judge.json').write_text(json.dumps(page, ensure_ascii=False))
(run / 'judge-sample-key.json').write_text(json.dumps(key, ensure_ascii=False, indent=1))
print('sample:', collections.Counter(s for s, _ in picked), 'strata sizes:', {s: len(v) for s, v in strata.items()})
