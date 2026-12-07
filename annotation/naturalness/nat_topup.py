#!/usr/bin/env python3
"""Добор оценок для сравнения «живых» вопросов (2026-12-06).

pool  — пары (вопрос, фрагмент) из топ-10 прогонов nat-20261206-{orig162,natural162}, которых нет в qrels 20261205.
        Вопрос в пуле — ИСХОДНАЯ формулировка (она задаёт потребность, по ней размечены все старые пары);
        судья не знает, какая модель и какая формулировка нашли фрагмент. -> a5/run1/pool-nat-20261206.jsonl
        Дальше: python3 -I annotation/a5_judge.py annotation/a5/run1 --model kimi-k3 --pool pool-nat-20261206.jsonl
                --out judge-nat-20261206.jsonl --cap 0.10
merge — дописывает оценки в qrels.jsonl четырёх наборов tech-{en,mixed}-20261206-{orig162,natural162}
        (одинаково для обеих формулировок); старый qrels сохраняется как qrels.base.jsonl.
"""
import json, os, sys
from pathlib import Path

DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
RUN1 = Path(__file__).resolve().parents[1] / 'a5' / 'run1'
VARIANTS = ('orig162', 'natural162')


def pool():
    orig = {q['original_id']: q for q in map(json.loads, open(DATA / 'tech-en-20261206-orig162/queries.jsonl'))}
    src = {v: k.split('::')[0] for k, v in json.load(open(RUN1 / 'qid-map.json')).items()}
    found = {}
    for v in VARIANTS:
        for row in map(json.loads, open(DATA / f'nat-20261206-{v}/unjudged-top10.jsonl')):
            found.setdefault(row['qid'], {}).setdefault(row['chunk_id'], set()).update(f'{v}:{w}' for w in row['retrieved_by'])
    n = 0
    with open(RUN1 / 'pool-nat-20261206.jsonl', 'x') as f:
        for qid, cands in sorted(found.items()):
            q = orig[qid]
            f.write(json.dumps({'qid': qid, 'type': q['type'], 'question': q['text'], 'source_chunk': src[qid],
                                'candidates': [{'id': c, 'source': False, 'retrieved_by': sorted(w)} for c, w in sorted(cands.items())]},
                               ensure_ascii=False) + '\n')
            n += len(cands)
    print(f'pool: {len(found)} questions, {n} pairs -> {RUN1 / "pool-nat-20261206.jsonl"}')


def merge():
    grades = {}
    for row in map(json.loads, open(RUN1 / 'judge-nat-20261206.jsonl')):
        for g in row['grades']:
            grades[(row['qid'], g['chunk_id'])] = (g['grade'], row['model'])
    wanted = {(p['qid'], c['id']) for p in map(json.loads, open(RUN1 / 'pool-nat-20261206.jsonl')) for c in p['candidates']}
    if wanted - set(grades):
        raise SystemExit(f'{len(wanted - set(grades))} pairs not judged yet')
    for name in ('tech-en', 'tech-mixed'):
        for v in VARIANTS:
            d = DATA / f'{name}-20261206-{v}'
            base = d / 'qrels.base.jsonl'
            if not base.exists():
                (d / 'qrels.jsonl').rename(base)
            rows = [json.loads(l) for l in open(base)]
            qmeta = {q['original_id']: q for q in map(json.loads, open(d / 'queries.jsonl'))}
            corpus_ids = set()
            import gzip
            with gzip.open(d / 'corpus.jsonl.gz', 'rt') as f:
                for line in f:
                    corpus_ids.add(json.loads(line)['original_id'])
            src = rows[0]['source']
            added = 0
            for (qid, chunk), (g, model) in sorted(grades.items()):
                if qid in qmeta and chunk in corpus_ids:
                    rows.append({'query_id': qmeta[qid]['id'], 'corpus_id': f'{src}:doc:{chunk}', 'relevance': g, 'source': src,
                                 'split': 'ru', 'annotation_origin': f'llm_judge:{model}', 'nat_topup_20261206': True})
                    added += 1
            with open(d / 'qrels.jsonl', 'w') as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            print(d.name, 'added', added)
    import subprocess, sys as _s
    subprocess.run([_s.executable, '-I', str(Path(__file__).with_name('nat_manifest.py'))], check=True)


if __name__ == '__main__':
    {'pool': pool, 'merge': merge}[sys.argv[1]]()
