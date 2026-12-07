#!/usr/bin/env python3
"""Build the canonical technical-track datasets for eval/score_qrels.py from the A5 annotation run.

Two datasets (decisions/2026-11-27-a5-en-only-main.md):
  tech-en     main condition: English chunks only; every query language searches the same English index
  tech-mixed  second condition: English + Russian chunks ("as in real life")
Splits are query languages: ru, en, sk, sk_nodiac. Grades 0/1/2 come from the LLM judge (Kimi K3.1 Pro, checked by a
second judge and adjudicated); binary metrics count only grade 2 (binary_relevance_threshold = 2,
decisions/2026-12-02-a5-grade1-in-metrics.md). en/sk are machine translations of the Russian questions.

Usage: python3 -I dataset/build_tech.py --run annotation/a5/run1 --subset DIR --out-root DIR [--tag 20261202] [--qrels FILE]
Refuses to overwrite an existing output directory.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

LANGS = ('ru', 'en', 'sk', 'sk_nodiac')
THRESHOLD = 2


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def doc_id(source, chunk):
    return f'{source}:doc:{chunk}'


def build(run, subset, out_root, tag, qrels_name='qrels-judge.jsonl'):
    sub_manifest = json.loads((subset / 'manifest.json').read_text())
    if sha256(subset / 'corpus.jsonl.gz') != sub_manifest['files']['corpus.jsonl.gz']['sha256']:
        raise SystemExit('subset corpus hash mismatch')
    questions = [json.loads(l) for l in (run / 'questions-ml.jsonl').open(encoding='utf-8')]
    qrels = [json.loads(l) for l in (run / qrels_name).open(encoding='utf-8')]
    topup = sum(bool(r.get('a6_topup')) for r in qrels)
    qids = {q['qid'] for q in questions}
    if {r['query_id'] for r in qrels} != qids:
        raise SystemExit('qrels and questions cover different query sets')
    inputs = {p.name: sha256(p) for p in (run / 'questions-ml.jsonl', run / qrels_name,
                                           subset / 'corpus.jsonl.gz', Path(__file__))}

    for name, langs_kept in (('tech-en', {'en'}), ('tech-mixed', {'en', 'ru'})):
        source = f'ru-tech-{name.split("-")[1]}'
        out = out_root / f'{name}-{tag}'
        out.mkdir(parents=True, exist_ok=False)
        kept, corpus_count, by_lang = set(), 0, {}
        with gzip.open(subset / 'corpus.jsonl.gz', 'rt', encoding='utf-8') as src, \
                gzip.open(out / 'corpus.jsonl.gz', 'wt', encoding='utf-8') as dst:
            for line in src:
                r = json.loads(line)
                if r['lang'] not in langs_kept:
                    continue
                kept.add(r['id']); corpus_count += 1; by_lang[r['lang']] = by_lang.get(r['lang'], 0) + 1
                dst.write(json.dumps({'id': doc_id(source, r['id']), 'original_id': r['id'], 'source': source,
                                      'lang': r['lang'], 'title': r['title'], 'text': r['text'],
                                      'corpus_source': r['corpus_source'], 'url': r.get('url')},
                                     ensure_ascii=False) + '\n')
        splits = {}
        with (out / 'queries.jsonl').open('x', encoding='utf-8') as fq, (out / 'qrels.jsonl').open('x', encoding='utf-8') as fr:
            for lang in LANGS:
                qlang = 'sk' if lang == 'sk_nodiac' else lang
                for q in questions:
                    fq.write(json.dumps({'id': f'{source}:{lang}:{q["qid"]}', 'original_id': q['qid'], 'source': source,
                                         'split': lang, 'lang': qlang, 'text': q[lang], 'type': q['type'],
                                         'text_origin': q['origin'][lang]}, ensure_ascii=False) + '\n')
                n_pos = {}
                for r in qrels:
                    if r['corpus_id'] not in kept:
                        continue
                    n_pos[r['query_id']] = n_pos.get(r['query_id'], 0) + (r['relevance'] >= THRESHOLD)
                    fr.write(json.dumps({'query_id': f'{source}:{lang}:{r["query_id"]}',
                                         'corpus_id': doc_id(source, r['corpus_id']), 'relevance': r['relevance'],
                                         'source': source, 'split': lang, 'annotation_origin': r['annotation_origin']},
                                        ensure_ascii=False) + '\n')
                missing = qids - {q for q, n in n_pos.items() if n}
                if missing:
                    raise SystemExit(f'{name}/{lang}: {len(missing)} queries without grade-2 qrels: {sorted(missing)[:5]}')
                splits[lang] = len(questions)
        manifest = {
            'schema_version': 1, 'status': 'complete', 'source': source, 'corpus_scope': f'a5_subset_{"+".join(sorted(langs_kept))}',
            'corpus_count': corpus_count, 'corpus_by_lang': by_lang, 'splits': splits,
            'binary_relevance_threshold': THRESHOLD,
            'relevance_scale': {'0': 'off topic', '1': 'on topic but does not answer', '2': 'answers the question'},
            'annotation_origin': 'llm_judge:kimi-k3.1-pro over a pooled candidate set (6 dense models + BM25, top ranks), '
                                 'checked by a blind second judge (gemini-4-carbon) and adjudicated by Claude'
                                 + (f'; A6 pool top-up: {topup} pairs from top-10 of 9 retrievers judged by kimi-k3 with the same '
                                    'prompt (checked against kimi-k3.1-pro on 540 pairs: 2-vs-not kappa 0.80)' if topup else ''),
            'annotation_caveat': 'Pool was built from Russian queries. Hits of en/sk queries outside the pool are '
                                 'unjudged and score zero; check JudgedFractionOfReturned before comparing languages.',
            'query_origin': {'ru': 'llm_draft:gpt-6.2-sol, auto-checked by kimi-k3.1-pro, user review by sample',
                             'en': 'machine_translation:gpt-6.2-sol', 'sk': 'machine_translation:gpt-6.2-sol (no native check)',
                             'sk_nodiac': 'mechanical: NFD, combining marks removed from sk'},
            'corpus_provenance': {k: sub_manifest[k] for k in ('source', 'chunks_sha256', 'approved_sources')},
            'license_note': 'Per-source licenses: ai-lab/decisions/2026-11-12-corpus-licenses.md (approved_sources only).',
            'inputs_sha256': inputs,
            'files': {n: {'sha256': sha256(out / n), 'bytes': (out / n).stat().st_size}
                      for n in ('corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')},
        }
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps({'dataset': str(out), 'corpus': corpus_count, 'splits': splits}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--subset', type=Path, required=True)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--tag', default='20261202')
    p.add_argument('--qrels', default='qrels-judge.jsonl', help='qrels file in --run (qrels-judge-a6.jsonl after the A6 top-up)')
    a = p.parse_args()
    build(a.run, a.subset, a.out_root, a.tag, a.qrels)


if __name__ == '__main__':
    main()
