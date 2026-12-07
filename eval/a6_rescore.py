#!/usr/bin/env python3
"""A6 after the pool top-up: score the existing A6 runs against re-built datasets, no new retrieval.

Takes every complete run.trec under OLD_ROOT/runs (BM25 and dense, top-100, made by tech_dense.py) and evaluates it
with score_qrels.evaluate against the datasets tagged --tag; query and chunk IDs are the same in both dataset
versions because the corpus subset and questions did not change. Writes NEW_ROOT/runs/<system>/summary.json,
NEW_ROOT/tables.md and NEW_ROOT/unjudged-top10.jsonl (should be empty or nearly so).
Usage: python3 -I -B eval/a6_rescore.py --tag 20261205 --out a6-tech-20261205
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = __import__('importlib.util').util.spec_from_file_location('tech_dense', HERE / 'tech_dense.py')
td = __import__('importlib.util').util.module_from_spec(spec)
spec.loader.exec_module(td)
scorer, LANGS, DATA = td.scorer, td.LANGS, td.DATA
OLD_ROOT = td.ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tag', required=True)
    p.add_argument('--out', required=True, help='directory name under ' + str(DATA))
    a = p.parse_args()
    datasets = {name: DATA / f'{name}-{a.tag}' for name in td.DATASETS}
    root = DATA / a.out
    (root / 'runs').mkdir(parents=True, exist_ok=False)
    systems = {}
    for summary in sorted((OLD_ROOT / 'runs').glob('*/summary.json')):
        system = summary.parent.name
        if '.interrupted-' in system:
            continue
        metrics = {}
        for name, path in datasets.items():
            for split in LANGS:
                trec = summary.parent / name / split / 'run.trec'
                if not trec.exists():
                    trec = next((summary.parent / name / split).rglob('run.trec'))
                out = root / 'runs' / system / name / split
                out.mkdir(parents=True)
                metrics[f'{name}/{split}'] = scorer.evaluate(path, split, trec, out / 'scores')['metrics']
        (root / 'runs' / system / 'summary.json').write_text(json.dumps(
            {'status': 'complete', 'retriever': system, 'metrics': metrics, 'datasets_tag': a.tag,
             'runs_from': str(summary.parent), 'code_sha256': scorer.sha256(Path(__file__))}, indent=2) + '\n')
        systems[system] = metrics
        print('scored', system, flush=True)

    lines = [f'# A6 technical track after the pool top-up (datasets {a.tag})', '',
             'Same runs as ' + OLD_ROOT.name + '; Judged@10 is the share of returned top-10 chunks that have any judgment.']
    for name in datasets:
        for metric in ('nDCG@10', 'Recall@10', 'MRR@10', 'JudgedFractionOfReturned@10'):
            lines += ['', f'## {name}: {metric}', '', '| Retriever | ' + ' | '.join(LANGS) + ' |',
                      '| --- |' + ' ---: |' * len(LANGS)]
            lines += [f'| {s} | ' + ' | '.join(f'{m[f"{name}/{l}"][metric]:.3f}' for l in LANGS) + ' |'
                      for s, m in systems.items()]
    pairs = td.unjudged_pairs(OLD_ROOT / 'runs', datasets)
    with (root / 'unjudged-top10.jsonl').open('x') as f:
        for (query, chunk), where in sorted(pairs.items()):
            f.write(json.dumps({'qid': query, 'chunk_id': chunk, 'retrieved_by': sorted(where)}, ensure_ascii=False) + '\n')
    lines += ['', f'Unjudged query-chunk pairs in some top-10: {len(pairs)} (`unjudged-top10.jsonl`).']
    (root / 'tables.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-3:]))


if __name__ == '__main__':
    main()
