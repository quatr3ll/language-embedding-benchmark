#!/usr/bin/env python3
"""A6: robustness of the retriever ranking to the weight of grade 1, plus bootstrap intervals. CPU only, offline.

Re-scores the saved A6 runs (run.trec of every system in ROOT/runs/*/summary.json -> runs_from) against the
datasets tech-{en,mixed}-TAG with three nDCG gain schemes:
  default : gain 2^rel-1 (grade 1 = 1, grade 2 = 3), as in score_qrels.py
  strict  : grade 1 = 0 (only "answers the question" counts)
  lenient : grade 1 = grade 2 = 3
Binary metrics (MRR, Recall) use relevance >= 2 in all schemes and are not affected.
Per dataset/split: means per scheme, Kendall tau of the ranking vs default, paired bootstrap (paired_bootstrap.analyze)
of nDCG@10 under each scheme. Writes ROOT/grade1-bootstrap/{report.json,REPORT.md}.
Usage: python3 -I -B eval/a6_grade1_bootstrap.py --tag 20261205 --root a6-tech-20261205
"""
import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


scorer, pb = load('score_qrels'), load('paired_bootstrap')
DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
DATASETS = ('tech-en', 'tech-mixed')
LANGS = ('ru', 'en', 'sk', 'sk_nodiac')
SCHEMES = {'default': {1: 1, 2: 3}, 'strict': {1: 0, 2: 3}, 'lenient': {1: 3, 2: 3}}


def ndcg10(ranking, judgments, gains):
    g = lambda rel: gains.get(rel, 0)
    ideal = sorted((g(r) for r in judgments.values() if g(r) > 0), reverse=True)[:10]
    idcg = sum(x / np.log2(i + 1) for i, x in enumerate(ideal, 1))
    dcg = sum(g(judgments.get(did, 0)) / np.log2(i + 1) for i, (_, did, _) in enumerate(ranking[:10], 1))
    return dcg / idcg


def kendall_tau(a, b):
    keys = list(a)
    s = 0
    pairs = 0
    for x, y in itertools.combinations(keys, 2):
        s += np.sign(a[x] - a[y]) * np.sign(b[x] - b[y])
        pairs += 1
    return s / pairs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tag', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--resamples', type=int, default=10000)
    a = p.parse_args()
    root = DATA / a.root
    out = root / 'grade1-bootstrap'
    out.mkdir(exist_ok=False)
    systems = {s.parent.name: Path(json.loads(s.read_text())['runs_from'])
               for s in sorted((root / 'runs').glob('*/summary.json'))}
    report, md = {'tag': a.tag, 'schemes': SCHEMES, 'cells': {}}, [
        f'# A6: weight of grade 1 and bootstrap intervals (datasets {a.tag})', '',
        'nDCG@10 with grade 1 = 1/3 of grade 2 (default), = 0 (strict), = grade 2 (lenient). '
        'Paired bootstrap over queries (10k resamples), sign-flip test with Holm across 36 pairs.', '']
    for name in DATASETS:
        dataset = DATA / f'{name}-{a.tag}'
        for split in LANGS:
            manifest, queries, labels = scorer.load_labels(dataset, split)
            qids = list(queries)
            per = {sch: {} for sch in SCHEMES}
            for system, run_dir in systems.items():
                trec = run_dir / name / split / 'run.trec'
                if not trec.exists():
                    trec = next((run_dir / name / split).rglob('run.trec'))
                runs, _ = scorer.load_run(trec, queries)
                for sch, gains in SCHEMES.items():
                    per[sch][system] = np.array([ndcg10(runs[q], labels[q], gains) for q in qids])
            # sanity: default must reproduce stored nDCG@10
            for system in systems:
                stored = json.loads((root / 'runs' / system / 'summary.json').read_text())['metrics'][f'{name}/{split}']['nDCG@10']
                assert abs(per['default'][system].mean() - stored) < 1e-9, (system, name, split)
            means = {sch: {s: float(v.mean()) for s, v in d.items()} for sch, d in per.items()}
            boot = {sch: pb.analyze({s: {'nDCG@10': v} for s, v in d.items()}, ['nDCG@10'],
                                    resamples=a.resamples, permutations=a.resamples)['per_metric']['nDCG@10']
                    for sch, d in per.items()}
            tau = {sch: kendall_tau(means['default'], means[sch]) for sch in SCHEMES}
            cell = f'{name}/{split}'
            report['cells'][cell] = {'queries': len(qids), 'means': means, 'kendall_tau_vs_default': tau, 'bootstrap': boot}
            order = sorted(systems, key=lambda s: -means['default'][s])
            md += [f'## {cell} ({len(qids)} queries)', '',
                   f'Kendall τ vs default: strict {tau["strict"]:.3f}, lenient {tau["lenient"]:.3f}', '',
                   '| Retriever | default | 95% CI | rank range | strict | rank | lenient | rank |',
                   '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
            rank = {sch: {s: i + 1 for i, s in enumerate(sorted(systems, key=lambda s: -means[sch][s]))} for sch in SCHEMES}
            dm = {r['model']: r for r in boot['default']['models']}
            for s in order:
                r = dm[s]
                md.append(f'| {s} | {r["mean"]:.3f} | {r["ci_low"]:.3f}–{r["ci_high"]:.3f} | '
                          f'{r["rank_interval"][0]}–{r["rank_interval"][1]} | {means["strict"][s]:.3f} | {rank["strict"][s]} | '
                          f'{means["lenient"][s]:.3f} | {rank["lenient"][s]} |')
            # adjacent pairs in default order: significance under each scheme
            md += ['', 'Adjacent pairs (default order), Holm p: default / strict / lenient', '']
            for x, y in zip(order, order[1:]):
                ps = []
                for sch in SCHEMES:
                    pr = next(q for q in boot[sch]['pairs'] if {q['a'], q['b']} == {x, y})
                    ps.append(f'{pr["p_holm"]:.3f}{"*" if pr["significant_holm"] else ""}')
                md.append(f'- {x} > {y}: ' + ' / '.join(ps))
            md.append('')
            print('done', cell, flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    (out / 'REPORT.md').write_text('\n'.join(md) + '\n')


if __name__ == '__main__':
    main()
