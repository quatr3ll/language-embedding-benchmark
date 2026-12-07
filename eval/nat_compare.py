#!/usr/bin/env python3
"""Сравнение: исходные vs «живые» (переписанные) ru-вопросы, те же 162 вопроса и те же qrels (2026-12-06).

Прогоны: DATA/nat-20261206-{orig162,natural162}/runs/<system>/<dataset>/ru/run.trec (tech_dense.py с TECH_* env).
Оценка: nDCG@10 (вес «1» = 1/3 «2», как в A6) по qrels наборов tech-*-20261206-<variant> после добора nat_topup.py.
Выход: DATA/nat-20261206-compare/REPORT.md и report.json:
  средние до/после и парная разница natural−orig с 95% CI (бутстреп по вопросам), Kendall τ порядка систем,
  ранги/группы на «живых» вопросах (paired_bootstrap.analyze, Holm), Judged@10.
Usage: python3 -I -B eval/nat_compare.py
"""
import importlib.util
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


g1 = load('a6_grade1_bootstrap')
scorer, pb, ndcg10, kendall_tau = g1.scorer, g1.pb, g1.ndcg10, g1.kendall_tau
GAINS = g1.SCHEMES['default']
DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
VARIANTS = ('orig162', 'natural162')
OUT = DATA / 'nat-20261206-compare'


def judged10(ranking, judgments):
    top = ranking[:10]
    return sum(did in judgments for _, did, _ in top) / max(len(top), 1)


def main():
    OUT.mkdir(exist_ok=True)
    systems = sorted(p.parent.name for p in (DATA / 'nat-20261206-orig162/runs').glob('*/summary.json'))
    report, md = {'cells': {}}, [f'# Исходные vs «живые» ru-вопросы (те же qrels), 2026-12-06; фильтр вопросов: {os.environ.get("NAT_QIDS", "нет")}', '',
                                  'nDCG@10, вес «1» = 1/3. Разница natural − orig по вопросам, 95% CI бутстрепом (10k).', '']
    rng = np.random.default_rng(42)
    for name in ('tech-en', 'tech-mixed'):
        per, jud = {}, {}
        for v in VARIANTS:
            _, queries, labels = scorer.load_labels(DATA / f'{name}-20261206-{v}', 'ru')
            qids = sorted(queries, key=lambda q: q.rsplit(':', 1)[1])
            if os.environ.get('NAT_QIDS'):  # only questions whose whole top-10 pool is judged
                keep = set(json.load(open(os.environ['NAT_QIDS'])))
                qids = [q for q in qids if q.rsplit(':', 1)[1] in keep]
            for s in systems:
                runs, _ = scorer.load_run(DATA / f'nat-20261206-{v}/runs/{s}/{name}/ru/run.trec'
                                          if (DATA / f'nat-20261206-{v}/runs/{s}/{name}/ru/run.trec').exists()
                                          else next((DATA / f'nat-20261206-{v}/runs/{s}/{name}/ru').rglob('run.trec')), queries)
                per[(v, s)] = np.array([ndcg10(runs.get(q, []), labels[q], GAINS) for q in qids])
                jud[(v, s)] = float(np.mean([judged10(runs.get(q, []), labels[q]) for q in qids]))
        mean = {k: float(x.mean()) for k, x in per.items()}
        tau = kendall_tau({s: mean[('orig162', s)] for s in systems}, {s: mean[('natural162', s)] for s in systems})
        rows = []
        for s in systems:
            d = per[('natural162', s)] - per[('orig162', s)]
            idx = rng.integers(0, len(d), size=(10000, len(d)))
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            rows.append({'system': s, 'orig': mean[('orig162', s)], 'natural': mean[('natural162', s)],
                         'diff': float(d.mean()), 'ci': [float(lo), float(hi)],
                         'judged10_orig': jud[('orig162', s)], 'judged10_natural': jud[('natural162', s)]})
        nat = pb.analyze({s: {'nDCG@10': per[('natural162', s)]} for s in systems}, ['nDCG@10'])['per_metric']['nDCG@10']
        org = pb.analyze({s: {'nDCG@10': per[('orig162', s)]} for s in systems}, ['nDCG@10'])['per_metric']['nDCG@10']
        report['cells'][name] = {'tau': tau, 'rows': rows, 'bootstrap_natural': nat, 'bootstrap_orig': org}
        rank = lambda v: {s: i + 1 for i, s in enumerate(sorted(systems, key=lambda s: -mean[(v, s)]))}
        ro, rn = rank('orig162'), rank('natural162')
        rint = {m['model']: m['rank_interval'] for m in nat['models']}
        md += [f'## {name}/ru ({len(qids)} вопросов)', '', f'Kendall τ порядка систем orig vs natural: **{tau:.3f}**', '',
               '| Система | orig | ранг | natural | ранг (95% интервал) | Δ | 95% CI Δ | Judged@10 nat |',
               '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in sorted(rows, key=lambda r: -r['natural']):
            s = r['system']
            md.append(f'| {s} | {r["orig"]:.3f} | {ro[s]} | {r["natural"]:.3f} | {rn[s]} ({rint[s][0]}–{rint[s][1]}) | '
                      f'{r["diff"]:+.3f} | {r["ci"][0]:+.3f}…{r["ci"][1]:+.3f} | {r["judged10_natural"]:.3f} |')
        sig = [f'{p["a"]} vs {p["b"]} ({p["mean_diff"]:+.3f})' for p in nat['pairs'] if p['significant_holm']]
        md += ['', f'Значимые пары на «живых» (Holm, p<0,05): {len(sig)} из {len(nat["pairs"])}.', '']
        md += ['<details><summary>список</summary>', ''] + [f'- {x}' for x in sig] + ['', '</details>', '']
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
    (OUT / 'REPORT.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
