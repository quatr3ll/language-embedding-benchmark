#!/usr/bin/env python3
"""Bootstrap confidence intervals and paired model comparisons, offline.

Reads saved per-query scorer outputs (``score_qrels.py`` ``results.json``) of
several retrievers evaluated on the SAME query set. Nothing is encoded,
retrieved, rescored or downloaded.

Method (queries are the resampling unit):

* Per model: percentile bootstrap interval of the macro mean.
* Per pair: the same resampled query indices are applied to both models, giving
  a percentile interval of the mean difference (paired bootstrap).
* Per pair: two-sided paired randomization (sign-flip) test of the mean
  difference; p-values are Holm-adjusted across all pairs within each metric.
* Rank stability: share of bootstrap resamples in which each model ranks first,
  and its 95% rank interval.

Assumes queries are independent. If a dataset has grouped/related queries,
resample groups instead; this script does not.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

DEFAULT_METRICS = ['nDCG@10', 'MRR@10', 'Recall@10', 'Recall@100']
SCHEMA_VERSION = 1


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load_scores(path, metrics, tolerance=1e-9):
    """Return (query_ids, {metric: float64 array}, results) from results.json.

    Checks that per-query means reproduce the stored aggregate metrics.
    """
    results = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = results['per_query']
    ids = [row['query_id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{path}: duplicate query IDs')
    if 'queries' in results and results['queries'] != len(ids):
        raise ValueError(f'{path}: per_query has {len(ids)} rows, header says {results["queries"]}')
    scores = {}
    for metric in metrics:
        values = np.array([float(row['metrics'][metric]) for row in rows], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f'{path}: non-finite {metric}')
        stored = results.get('metrics', {}).get(metric)
        if stored is not None and abs(values.mean() - stored) > tolerance:
            raise ValueError(f'{path}: mean {metric} {values.mean()!r} != stored {stored!r}')
        scores[metric] = values
    return ids, scores, results


def align(models):
    """models: {key: (ids, scores)} -> (ids, {key: scores}) in the first model's order."""
    keys = list(models)
    reference = models[keys[0]][0]
    reference_set = set(reference)
    aligned = {}
    for key in keys:
        ids, scores = models[key]
        if set(ids) != reference_set:
            raise ValueError(f'{key}: query set differs from {keys[0]}')
        order = {qid: i for i, qid in enumerate(ids)}
        index = np.array([order[qid] for qid in reference])
        aligned[key] = {metric: values[index] for metric, values in scores.items()}
    return reference, aligned


def bootstrap_means(matrix, resamples, rng, chunk=500):
    """matrix: (models, n) -> (resamples, models) means over resampled queries."""
    n = matrix.shape[1]
    out = np.empty((resamples, matrix.shape[0]))
    for start in range(0, resamples, chunk):
        size = min(chunk, resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        out[start:start + size] = matrix[:, idx].mean(axis=2).T
    return out


def sign_flip_pvalue(diff, permutations, rng, chunk=500):
    """Two-sided paired randomization test of mean(diff) == 0."""
    n = diff.shape[0]
    observed = abs(diff.mean())
    if np.all(diff == 0):
        return 1.0
    extreme = 0
    for start in range(0, permutations, chunk):
        size = min(chunk, permutations - start)
        signs = rng.integers(0, 2, size=(size, n), dtype=np.int8) * 2 - 1
        means = np.abs((signs * diff).mean(axis=1))
        extreme += int(np.count_nonzero(means >= observed - 1e-15))
    return (extreme + 1) / (permutations + 1)


def holm(pvalues):
    """Holm step-down adjustment; returns adjusted p-values in input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def percentile_interval(samples, alpha):
    low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2], axis=0)
    return low, high


def analyze(scores, metrics, resamples=10000, permutations=10000, seed=42, alpha=0.05):
    """scores: {model: {metric: aligned array}} -> JSON-ready dict."""
    keys = list(scores)
    n = len(next(iter(scores.values()))[metrics[0]])
    rng = np.random.default_rng(seed)
    output = {'per_metric': {}}
    for metric in metrics:
        matrix = np.stack([scores[k][metric] for k in keys])
        means = matrix.mean(axis=1)
        boot = bootstrap_means(matrix, resamples, rng)
        low, high = percentile_interval(boot, alpha)
        # Rank 1 = best; ties in a resample share the better rank (stable by order).
        ranks = (-boot).argsort(axis=1, kind='stable').argsort(axis=1) + 1
        per_model = []
        for j, key in enumerate(keys):
            rank_low, rank_high = np.quantile(ranks[:, j], [alpha / 2, 1 - alpha / 2])
            per_model.append({
                'model': key, 'mean': float(means[j]),
                'ci_low': float(low[j]), 'ci_high': float(high[j]),
                'bootstrap_share_rank1': float(np.mean(ranks[:, j] == 1)),
                'rank_interval': [int(rank_low), int(rank_high)],
            })
        pairs = []
        for a, b in itertools.combinations(range(len(keys)), 2):
            diff = matrix[a] - matrix[b]
            d_boot = boot[:, a] - boot[:, b]
            d_low, d_high = percentile_interval(d_boot, alpha)
            pairs.append({
                'a': keys[a], 'b': keys[b], 'mean_diff': float(diff.mean()),
                'ci_low': float(d_low), 'ci_high': float(d_high),
                'a_better': int(np.count_nonzero(diff > 0)),
                'ties': int(np.count_nonzero(diff == 0)),
                'b_better': int(np.count_nonzero(diff < 0)),
                'p_sign_flip': sign_flip_pvalue(diff, permutations, rng),
            })
        for pair, adjusted in zip(pairs, holm([p['p_sign_flip'] for p in pairs])):
            pair['p_holm'] = adjusted
            pair['ci_excludes_zero'] = bool(pair['ci_low'] > 0 or pair['ci_high'] < 0)
            pair['significant_holm'] = bool(adjusted < alpha)
        output['per_metric'][metric] = {'models': per_model, 'pairs': pairs}
    output['query_count'] = n
    return output


def fmt(x, digits=4):
    return f'{x:.{digits}f}'


def markdown(report, labels):
    lines = []
    alpha = report['alpha']
    for metric, data in report['per_metric'].items():
        lines += [f'### {metric}', '',
                  '| Model | Mean | 95% CI | P(rank 1) | 95% rank range |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for row in sorted(data['models'], key=lambda r: -r['mean']):
            lo, hi = row['rank_interval']
            lines.append(f"| {labels.get(row['model'], row['model'])} | {fmt(row['mean'])} | "
                         f"{fmt(row['ci_low'])}–{fmt(row['ci_high'])} | "
                         f"{row['bootstrap_share_rank1']:.1%} | {lo}–{hi} |")
        lines += ['', '| Pair (A − B) | Δ mean | 95% CI of Δ | A better / tie / B better | p (sign-flip) | p (Holm) |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        means = {r['model']: r['mean'] for r in data['models']}
        for pair in data['pairs']:
            a, b, sign = pair['a'], pair['b'], 1
            if means[b] > means[a]:
                a, b, sign = b, a, -1
            lo, hi = (pair['ci_low'], pair['ci_high']) if sign == 1 else (-pair['ci_high'], -pair['ci_low'])
            better, worse = (pair['a_better'], pair['b_better']) if sign == 1 else (pair['b_better'], pair['a_better'])
            mark = ' **' if pair['significant_holm'] else ''
            lines.append(f"| {labels.get(a, a)} − {labels.get(b, b)} | {sign * pair['mean_diff']:+.4f} | "
                         f"{lo:+.4f}…{hi:+.4f} | {better} / {pair['ties']} / {worse} | "
                         f"{pair['p_sign_flip']:.4f} | {pair['p_holm']:.4f}{mark} |")
        lines += ['', f'`**` = Holm-adjusted p < {alpha} across the {len(data["pairs"])} pairs of this metric.', '']
    return '\n'.join(lines)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', action='append', required=True, metavar='KEY=RESULTS_JSON',
                   help='Per-query scorer output; repeat for each model (at least two).')
    p.add_argument('--label', action='append', default=[], metavar='KEY=NAME')
    p.add_argument('--metric', action='append', dest='metrics')
    p.add_argument('--resamples', type=int, default=10000)
    p.add_argument('--permutations', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--out', required=True, help='New output directory (must not exist).')
    args = p.parse_args(argv)
    if len(args.model) < 2:
        p.error('need at least two --model')
    if args.resamples < 100 or args.permutations < 100:
        p.error('--resamples and --permutations must be at least 100')
    if not 0 < args.alpha < 1:
        p.error('--alpha must be in (0, 1)')
    return args


def split_pairs(values, what):
    out = {}
    for item in values:
        key, sep, value = item.partition('=')
        if not sep or not key or not value or key in out:
            raise SystemExit(f'bad or duplicate {what}: {item!r}')
        out[key] = value
    return out


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    metrics = args.metrics or DEFAULT_METRICS
    paths = split_pairs(args.model, '--model')
    labels = split_pairs(args.label, '--label')
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; choose a new directory')
    loaded, inputs = {}, {}
    for key, path in paths.items():
        ids, scores, results = load_scores(path, metrics)
        loaded[key] = (ids, scores)
        inputs[key] = {'path': str(Path(path).resolve()), 'sha256': sha256(path),
                       'run_tag': results.get('run_tag'), 'run_sha256': results.get('run_sha256'),
                       'source': results.get('source'), 'split': results.get('split')}
    if len({(v['source'], v['split']) for v in inputs.values()}) > 1:
        raise SystemExit('inputs come from different sources/splits')
    _, aligned = align(loaded)
    report = analyze(aligned, metrics, args.resamples, args.permutations, args.seed, args.alpha)
    report = {'schema_version': SCHEMA_VERSION, 'source': next(iter(inputs.values()))['source'],
              'split': next(iter(inputs.values()))['split'], 'query_count': report['query_count'],
              'resamples': args.resamples, 'permutations': args.permutations, 'seed': args.seed,
              'alpha': args.alpha, 'interval': 'percentile bootstrap over queries',
              'pair_test': 'two-sided paired sign-flip randomization; Holm across pairs per metric',
              'resampling_unit': 'query (assumed independent)',
              'code_sha256': sha256(__file__), 'numpy': np.__version__,
              'inputs': inputs, 'labels': labels, 'per_metric': report['per_metric']}
    out.mkdir(parents=True)
    (out / 'intervals.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (out / 'tables.md').write_text(markdown(report, labels), encoding='utf-8')
    print(f'Wrote {out}/intervals.json and tables.md')


if __name__ == '__main__':
    main()
