#!/usr/bin/env python3
"""Score a TREC retrieval run against exact canonical passage qrels, offline.

Does not retrieve, encode, download, or reinterpret document-prefix labels.
All queries in the selected upstream split count, including missing run queries.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def records(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path.name}:{number}: expected JSON object')
            yield row


def identifier(value):
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError('Expected nonempty whitespace-free ID')
    return value


def load_labels(dataset, split):
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'complete' or manifest.get('schema_version') != 1:
        raise ValueError('Dataset must have a complete schema-v1 import manifest')
    source = identifier(manifest.get('source'))
    queries, selected = {}, {}
    for row in records(dataset / 'queries.jsonl'):
        qid = identifier(row.get('id'))
        if qid in queries or row.get('source') != source:
            raise ValueError('Duplicate query ID or source mismatch')
        if not isinstance(row.get('text'), str) or not row['text'].strip():
            raise ValueError('Empty query text')
        identifier(row.get('split'))
        queries[qid] = row
        if row['split'] == split:
            selected[qid] = row
    if not selected:
        raise ValueError('Selected split has no queries')
    labels, seen = {qid: {} for qid in selected}, set()
    for row in records(dataset / 'qrels.jsonl'):
        qid, did = identifier(row.get('query_id')), identifier(row.get('corpus_id'))
        rel = row.get('relevance')
        if type(rel) is not int or rel < 0:
            raise ValueError('Expected nonnegative integer relevance')
        if qid not in queries or row.get('source') != source or row.get('split') != queries[qid]['split']:
            raise ValueError('Qrel query/source/split mismatch')
        if (qid, did) in seen:
            raise ValueError('Duplicate qrel, including identical repeated judgments')
        seen.add((qid, did))
        if qid in labels:
            labels[qid][did] = rel
    threshold = hit_threshold(manifest)
    if any(not any(rel >= threshold for rel in group.values()) for group in labels.values()):
        raise ValueError('Every evaluated query must have positive qrels (relevance >= hit threshold); '
                         'query-only/unjudged splits cannot be scored')
    return manifest, selected, labels


def hit_threshold(manifest):
    """Minimum relevance counted as a hit by binary metrics (MRR, Recall, Hit, Precision).

    Binary datasets keep the default 1. A graded dataset states it in its import manifest,
    e.g. 2 when grade 1 means "on topic but does not answer" (as in TREC DL binarization).
    """
    value = manifest.get('binary_relevance_threshold', 1)
    if type(value) is not int or value < 1:
        raise ValueError('binary_relevance_threshold must be a positive integer')
    return value


def gain(rel):
    """Exponential nDCG gain 2^rel - 1: equals 1 for binary labels; grade 1 is worth a third of grade 2."""
    return 2 ** rel - 1


def load_run(path, queries):
    runs = {qid: [] for qid in queries}
    seen, tags = set(), set()
    with path.open(encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            fields = line.split()
            if len(fields) != 6:
                raise ValueError(f'Run line {number}: expected qid Q0 docid rank score tag')
            qid, placeholder, did, raw_rank, raw_score, tag = fields
            rank, score = int(raw_rank), float(raw_score)
            if qid not in runs or placeholder != 'Q0' or rank < 1 or not math.isfinite(score):
                raise ValueError(f'Run line {number}: invalid query/rank/score/placeholder')
            identifier(did)
            if (qid, did) in seen:
                raise ValueError('Duplicate retrieved document for query')
            seen.add((qid, did)); tags.add(tag)
            runs[qid].append((rank, did, score))
    if len(tags) > 1:
        raise ValueError('One run tag required; score separate retrievers independently')
    for group in runs.values():
        group.sort()
        if [r[0] for r in group] != list(range(1, len(group) + 1)):
            raise ValueError('Ranks must be unique and contiguous from 1 for each query')
        if any(a[2] < b[2] for a, b in zip(group, group[1:])):
            raise ValueError('Scores must be nonincreasing with rank (negate BM25 costs if needed)')
    return runs, next(iter(tags), 'empty_run')


def validate_corpus(dataset, manifest, labels, runs):
    """Stream full corpus; keep only IDs that qrels or run actually reference."""
    needed = {did for group in labels.values() for did in group}
    needed.update(did for group in runs.values() for _, did, _ in group)
    found, count = set(), 0
    path = dataset / 'corpus.jsonl.gz'
    for row in records(path):
        did = identifier(row.get('id'))
        if row.get('source') != manifest['source'] or not isinstance(row.get('text'), str) or not row['text'].strip():
            raise ValueError('Corpus source/text mismatch')
        if did in needed:
            if did in found:
                raise ValueError('Duplicate referenced corpus ID')
            found.add(did)
        count += 1
    if count != manifest.get('corpus_count'):
        raise ValueError('Corpus count disagrees with import manifest')
    if needed - found:
        raise ValueError(f'{len(needed - found)} qrel/run document IDs absent from this corpus')
    return path


def query_metrics(ranking, judgments, cutoffs, threshold=1):
    positives = {did for did, rel in judgments.items() if rel >= threshold}
    ideal = sorted((gain(rel) for rel in judgments.values() if rel > 0), reverse=True)
    result = {}
    for k in cutoffs:
        top = ranking[:k]
        rels = [judgments.get(did, 0) for _, did, _ in top]
        hits = [i for i, rel in enumerate(rels, 1) if rel >= threshold]
        dcg = sum(gain(rel) / math.log2(i + 1) for i, rel in enumerate(rels, 1))
        idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal[:k], 1))
        result.update({f'nDCG@{k}': dcg / idcg, f'MRR@{k}': 1 / hits[0] if hits else 0.0,
                       f'Recall@{k}': len(hits) / len(positives), f'Hit@{k}': float(bool(hits)),
                       f'Precision@{k}': len(hits) / k,
                       f'JudgedFractionOfReturned@{k}': sum(did in judgments for _, did, _ in top) / len(top) if top else 0.0})
    return result


def evaluate(dataset, split, run_path, out, cutoffs=(10, 100)):
    if out.exists() or out.is_symlink():
        raise ValueError('Output directory must be new')
    if not cutoffs or any(type(k) is not int or k < 1 for k in cutoffs) or len(set(cutoffs)) != len(cutoffs):
        raise ValueError('Cutoffs must be distinct positive integers')
    # Refuse mutation during scoring rather than producing mixed-provenance results.
    inputs = [dataset / name for name in ('manifest.json', 'queries.jsonl', 'qrels.jsonl', 'corpus.jsonl.gz')] + [run_path]
    hashes = {name.name: sha256(name) for name in inputs[:-1]}
    run_hash = sha256(run_path)
    manifest, queries, labels = load_labels(dataset, split)
    for name, expected in manifest.get('files', {}).items():
        if name in hashes:
            digest = expected.get('sha256') if isinstance(expected, dict) else expected
            if digest != hashes[name]:
                raise ValueError('Canonical file hash disagrees with import manifest: ' + name)
    threshold = hit_threshold(manifest)
    runs, tag = load_run(run_path, queries)
    validate_corpus(dataset, manifest, labels, runs)
    rows = [{'query_id': qid, 'returned': len(runs[qid]), 'positive_judgments': sum(r >= threshold for r in labels[qid].values()),
             'metrics': query_metrics(runs[qid], labels[qid], cutoffs, threshold)} for qid in queries]
    if any(sha256(path) != hashes[path.name] for path in inputs[:-1]) or sha256(run_path) != run_hash:
        raise ValueError('Input changed during evaluation')
    metrics = {key: sum(row['metrics'][key] for row in rows) / len(rows) for key in rows[0]['metrics']}
    report = {'schema_version': 1, 'source': manifest['source'], 'split': split,
              'corpus_scope': manifest.get('corpus_scope'), 'corpus_count': manifest['corpus_count'],
              'binary_relevance_threshold': threshold, 'run_tag': tag, 'run_sha256': run_hash, 'dataset_sha256': hashes,
              'code_sha256': sha256(Path(__file__)), 'queries': len(rows),
              'missing_run_queries': sum(not row['returned'] for row in rows), 'cutoffs': list(cutoffs),
              'methodology': f'Exact passage IDs; exponential gain 2^rel-1 for nDCG (all rel>0); relevance>={threshold} for binary metrics. '
                             'All selected split queries included; missing runs score zero. Unjudged hits contribute '
                             'zero gain by evaluation convention, NOT human negative annotations. Macro average by query; '
                             'no cross-source aggregate, significance or official leaderboard parity claim.',
              'metrics': metrics, 'per_query': rows}
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'results.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False); f.write('\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--run', type=Path, required=True, help='TREC run with canonical query/document IDs')
    p.add_argument('--out', type=Path, required=True, help='New output directory')
    p.add_argument('--cutoffs', type=int, nargs='+', default=[10, 100])
    a = p.parse_args()
    try:
        r = evaluate(a.dataset, a.split, a.run, a.out, tuple(a.cutoffs))
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f'Scoring failed: {error}', file=sys.stderr); return 1
    print(json.dumps({k: r[k] for k in ('source', 'split', 'queries', 'missing_run_queries', 'metrics')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
