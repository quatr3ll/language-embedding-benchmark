#!/usr/bin/env python3
"""Offline exact-qrels scoring tests. No downloads or model calls."""
import gzip
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('score_qrels', Path(__file__).with_name('score_qrels.py'))
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def fixture(root):
    dataset = root / 'dataset'; dataset.mkdir()
    manifest = {'schema_version': 1, 'status': 'complete', 'source': 's', 'corpus_count': 3,
                'corpus_scope': 'original_full_corpus'}
    (dataset / 'manifest.json').write_text(json.dumps(manifest))
    queries = [{'id': 's:dev:q1', 'text': 'Question one', 'source': 's', 'split': 'dev'},
               {'id': 's:dev:q2', 'text': 'Question two', 'source': 's', 'split': 'dev'},
               {'id': 's:test:q3', 'text': 'No public judgments', 'source': 's', 'split': 'test'}]
    qrels = [{'query_id': 's:dev:q1', 'corpus_id': 's:d1', 'source': 's', 'split': 'dev', 'relevance': 2},
             {'query_id': 's:dev:q1', 'corpus_id': 's:d2', 'source': 's', 'split': 'dev', 'relevance': 1},
             {'query_id': 's:dev:q1', 'corpus_id': 's:d3', 'source': 's', 'split': 'dev', 'relevance': 0},
             {'query_id': 's:dev:q2', 'corpus_id': 's:d3', 'source': 's', 'split': 'dev', 'relevance': 1}]
    for name, rows in [('queries', queries), ('qrels', qrels)]:
        (dataset / (name + '.jsonl')).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with gzip.open(dataset / 'corpus.jsonl.gz', 'wt') as f:
        for i in range(1, 4):
            f.write(json.dumps({'id': f's:d{i}', 'source': 's', 'text': 'A passage'}) + '\n')
    run = root / 'run.trec'; run.write_text('s:dev:q1 Q0 s:d2 1 9 model\ns:dev:q1 Q0 s:d1 2 8 model\n')
    return dataset, run


class ScoringTests(unittest.TestCase):
    def test_exponential_gain_and_binary_metrics(self):
        r = score.query_metrics([(1, 'd2', 9), (2, 'd1', 8)], {'d1': 2, 'd2': 1, 'd3': 0}, (1, 2))
        self.assertEqual(r['Recall@1'], .5)
        self.assertEqual(r['MRR@2'], 1)
        self.assertAlmostEqual(r['nDCG@1'], 1 / 3)
        self.assertAlmostEqual(r['nDCG@2'], (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3)))
        self.assertEqual(r['Recall@2'], 1)

    def test_binary_labels_unchanged_by_exponential_gain(self):
        r = score.query_metrics([(1, 'x', 9), (2, 'd1', 8)], {'d1': 1, 'd2': 1}, (2,))
        self.assertAlmostEqual(r['nDCG@2'], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))

    def test_threshold_two_counts_only_grade_two_as_hit(self):
        r = score.query_metrics([(1, 'd2', 9), (2, 'd1', 8)], {'d1': 2, 'd2': 1, 'd3': 0}, (1, 2), threshold=2)
        self.assertEqual(r['MRR@2'], .5)
        self.assertEqual(r['Hit@1'], 0)
        self.assertEqual(r['Recall@2'], 1)
        self.assertEqual(r['Precision@2'], .5)
        self.assertAlmostEqual(r['nDCG@1'], 1 / 3)

    def test_threshold_from_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, run = fixture(root)
            path = dataset / 'manifest.json'; manifest = json.loads(path.read_text())
            for bad in (0, '2', 1.5):
                manifest['binary_relevance_threshold'] = bad; path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'threshold'): score.load_labels(dataset, 'dev')
            manifest['binary_relevance_threshold'] = 2; path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'positive qrels'): score.load_labels(dataset, 'dev')  # q2 has only grade 1
            qrels = dataset / 'qrels.jsonl'
            qrels.write_text(qrels.read_text().replace('"s:dev:q2", "corpus_id": "s:d3", "source": "s", "split": "dev", "relevance": 1',
                                                       '"s:dev:q2", "corpus_id": "s:d3", "source": "s", "split": "dev", "relevance": 2'))
            r = score.evaluate(dataset, 'dev', run, root / 'out', (1, 2))
            self.assertEqual(r['binary_relevance_threshold'], 2)
            self.assertEqual(r['metrics']['MRR@2'], .25)
            self.assertEqual(r['per_query'][0]['positive_judgments'], 1)

    def test_missing_query_counts_as_zero_and_output_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, run = fixture(root); out = root / 'out'
            r = score.evaluate(dataset, 'dev', run, out, (1, 2))
            self.assertEqual(r['queries'], 2); self.assertEqual(r['missing_run_queries'], 1)
            self.assertEqual(r['metrics']['Recall@2'], .5)
            self.assertEqual(r['metrics']['MRR@2'], .5)
            before = (out / 'results.json').read_bytes()
            with self.assertRaises(ValueError): score.evaluate(dataset, 'dev', run, out)
            self.assertEqual((out / 'results.json').read_bytes(), before)

    def test_query_only_split_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            dataset, _ = fixture(Path(d))
            with self.assertRaisesRegex(ValueError, 'positive qrels'): score.load_labels(dataset, 'test')

    def test_unjudged_not_a_label_but_zero_gain(self):
        labels = {'known': 1, 'negative': 0}
        r = score.query_metrics([(1, 'unknown', 9), (2, 'negative', 8)], labels, (2,))
        self.assertEqual(r['nDCG@2'], 0)
        self.assertEqual(r['JudgedFractionOfReturned@2'], .5)
        self.assertEqual(labels, {'known': 1, 'negative': 0})

    def test_duplicate_qrels_and_split_mismatch_rejected(self):
        for duplicate in (True, False):
            with tempfile.TemporaryDirectory() as d:
                dataset, _ = fixture(Path(d)); path = dataset / 'qrels.jsonl'
                lines = path.read_text().splitlines()
                if duplicate: lines.append(lines[0])
                else:
                    row = json.loads(lines[0]); row['split'] = 'test'; lines[0] = json.dumps(row)
                path.write_text('\n'.join(lines) + '\n')
                with self.assertRaises(ValueError): score.load_labels(dataset, 'dev')

    def test_bad_runs_rejected(self):
        bad = ['s:dev:q1 Q0 s:d1 1 nan tag\n', 's:dev:q1 Q0 s:d1 2 9 tag\n',
               's:dev:q1 Q0 s:d1 1 9 tag\ns:dev:q1 Q0 s:d1 2 8 tag\n',
               's:dev:q1 Q0 s:d1 1 8 tag\ns:dev:q1 Q0 s:d2 2 9 tag\n',
               's:other:q1 Q0 s:d1 1 9 tag\n',
               's:dev:q1 Q0 s:d1 1 9 tag\ns:dev:q2 Q0 s:d2 1 8 other\n']
        with tempfile.TemporaryDirectory() as d:
            dataset, run = fixture(Path(d)); _, queries, _ = score.load_labels(dataset, 'dev')
            for text in bad:
                run.write_text(text)
                with self.assertRaises(ValueError): score.load_run(run, queries)

    def test_missing_document_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, run = fixture(root)
            run.write_text('s:dev:q1 Q0 s:missing 1 9 tag\n')
            with self.assertRaisesRegex(ValueError, 'absent from this corpus'):
                score.evaluate(dataset, 'dev', run, root / 'out')
            self.assertFalse((root / 'out').exists())

    def test_modified_import_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, run = fixture(root)
            path = dataset / 'manifest.json'; manifest = json.loads(path.read_text())
            manifest['files'] = {'qrels.jsonl': {'sha256': '0' * 64, 'bytes': 1}}
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'hash disagrees'): score.evaluate(dataset, 'dev', run, root / 'out')
            self.assertFalse((root / 'out').exists())

    def test_cli_and_empty_run(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, run = fixture(root); run.write_text('')
            proc = subprocess.run([sys.executable, '-I', '-B', str(Path(score.__file__)), '--dataset', str(dataset),
                                   '--split', 'dev', '--run', str(run), '--out', str(root / 'out'), '--cutoffs', '10'],
                                  capture_output=True, text=True, cwd='/')
            self.assertEqual(proc.returncode, 0, proc.stderr)
            r = json.loads(proc.stdout); self.assertEqual(r['missing_run_queries'], 2)
            self.assertEqual(r['metrics']['nDCG@10'], 0)


if __name__ == '__main__': unittest.main()
