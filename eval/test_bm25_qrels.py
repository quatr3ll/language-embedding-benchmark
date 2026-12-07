#!/usr/bin/env python3
"""Synthetic end-to-end lexical retrieval tests; no network/models."""
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('bm25_qrels', Path(__file__).with_name('bm25_qrels.py'))
bm = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm)


def fixture(root):
    dataset = root / 'dataset'; dataset.mkdir()
    docs = [{'id': 's:doc:7', 'original_id': '7', 'source': 's', 'title': '', 'text': 'systemd systemd service'},
            {'id': 's:doc:8', 'original_id': '8', 'source': 's', 'title': '', 'text': 'systemd service configuration'},
            {'id': 's:doc:9', 'original_id': '9', 'source': 's', 'title': '', 'text': 'cooking unrelated recipe'}]
    with gzip.open(dataset / 'corpus.jsonl.gz', 'wt') as f:
        for row in docs: f.write(json.dumps(row) + '\n')
    queries = [{'id': 's:test:query:7', 'original_id': '7', 'source': 's', 'split': 'test', 'text': 'systemd'},
               {'id': 's:test:query:10', 'original_id': '10', 'source': 's', 'split': 'test', 'text': 'zzzzmissing'}]
    qrels = [{'query_id': q['id'], 'corpus_id': 's:doc:8', 'relevance': 1, 'source': 's', 'split': 'test'} for q in queries]
    for name, rows in [('queries.jsonl', queries), ('qrels.jsonl', qrels)]:
        (dataset / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    files = {name: {'sha256': bm.score.sha256(dataset / name)} for name in ('corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')}
    manifest = {'source': 's', 'schema_version': 1, 'status': 'complete', 'corpus_count': 3,
                'corpus_scope': 'original_full_corpus', 'files': files,
                'mteb_reference': {'ignore_identical_ids': True}}
    (dataset / 'manifest.json').write_text(json.dumps(manifest))
    return dataset, manifest


class LexicalTests(unittest.TestCase):
    def test_end_to_end_exact_ids_filter_missing_queries_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, _ = fixture(root); index = root / 'index.sqlite'
            with mock.patch('builtins.print'):
                result = bm.run(dataset, 'test', index, root / 'one')
                second = bm.run(dataset, 'test', index, root / 'two')
            self.assertEqual(result['queries'], 2)
            self.assertEqual(result['missing_run_queries'], 1)
            self.assertEqual(result['metrics']['nDCG@10'], .5)
            self.assertTrue(result['ignore_equal_original_ids'])
            self.assertNotIn('s:doc:7', (root / 'one' / 'run.trec').read_text())
            self.assertEqual(result['metrics'], second['metrics'])
            before = (root / 'one' / 'summary.json').read_bytes()
            with self.assertRaises(ValueError): bm.run(dataset, 'test', index, root / 'one')
            self.assertEqual((root / 'one' / 'summary.json').read_bytes(), before)

    def test_keep_policy_and_quoted_fts_expression(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, manifest = fixture(root)
            with mock.patch('builtins.print'): conn = bm.open_index(dataset, root / 'index.sqlite', manifest)
            try:
                all_hits = bm.retrieve(conn, 'systemd OR "title":*', 100)
                filtered = bm.retrieve(conn, 'systemd', 100, '7')
                self.assertIn('s:doc:7', [x[0] for x in all_hits])
                self.assertNotIn('s:doc:7', [x[0] for x in filtered])
                self.assertEqual(bm.retrieve(conn, '!!!', 100), [])
            finally: conn.close()

    def test_stale_index_and_corrupt_input_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, manifest = fixture(root)
            with mock.patch('builtins.print'): bm.open_index(dataset, root / 'index.sqlite', manifest).close()
            manifest['corpus_count'] = 4
            with self.assertRaises(ValueError): bm.open_index(dataset, root / 'index.sqlite', manifest)
            manifest['files']['corpus.jsonl.gz']['sha256'] = '0' * 64
            with self.assertRaises(ValueError): bm.open_index(dataset, root / 'other.sqlite', manifest)
            self.assertFalse((root / 'other.sqlite').exists())

    def test_failed_build_preserved_and_not_reused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); dataset, manifest = fixture(root); manifest['corpus_count'] = 4
            with mock.patch('builtins.print'), self.assertRaises(ValueError):
                bm.open_index(dataset, root / 'index.sqlite', manifest)
            self.assertTrue((root / 'index.sqlite.building').exists())
            with self.assertRaisesRegex(ValueError, 'Incomplete index'):
                bm.open_index(dataset, root / 'index.sqlite', manifest)


if __name__ == '__main__': unittest.main()
