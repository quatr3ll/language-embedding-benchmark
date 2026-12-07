#!/usr/bin/env python3
"""Offline synthetic RuBQ import tests; never download from the network."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location('rubq_import', Path(__file__).with_name('import_rubq.py'))
imp = importlib.util.module_from_spec(spec); spec.loader.exec_module(imp)


def fixture(root):
    raw = root / 'raw'; raw.mkdir()
    corpus = [{'_id': '78', 'title': '', 'text': 'Original paragraph'},
              {'_id': '0', 'title': 'Another', 'text': 'Identical query/doc IDs are different entities'}]
    with zipfile.ZipFile(raw / 'corpus.jsonl.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('corpus.jsonl', ''.join(json.dumps(row) + '\n' for row in corpus))
    (raw / 'queries.jsonl').write_text('{"_id":"0","text":"Какой вопрос?"}\n')
    (raw / 'test.jsonl').write_text('{"query-id":"0","corpus-id":"78","score":1}\n'
                                  '{"query-id":"0","corpus-id":"0","score":0}\n')
    return raw


class ImportTests(unittest.TestCase):
    def test_ids_splits_empty_titles_and_zeros_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); raw = fixture(root); out = root / 'out'
            result = imp.convert(raw, out, verify=False)
            self.assertEqual(result['corpus_count'], 2)
            self.assertEqual(result['queries_per_split'], {'test': 1})
            with gzip.open(out / 'corpus.jsonl.gz', 'rt') as f: corpus = [json.loads(line) for line in f]
            self.assertEqual(corpus[0]['id'], 'rubq-retrieval:doc:78')
            self.assertEqual(corpus[0]['title'], '')
            query = json.loads((out / 'queries.jsonl').read_text())
            self.assertEqual(query['id'], 'rubq-retrieval:test:query:0')
            self.assertNotEqual(query['id'], corpus[1]['id'])
            qrels = [json.loads(line) for line in (out / 'qrels.jsonl').read_text().splitlines()]
            self.assertEqual([r['relevance'] for r in qrels], [1, 0])

    def test_duplicate_query_or_qrel_rejected_without_success_manifest(self):
        for name in ('queries.jsonl', 'test.jsonl'):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d); raw = fixture(root); path = raw / name
                with path.open('a') as f: f.write(path.read_text().splitlines()[0] + '\n')
                with self.assertRaisesRegex(ValueError, 'Duplicate'): imp.convert(raw, root / 'out', verify=False)
                self.assertFalse((root / 'out' / 'manifest.json').exists())

    def test_missing_reference_and_invalid_grade_rejected(self):
        for row in ({'query-id': '0', 'corpus-id': 'missing', 'score': 1},
                    {'query-id': 'missing', 'corpus-id': '78', 'score': 1},
                    {'query-id': '0', 'corpus-id': '78', 'score': True}):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d); raw = fixture(root); (raw / 'test.jsonl').write_text(json.dumps(row) + '\n')
                with self.assertRaises(ValueError): imp.convert(raw, root / 'out', verify=False)
                self.assertFalse((root / 'out' / 'manifest.json').exists())

    def test_unexpected_zip_member_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); raw = fixture(root)
            with zipfile.ZipFile(raw / 'corpus.jsonl.zip', 'a') as z: z.writestr('../escaped.py', 'raise Exception()')
            with self.assertRaisesRegex(ValueError, 'ZIP member'): imp.convert(raw, root / 'out', verify=False)
            self.assertFalse((root / 'escaped.py').exists())

    def test_output_refused_and_gzip_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); raw = fixture(root)
            imp.convert(raw, root / 'one', verify=False); imp.convert(raw, root / 'two', verify=False)
            self.assertEqual((root / 'one' / 'corpus.jsonl.gz').read_bytes(), (root / 'two' / 'corpus.jsonl.gz').read_bytes())
            with self.assertRaises(ValueError): imp.convert(raw, root / 'one', verify=False)

    def test_upstream_sha_and_git_blob_verified(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'data'; path.write_bytes(b'abc')
            imp.verify_file(path, {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()})
            imp.verify_file(path, {'bytes': 3, 'git_blob_sha1': hashlib.sha1(b'blob 3\0abc').hexdigest()})
            for expected in ({'bytes': 4}, {'bytes': 3, 'sha256': '0' * 64}, {'bytes': 3, 'git_blob_sha1': '0' * 40}):
                with self.assertRaises(ValueError): imp.verify_file(path, expected)


if __name__ == '__main__': unittest.main()
