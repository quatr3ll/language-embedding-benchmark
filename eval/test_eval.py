#!/usr/bin/env python3
"""End-to-end CLI regression: actual SQLite build, queries, metrics and cache reuse."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

EVAL = Path(__file__).with_name('eval.py')

class EvalCLI(unittest.TestCase):
    def test_index_build_three_models_and_cache(self):
        with tempfile.TemporaryDirectory(dir=None) as tmp:
            root = Path(tmp)
            rows = [{'id': 'topic#0', 'doc_id': 'topic', 'title': 'service', 'text': 'systemctl enable --now service', 'section': '', 'url': '', 'lang': 'en'},
                    {'id': 'other#0', 'doc_id': 'other', 'title': 'other', 'text': 'garden apples', 'section': '', 'url': '', 'lang': 'en'}]
            (root/'chunks.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            queries = [{'id': 'service-en', 'query': 'systemctl enable', 'relevant_doc_prefixes': ['topic'], 'negative': False},
                       {'id': 'negative-en', 'query': 'apples', 'relevant_doc_prefixes': [], 'negative': True}]
            (root/'queries.json').write_text(json.dumps(queries))
            np.save(root/'queries.npy', np.eye(2, dtype=np.float32))
            cmd = [sys.executable, '-I', '-B', str(EVAL), '--queries', str(root/'queries.json'), '--corpus', str(root/'chunks.jsonl'), '--index-cache', str(root/'cache.sqlite')]
            for model in ('granite', 'harrier', 'gemma'):
                folder = root/model; folder.mkdir()
                (folder/'ids.txt').write_text('topic#0\nother#0\n')
                (folder/'meta.json').write_text(json.dumps({'chunks': 2, 'dim': 2}))
                np.save(folder/'vectors.npy', np.eye(2, dtype=np.float16))
                cmd += ['--query-vectors', model+'='+str(root/'queries.npy'), '--doc-vectors', model+'='+str(folder)]
            for run in ('first', 'cached'):
                result = subprocess.run(cmd+['--out', str(root/run)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                data = json.loads((root/run/'results.json').read_text())
                self.assertEqual(data['chunk_count'], 2)
                self.assertEqual(set(data['models']), {'granite', 'harrier', 'gemma'})
                for model in data['models'].values():
                    self.assertEqual(model['variants']['dense']['metrics']['n'], 1)
                    self.assertEqual(model['variants']['dense']['metrics']['MRR@10'], 1)
                    self.assertEqual(model['variants']['bm25']['metrics']['hit@1'], 1)
            (root/'chunks.jsonl').write_text((root/'chunks.jsonl').read_text()+'\n')
            stale = subprocess.run(cmd+['--out', str(root/'stale')], capture_output=True, text=True)
            self.assertNotEqual(stale.returncode, 0)
            self.assertIn('hashes/version', stale.stderr)

if __name__ == '__main__':
    unittest.main()
