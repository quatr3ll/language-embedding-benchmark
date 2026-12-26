"""Offline tests for the top-level benchmark command."""
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('bench', Path(__file__).resolve().parents[1] / 'bench.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'data'
        self.ev = bench.load_eval()
        for patch in (mock.patch.object(bench, 'load_eval', return_value=self.ev),
                      mock.patch.object(bench.subprocess, 'run', side_effect=AssertionError('import')),
                      mock.patch.object(bench.urllib.request, 'urlopen', side_effect=AssertionError('network'))):
            patch.start()
            self.addCleanup(patch.stop)

    def cli(self, *args):
        bench.main(['--data', str(self.data), *args])

    def public_cache(self):
        root = self.data / 'belebele'
        root.mkdir(parents=True)
        pairs = dict.fromkeys(bench.BELEBELE_PAIRS, {})
        (root / 'manifest.json').write_text(json.dumps({'status': 'complete', 'pairs': pairs}))
        for pair in pairs:
            path = root / pair
            path.mkdir()
            (path / 'manifest.json').write_text('{"files": {}}')
            for name in ('queries.jsonl', 'qrels.jsonl', 'corpus.jsonl.gz'):
                (path / name).touch()

    def package(self):
        local = self.data.parent / 'package'
        index = {'sources': ['sample'], 'sets': {}, 'files': {}}

        def store(name, blob):
            path = local / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
            index['files'][name] = hashlib.sha256(blob).hexdigest()

        row = {'original_id': '1', 'lang': 'en', 'text': 'test'}
        store('corpus/sample.jsonl.gz', gzip.compress(json.dumps(row).encode()))
        doc = {'id': 's:doc:1', 'original_id': '1', 'source': 's', **row}
        digest = hashlib.sha256((json.dumps(doc) + '\n').encode()).hexdigest()
        for name in bench.TECH:
            index['sets'][name] = {'langs': ['en'], 'corpus_sha256': digest}
            store(f'{name}/manifest.json', b'{"source": "s", "files": {}}')
            store(f'{name}/queries.jsonl', b'')
            store(f'{name}/qrels.jsonl', b'')
        (local / 'index.json').write_text(json.dumps(index))
        return local

    def test_offline_empty_cache_does_not_download_or_create_directories(self):
        with self.assertRaisesRegex(SystemExit, '--prepare-only --full'):
            self.cli('--offline', '--model', 'example', '--full')
        self.assertFalse(self.data.exists())

    def test_invalid_options_fail_before_download(self):
        with mock.patch('sys.stderr', new_callable=io.StringIO):
            for options in (['--model', 'x', '--batch', '0'], ['--prepare-only', '--preset', 'e5']):
                with self.assertRaises(SystemExit) as exc:
                    self.cli(*options)
                self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.data.exists())

    def test_prepare_then_check_offline_and_detect_corruption(self):
        self.public_cache()
        self.cli('--prepare-only', '--tech', str(self.package()))
        self.cli('--prepare-only', '--offline')
        self.assertFalse((self.data / 'runs').exists())
        with mock.patch.object(self.ev, 'run', side_effect=SystemExit('encoder')) as run:
            with self.assertRaisesRegex(SystemExit, 'encoder'):
                self.cli('--model', 'example', '--offline', '--preset', 'e5')
            options = run.call_args.args[0]
            self.assertTrue(options.offline)
            self.assertEqual(len(options.dataset), 7)
            self.assertEqual(options.preset, 'e5')
        (self.data / 'tech-en' / 'corpus.jsonl.gz').write_bytes(b'broken')
        with self.assertRaisesRegex(SystemExit, 'checksum mismatch'):
            self.cli('--offline', '--model', 'example')

    def test_interrupted_public_download_can_be_retried(self):
        self.data.mkdir()

        def importer(command):
            raw = Path(command[command.index('--raw') + 1])
            out = Path(command[command.index('--out') + 1])
            raw.mkdir()
            out.mkdir()
            return mock.Mock(returncode=1 if bench.subprocess.run.call_count == 1 else 0)

        bench.subprocess.run.side_effect = importer
        with self.assertRaisesRegex(SystemExit, 'Could not prepare'):
            bench.import_public('belebele', self.data)
        self.assertEqual(list(self.data.iterdir()), [])
        bench.import_public('belebele', self.data)
        self.assertTrue((self.data / 'belebele').is_dir())
        self.assertTrue((self.data / 'belebele-raw').is_dir())

    def test_missing_pair_blocks_partial_results(self):
        self.public_cache()
        self.cli('--prepare-only', '--tech', str(self.package()))
        (self.data / 'belebele/eng_Latn-slk_Latn').rename(self.data / 'missing')
        with self.assertRaisesRegex(SystemExit, 'eng_Latn-slk_Latn'):
            self.cli('--offline', '--model', 'example')


if __name__ == '__main__':
    unittest.main()
