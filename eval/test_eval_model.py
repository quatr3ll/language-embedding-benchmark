#!/usr/bin/env python3
"""Offline tests for eval/eval_model.py (no GPU, no torch, no downloads)."""
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('eval_model', Path(__file__).with_name('eval_model.py'))
em = importlib.util.module_from_spec(spec)
spec.loader.exec_module(em)
scorer = em.scorer


def _write_canonical_dataset(path: Path, source: str, docs, queries, qrels, *,
                             ignore_identical_ids=False, binary_threshold=1):
    path.mkdir(parents=True, exist_ok=True)
    with gzip.open(path / 'corpus.jsonl.gz', 'wt', encoding='utf-8') as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
    with (path / 'queries.jsonl').open('w', encoding='utf-8') as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')
    with (path / 'qrels.jsonl').open('w', encoding='utf-8') as f:
        for r in qrels:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    manifest = {
        'schema_version': 1,
        'status': 'complete',
        'source': source,
        'corpus_count': len(docs),
        'binary_relevance_threshold': binary_threshold,
        'mteb_reference': {'ignore_identical_ids': ignore_identical_ids},
        'files': {
            name: {'sha256': scorer.sha256(path / name)}
            for name in ('corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')
        },
    }
    (path / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def _make_deterministic_encoder(mapping):
    """Fake encoder mapping text substrings -> fixed 3D vectors; counts calls."""
    calls = []

    def encode_fn(texts, prefix, label):
        calls.append((label, len(texts), prefix))
        rows = []
        for t in texts:
            full = prefix + t
            vec = None
            for key, v in mapping.items():
                if key in full:
                    vec = v
                    break
            rows.append(vec if vec is not None else [0.1, 0.1, 1.0])
        arr = np.asarray(rows, dtype=np.float32)
        arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
        return arr, {'seconds': 0.01, 'rows': len(texts), 'dim': 3, 'truncated_rows': 0}

    return encode_fn, calls


class EvalModelTests(unittest.TestCase):
    def test_multisplit_reuses_corpus_and_computes_language_penalty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / 'tech-en-test'
            docs = [
                {'id': 'tech-en:doc:1', 'original_id': '1', 'source': 'tech-en', 'title': 'Alpha', 'text': 'doc_alpha'},
                {'id': 'tech-en:doc:2', 'original_id': '2', 'source': 'tech-en', 'title': 'Beta', 'text': 'doc_beta'},
            ]
            queries = [
                {'id': 'tech-en:q:en:1', 'original_id': 'q1', 'source': 'tech-en', 'split': 'en', 'text': 'q_en_perfect'},
                {'id': 'tech-en:q:ru:1', 'original_id': 'q1', 'source': 'tech-en', 'split': 'ru', 'text': 'q_ru_wrong'},
            ]
            qrels = [
                {'query_id': 'tech-en:q:en:1', 'corpus_id': 'tech-en:doc:1', 'relevance': 2, 'source': 'tech-en', 'split': 'en'},
                {'query_id': 'tech-en:q:ru:1', 'corpus_id': 'tech-en:doc:1', 'relevance': 2, 'source': 'tech-en', 'split': 'ru'},
            ]
            _write_canonical_dataset(ds, 'tech-en', docs, queries, qrels, binary_threshold=2)

            enc, calls = _make_deterministic_encoder({
                'doc_alpha': [1.0, 0.0, 0.0],
                'doc_beta': [0.0, 1.0, 0.0],
                'q_en_perfect': [1.0, 0.0, 0.0],   # rank 1 -> nDCG = 1.0
                'q_ru_wrong': [0.0, 1.0, 0.0],     # rank 2 -> nDCG = 1/log2(3) ~= 0.6309
            })
            out = root / 'out'
            summary, md = em.evaluate_datasets(
                [ds], out, enc, {'backend': 'fake', 'model': 'dummy', 'max_length': 512},
                query_prefix='Q:', document_prefix='D:', top_k=10, model_label='dummy-model', save_vectors=True,
            )

            # Corpus encoded once, queries encoded twice (en, ru)
            corpus_calls = [c for c in calls if c[0].endswith(':corpus')]
            self.assertEqual(len(corpus_calls), 1)
            self.assertEqual(corpus_calls[0][2], 'D:')
            self.assertEqual(len(summary['runs']), 2)
            by_split = {r['split']: r['metrics'] for r in summary['runs']}
            self.assertAlmostEqual(by_split['en']['nDCG@10'], 1.0, places=5)
            self.assertLess(by_split['ru']['nDCG@10'], 0.7)

            # Language penalty ru - en must be negative
            self.assertEqual(len(summary['language_penalties']), 1)
            pen = summary['language_penalties'][0]
            self.assertEqual(pen['target'], 'tech-en-test/ru')
            self.assertAlmostEqual(pen['penalty'], by_split['ru']['nDCG@10'] - 1.0, places=5)

            # Outputs exist & reference table appears
            self.assertTrue((out / 'summary.json').is_file())
            self.assertTrue((out / 'report.md').is_file())
            self.assertIn('Reference comparison', md)
            self.assertIn('Language penalty', md)
            self.assertTrue(list((out / 'corpus-vectors').rglob('document-vectors.npy')))

    def test_parent_directory_discovery_and_cross_dataset_corpus_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / 'belebele-sample'
            parent.mkdir(parents=True)
            # import_belebele.py writes a top-level summary manifest.json alongside pair subfolders.
            (parent / 'manifest.json').write_text(json.dumps({
                'schema_version': 1, 'status': 'complete', 'source': 'belebele',
                'pairs': {'eng_Latn-eng_Latn': {}, 'eng_Latn-rus_Cyrl': {}},
            }) + '\n', encoding='utf-8')
            docs = [
                {'id': 'belebele:doc:1', 'original_id': '1', 'source': 'belebele', 'text': 'doc_alpha'},
                {'id': 'belebele:doc:2', 'original_id': '2', 'source': 'belebele', 'text': 'doc_beta'},
            ]
            for pair, qtext in (('eng_Latn-eng_Latn', 'q_en_perfect'), ('eng_Latn-rus_Cyrl', 'q_ru_wrong')):
                _write_canonical_dataset(
                    parent / pair, 'belebele', docs,
                    [{'id': f'belebele:q:{pair}:1', 'original_id': '1', 'source': 'belebele', 'split': 'test', 'text': qtext}],
                    [{'query_id': f'belebele:q:{pair}:1', 'corpus_id': 'belebele:doc:1', 'relevance': 1, 'source': 'belebele', 'split': 'test'}],
                )
            enc, calls = _make_deterministic_encoder({
                'doc_alpha': [1.0, 0.0, 0.0],
                'doc_beta': [0.0, 1.0, 0.0],
                'q_en_perfect': [1.0, 0.0, 0.0],
                'q_ru_wrong': [0.0, 1.0, 0.0],
            })
            summary, _ = em.evaluate_datasets(
                [parent], root / 'out', enc, {'backend': 'fake', 'model': 'dummy', 'max_length': 512},
                top_k=10, model_label='dummy',
            )
            # Identical corpus.jsonl.gz across both Belebele pairs -> encoded only once!
            self.assertEqual(len([c for c in calls if c[0].endswith(':corpus')]), 1)
            self.assertEqual(len(summary['runs']), 2)
            self.assertEqual(len(summary['language_penalties']), 1)
            self.assertEqual(summary['language_penalties'][0]['scope'], 'belebele')

    def test_ignore_identical_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / 'rubq-mini'
            docs = [
                {'id': 'rubq:doc:q1', 'original_id': 'q1', 'source': 'rubq', 'text': 'doc_self'},
                {'id': 'rubq:doc:d2', 'original_id': 'd2', 'source': 'rubq', 'text': 'doc_target'},
            ]
            queries = [{'id': 'rubq:q:q1', 'original_id': 'q1', 'source': 'rubq', 'split': 'test', 'text': 'doc_self'}]
            qrels = [{'query_id': 'rubq:q:q1', 'corpus_id': 'rubq:doc:d2', 'relevance': 1, 'source': 'rubq', 'split': 'test'}]
            _write_canonical_dataset(ds, 'rubq', docs, queries, qrels, ignore_identical_ids=True)
            enc, _ = _make_deterministic_encoder({
                'doc_self': [1.0, 0.0, 0.0],
                'doc_target': [0.0, 1.0, 0.0],
            })
            summary, _ = em.evaluate_datasets(
                [ds], root / 'out', enc, {'backend': 'fake', 'model': 'dummy', 'max_length': 512}, top_k=10,
            )
            # Self doc excluded -> d2 is rank 1 -> nDCG@10 = 1.0
            self.assertAlmostEqual(summary['runs'][0]['metrics']['nDCG@10'], 1.0, places=5)

    def test_error_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / 'exists'
            existing.mkdir()
            with self.assertRaises(ValueError):
                em.evaluate_datasets([root], existing, lambda *a: None, {'backend': 'fake', 'model': 'x', 'max_length': 512})
            with self.assertRaises(ValueError):
                em.evaluate_datasets([root], root / 'new', lambda *a: None, {'backend': 'fake', 'model': 'x', 'max_length': 512}, top_k=5)
            with self.assertRaises(ValueError):
                em.discover_datasets([root / 'missing'])
            with self.assertRaises(ValueError):
                em.normalize([[0.0, 0.0]])
            with self.assertRaises(ValueError):
                em.normalize([[float('nan'), 1.0]])

    def test_presets_and_sanitize_tag(self):
        self.assertEqual(em.sanitize_tag('BAAI/bge-m3'), 'BAAI_bge-m3')
        self.assertEqual(em.sanitize_tag('///'), 'custom_model')
        self.assertEqual(em.PRESETS['e5']['query'], 'query: ')
        self.assertEqual(em.PRESETS['qwen-embedding']['padding_side'], 'left')

    def test_splits_filter_top_k_100_and_corrupted_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / 'tech-en-filter'
            docs = [
                {'id': 'tech-en:doc:1', 'original_id': '1', 'source': 'tech-en', 'text': 'doc_alpha'},
                {'id': 'tech-en:doc:2', 'original_id': '2', 'source': 'tech-en', 'text': 'doc_beta'},
            ]
            queries = [
                {'id': 'tech-en:q:en:1', 'original_id': 'q1', 'source': 'tech-en', 'split': 'en', 'text': 'doc_alpha'},
                {'id': 'tech-en:q:ru:1', 'original_id': 'q1', 'source': 'tech-en', 'split': 'ru', 'text': 'doc_beta'},
            ]
            qrels = [
                {'query_id': 'tech-en:q:en:1', 'corpus_id': 'tech-en:doc:1', 'relevance': 2, 'source': 'tech-en', 'split': 'en'},
                {'query_id': 'tech-en:q:ru:1', 'corpus_id': 'tech-en:doc:1', 'relevance': 2, 'source': 'tech-en', 'split': 'ru'},
            ]
            _write_canonical_dataset(ds, 'tech-en', docs, queries, qrels, binary_threshold=2)
            enc, _ = _make_deterministic_encoder({'doc_alpha': [1.0, 0.0, 0.0], 'doc_beta': [0.0, 1.0, 0.0]})
            summary, md = em.evaluate_datasets(
                [ds], root / 'out', enc, {'backend': 'fake', 'model': 'dummy', 'max_length': 512},
                splits=['ru'], top_k=100, model_label='only-ru',
            )
            self.assertEqual([r['split'] for r in summary['runs']], ['ru'])
            self.assertIn('Recall@100', summary['runs'][0]['metrics'])
            self.assertEqual(summary['language_penalties'], [])
            self.assertNotIn('—', md.split('## Reference comparison')[0])

            # Corrupt queries.jsonl -> checksum mismatch must fail fast
            with (ds / 'queries.jsonl').open('a', encoding='utf-8') as f:
                f.write('\n')
            with self.assertRaises(ValueError):
                em.evaluate_datasets(
                    [ds], root / 'out2', enc, {'backend': 'fake', 'model': 'dummy', 'max_length': 512},
                )

    def test_prefixed_belebele_penalty_all_tech_references_and_duplicate_dataset_rejected(self):
        # Prefixed Belebele directory names must still compute language penalty
        penalties = em.compute_language_penalties([
            {'dataset': 'belebele-eng_Latn-eng_Latn', 'source': 'belebele', 'split': 'test', 'metrics': {'nDCG@10': 0.95}},
            {'dataset': 'belebele-eng_Latn-rus_Cyrl', 'source': 'belebele', 'split': 'test', 'metrics': {'nDCG@10': 0.85}},
        ])
        self.assertEqual(len(penalties), 1)
        self.assertAlmostEqual(penalties[0]['penalty'], -0.10, places=5)

        # All 8 published tech cells must be present in REFERENCE_NDCG10
        for ds in ('tech-en', 'tech-mixed'):
            for sp in ('ru', 'en', 'sk', 'sk_nodiac'):
                self.assertIn(f'{ds}/{sp}', em.REFERENCE_NDCG10)
                self.assertEqual(em._reference_key(f'{ds}-20261205', ds, sp), f'{ds}/{sp}')

        # Duplicate dataset names must fail fast before encoding
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = [{'id': 'd:1', 'original_id': '1', 'source': 'tech-en', 'text': 'doc_alpha'}]
            queries = [{'id': 'q:1', 'original_id': '1', 'source': 'tech-en', 'split': 'ru', 'text': 'doc_alpha'}]
            qrels = [{'query_id': 'q:1', 'corpus_id': 'd:1', 'relevance': 2, 'source': 'tech-en', 'split': 'ru'}]
            ds1 = root / 'a' / 'dup'
            ds2 = root / 'b' / 'dup'
            _write_canonical_dataset(ds1, 'tech-en', docs, queries, qrels, binary_threshold=2)
            _write_canonical_dataset(ds2, 'tech-en', docs, queries, qrels, binary_threshold=2)
            enc, calls = _make_deterministic_encoder({'doc_alpha': [1.0, 0.0, 0.0]})
            with self.assertRaises(ValueError):
                em.evaluate_datasets(
                    [ds1, ds2], root / 'out', enc, {'backend': 'fake', 'model': 'dummy', 'max_length': 512},
                )
            self.assertEqual(calls, [])

    def test_reference_key_natural162_and_orig162(self):
        self.assertEqual(em._reference_key('tech-en-20261205', 'ru-tech-en', 'ru'), 'tech-en/ru')
        self.assertEqual(em._reference_key('tech-en-20261206-natural162', 'ru-tech-en', 'ru'), 'tech-en-natural/ru')
        self.assertEqual(em._reference_key('tech-mixed-20261206-natural162', 'ru-tech-mixed', 'ru'), 'tech-mixed-natural/ru')
        self.assertIsNone(em._reference_key('tech-en-20261206-orig162', 'ru-tech-en', 'ru'))
        self.assertIsNone(em._reference_key('tech-mixed-20261206-orig162', 'ru-tech-mixed', 'ru'))

        self.assertIn('tech-en-natural/ru', em.REFERENCE_NDCG10)
        self.assertIn('tech-mixed-natural/ru', em.REFERENCE_NDCG10)
        self.assertEqual(len(em.REFERENCE_NDCG10['tech-en-natural/ru']), 9)
        self.assertEqual(len(em.REFERENCE_NDCG10['tech-mixed-natural/ru']), 9)
        self.assertAlmostEqual(em.REFERENCE_NDCG10['tech-en-natural/ru']['EmbeddingGemma-300M'], 0.430, places=3)
        self.assertAlmostEqual(em.REFERENCE_NDCG10['tech-mixed-natural/ru']['EmbeddingGemma-300M'], 0.412, places=3)

        base_summary = {
            'encoder': {'backend': 'fake', 'model': 'dummy', 'max_length': 512},
            'query_prefix': '',
            'document_prefix': '',
            'wall_seconds': 1.0,
            'language_penalties': [],
        }
        metrics = {'nDCG@10': 0.400, 'MRR@10': 0.400, 'Recall@10': 0.500, 'JudgedFractionOfReturned@10': 1.0}
        md_nat = em.render_markdown('dummy', {
            **base_summary,
            'runs': [{'dataset': 'tech-en-20261206-natural162', 'source': 'ru-tech-en', 'split': 'ru', 'queries': 162, 'metrics': metrics}],
        })
        self.assertIn('| tech-en-natural/ru |', md_nat)
        self.assertIn('EmbeddingGemma-300M (0.4300)', md_nat)

        md_orig = em.render_markdown('dummy', {
            **base_summary,
            'runs': [{'dataset': 'tech-en-20261206-orig162', 'source': 'ru-tech-en', 'split': 'ru', 'queries': 162, 'metrics': metrics}],
        })
        self.assertNotIn('Reference comparison', md_orig)

    def test_cli_validation_and_llama_server_env(self):
        import io
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / 'ds'
            ds.mkdir()
            for bad_args in (
                ['--model', 'x', '--dataset', str(ds), '--out', str(root / 'o1'), '--batch', '0'],
                ['--model', 'x', '--dataset', str(ds), '--out', str(root / 'o2'), '--max-length', '0'],
                ['--model', 'x', '--dataset', str(ds), '--out', str(root / 'o3'), '--top-k', '5'],
                ['--gguf', str(root / 'm.gguf'), '--dataset', str(ds), '--out', str(root / 'o4')],
            ):
                with mock.patch.dict('os.environ', {}, clear=False), \
                     mock.patch('sys.stderr', new_callable=io.StringIO):
                    with mock.patch.dict('os.environ', {'LLAMA_SERVER': ''}):
                        with self.assertRaises(SystemExit) as ctx:
                            em.main(bad_args)
                        self.assertEqual(ctx.exception.code, 2)

    def test_undergraded_technical_scores_get_no_rank(self):
        def row(dataset, source, split, judged):
            return {'dataset': dataset, 'source': source, 'split': split, 'queries': 1, 'metrics': {
                'nDCG@10': 0.3, 'MRR@10': 0.3, 'Recall@10': 0.3, 'JudgedFractionOfReturned@10': judged}}

        def render(*rows):
            return em.render_markdown('m', {
                'encoder': {'backend': 'b', 'model': 'm', 'max_length': 512}, 'query_prefix': '',
                'document_prefix': '', 'wall_seconds': 1.0, 'runs': rows, 'language_penalties': []})

        low = render(row('tech-en', 'ru-tech-en', 'ru', 0.949))
        self.assertIn('| tech-en/ru | 0.3000 | provisional, 94% graded | EmbeddingGemma-300M (0.4860) | — |', low)
        self.assertIn('**Provisional**', low)
        full = render(row('tech-en', 'ru-tech-en', 'ru', 0.95), row('eng_Latn-rus_Cyrl', 'belebele', 'test', 0.1))
        self.assertIn('| tech-en/ru | 0.3000 | 9/10 |', full)
        self.assertIn('| belebele/eng_Latn-rus_Cyrl | 0.3000 | 9/10 |', full)
        self.assertNotIn('rovisional', full)

    def test_rubq_retrieval_reference_key_and_report(self):
        self.assertEqual(em._reference_key('rubq', 'rubq-retrieval', 'test'), 'rubq/test')
        self.assertEqual(em._reference_key('rubq', 'rubq', 'test'), 'rubq/test')
        self.assertIsNone(em._reference_key('rubq', 'rubq-retrieval', 'dev'))
        self.assertIsNone(em._reference_key('rubq', 'other', 'test'))
        md = em.render_markdown('m', {
            'encoder': {'backend': 'b', 'model': 'm', 'max_length': 512}, 'query_prefix': '',
            'document_prefix': '', 'wall_seconds': 1.0, 'language_penalties': [],
            'runs': [{
                'dataset': 'rubq', 'source': 'rubq-retrieval', 'split': 'test', 'queries': 1,
                'metrics': {'nDCG@10': 0.7000, 'MRR@10': 0.7000, 'Recall@10': 0.8000, 'JudgedFractionOfReturned@10': 0.1},
            }],
        })
        self.assertIn('| rubq/test | 0.7000 | 2/10 | BGE-M3 (0.7132) |', md)
        self.assertNotIn('rovisional', md)


if __name__ == '__main__':
    unittest.main()
