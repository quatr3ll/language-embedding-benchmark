#!/usr/bin/env python3
"""Offline dense-runner tests; no model loading, downloads or GPU use."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('dense_qrels', Path(__file__).with_name('dense_qrels.py'))
dense = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dense)


class DenseTests(unittest.TestCase):
    def test_original_id_excluded_before_truncation(self):
        got = dense.ordered_top([1., .8, .7], ['42', '1', '2'], '42', 2)
        self.assertEqual(got.tolist(), [1, 2])

    def test_ties_resolved_by_corpus_row(self):
        got = dense.ordered_top([.5, .8, .8, .8], ['0', '1', '2', '3'], 'x', 2)
        self.assertEqual(got.tolist(), [1, 2])

    def test_no_exclusion_mode(self):
        self.assertEqual(dense.ordered_top([1., .8], ['42', '1'], '42', 1, False).tolist(), [0])

    def test_nonfinite_scores_rejected(self):
        with self.assertRaises(ValueError): dense.ordered_top([float('nan')], ['1'], 'x', 1)

    def test_normalized_float32_and_validation(self):
        result = dense.normalize([[3, 4], [0, 2]], 2)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), [1, 1])
        for bad in ([[0, 0]], [[float('inf'), 0]], [[1, 2, 3]]):
            with self.assertRaises(ValueError): dense.normalize(bad, 2)

    def test_title_composition(self):
        self.assertEqual(dense.document_text({'title': 'T', 'text': 'D'}), 'T\nD')
        self.assertEqual(dense.document_text({'text': 'D'}), 'D')

    def test_untrusted_modules_paths_and_activations_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            for row in [dict(type='evil.Model', path=''),
                        dict(type='sentence_transformers.models.Pooling', path='../escape'),
                        dict(type='sentence_transformers.models.Pooling', path='/escape')]:
                (path / 'modules.json').write_text(json.dumps([row]))
                with self.assertRaises(ValueError): dense.validate_snapshot(path, 'a' * 40)
            (path / 'modules.json').write_text(json.dumps([dict(type='sentence_transformers.models.Dense', path='')]))
            (path / 'config.json').write_text(json.dumps({'activation_function': 'torch.evil.Code'}))
            with self.assertRaises(ValueError): dense.validate_snapshot(path, 'a' * 40)

    def test_manifest_hashes_and_bad_revision(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / 'modules.json').write_text(json.dumps([dict(type='sentence_transformers.models.Pooling', path='')]))
            hashes = dense.validate_snapshot(path, 'a' * 40)
            self.assertEqual(hashes['modules.json']['sha256'], dense.scorer.sha256(path / 'modules.json'))
            with self.assertRaises(ValueError): dense.validate_snapshot(path, 'main')

    def test_all_models_have_immutable_revision(self):
        self.assertEqual(set(dense.REVISIONS), set(dense.MODELS))
        self.assertTrue(all(len(rev) == 40 for rev in dense.REVISIONS.values()))


if __name__ == '__main__': unittest.main()
