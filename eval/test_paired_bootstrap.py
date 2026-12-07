#!/usr/bin/env python3
"""Offline tests for paired bootstrap intervals. Synthetic data only."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('paired_bootstrap', Path(__file__).with_name('paired_bootstrap.py'))
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)


def results_file(root, name, values, ids=None, stored=None):
    ids = ids or [f'q{i}' for i in range(len(values))]
    rows = [{'query_id': q, 'metrics': {'nDCG@10': v}} for q, v in zip(ids, values)]
    mean = float(np.mean(values)) if stored is None else stored
    data = {'source': 's', 'split': 'test', 'queries': len(rows), 'run_tag': name,
            'metrics': {'nDCG@10': mean}, 'per_query': rows}
    path = Path(root) / f'{name}.json'
    path.write_text(json.dumps(data))
    return path


class PairedBootstrapTest(unittest.TestCase):
    def test_holm(self):
        self.assertEqual(pb.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(pb.holm([0.5, 0.9]), [1.0, 1.0])

    def test_identical_models_not_different(self):
        x = np.random.default_rng(0).random(200)
        out = pb.analyze({'a': {'nDCG@10': x}, 'b': {'nDCG@10': x.copy()}}, ['nDCG@10'], 500, 500)
        pair = out['per_metric']['nDCG@10']['pairs'][0]
        self.assertEqual(pair['mean_diff'], 0.0)
        self.assertEqual(pair['p_sign_flip'], 1.0)
        self.assertEqual(pair['ties'], 200)
        self.assertFalse(pair['significant_holm'])

    def test_clearly_better_model_detected(self):
        rng = np.random.default_rng(1)
        x = rng.random(400)
        y = np.clip(x - 0.1 + rng.normal(0, 0.05, 400), 0, 1)
        out = pb.analyze({'a': {'nDCG@10': x}, 'b': {'nDCG@10': y}}, ['nDCG@10'], 1000, 1000)
        data = out['per_metric']['nDCG@10']
        pair = data['pairs'][0]
        self.assertGreater(pair['ci_low'], 0)
        self.assertTrue(pair['significant_holm'])
        self.assertLess(pair['p_sign_flip'], 0.01)
        self.assertGreater(data['models'][0]['bootstrap_share_rank1'], 0.99)
        self.assertEqual(data['models'][0]['rank_interval'], [1, 1])

    def test_ci_contains_mean_and_deterministic(self):
        x = np.random.default_rng(2).random(300)
        y = np.random.default_rng(3).random(300)
        args = ({'a': {'nDCG@10': x}, 'b': {'nDCG@10': y}}, ['nDCG@10'], 800, 800)
        one, two = pb.analyze(*args, seed=7), pb.analyze(*args, seed=7)
        self.assertEqual(one, two)
        m = one['per_metric']['nDCG@10']['models'][0]
        self.assertLess(m['ci_low'], m['mean'])
        self.assertGreater(m['ci_high'], m['mean'])

    def test_align_reorders_by_query_id(self):
        ids_a, ids_b = ['q1', 'q2', 'q3'], ['q3', 'q1', 'q2']
        a = {'nDCG@10': np.array([1.0, 0.5, 0.0])}
        b = {'nDCG@10': np.array([0.0, 1.0, 0.5])}
        _, aligned = pb.align({'a': (ids_a, a), 'b': (ids_b, b)})
        np.testing.assert_array_equal(aligned['b']['nDCG@10'], [1.0, 0.5, 0.0])

    def test_align_rejects_different_query_sets(self):
        with self.assertRaises(ValueError):
            pb.align({'a': (['q1'], {'m': np.array([1.0])}), 'b': (['q2'], {'m': np.array([1.0])})})

    def test_load_rejects_mean_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            path = results_file(root, 'a', [1.0, 0.0], stored=0.9)
            with self.assertRaises(ValueError):
                pb.load_scores(path, ['nDCG@10'])

    def test_cli_writes_new_directory_only(self):
        with tempfile.TemporaryDirectory() as root:
            a = results_file(root, 'a', [1.0, 0.5, 0.0, 1.0])
            b = results_file(root, 'b', [0.5, 0.5, 0.0, 0.0])
            out = Path(root) / 'out'
            argv = ['--model', f'a={a}', '--model', f'b={b}', '--metric', 'nDCG@10',
                    '--resamples', '200', '--permutations', '200', '--out', str(out)]
            pb.main(argv)
            report = json.loads((out / 'intervals.json').read_text())
            self.assertEqual(report['query_count'], 4)
            self.assertIn('nDCG@10', (out / 'tables.md').read_text())
            with self.assertRaises(SystemExit):
                pb.main(argv)


if __name__ == '__main__':
    unittest.main()
