#!/usr/bin/env python3
"""Offline synthetic Belebele import tests; never download from the network."""
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('belebele_import', Path(__file__).with_name('import_belebele.py'))
imp = importlib.util.module_from_spec(spec); spec.loader.exec_module(imp)

PASSAGES = {'https://x/b': {'eng_Latn': 'Passage B', 'rus_Cyrl': 'Абзац Б', 'slk_Latn': 'Odsek B'},
            'https://x/a': {'eng_Latn': 'Passage A', 'rus_Cyrl': 'Абзац А', 'slk_Latn': 'Odsek A'}}
QUESTIONS = [('https://x/b', 1), ('https://x/b', 2), ('https://x/a', 1)]


def row(lang, link, qn, question=None):
    return {'link': link, 'question_number': qn, 'flores_passage': PASSAGES[link][lang],
            'question': question or f'{lang} question {link[-1]}{qn}', 'mc_answer1': 'x', 'correct_answer_num': '1',
            'dialect': lang, 'ds': '2023-05-03'}


def fixture(root, order=None, edit=None):
    raw = root / 'raw'; raw.mkdir()
    for lang in imp.QUERY_LANGS:
        keys = QUESTIONS if lang == 'eng_Latn' else (order or list(reversed(QUESTIONS)))
        rows = [row(lang, *key) for key in keys]
        if edit and lang in edit: edit[lang](rows)
        (raw / f'{lang}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return raw


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as f: return [json.loads(line) for line in f]
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class ImportTests(unittest.TestCase):
    def test_pairs_share_english_corpus_and_query_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); out = root / 'out'
            summary = imp.convert(fixture(root), out, verify=False)
            self.assertEqual(sorted(summary['pairs']), ['eng_Latn-eng_Latn', 'eng_Latn-rus_Cyrl', 'eng_Latn-slk_Latn'])
            corpora = {p: (out / p / 'corpus.jsonl.gz').read_bytes() for p in summary['pairs']}
            self.assertEqual(len(set(corpora.values())), 1)
            corpus = read(out / 'eng_Latn-rus_Cyrl' / 'corpus.jsonl.gz')
            # English first-appearance order, as in MTEB: b before a.
            self.assertEqual([(c['id'], c['mteb_id'], c['text'], c['title']) for c in corpus],
                             [('belebele:doc:0', 'C0', 'Passage B', ''), ('belebele:doc:1', 'C1', 'Passage A', '')])
            ids = {p: [q['id'] for q in read(out / p / 'queries.jsonl')] for p in summary['pairs']}
            self.assertEqual(len({tuple(v) for v in ids.values()}), 1)

    def test_qrels_follow_links_when_file_order_differs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); out = root / 'out'
            imp.convert(fixture(root), out, verify=False)
            queries = read(out / 'eng_Latn-rus_Cyrl' / 'queries.jsonl')
            qrels = {r['query_id']: r['corpus_id'] for r in read(out / 'eng_Latn-rus_Cyrl' / 'qrels.jsonl')}
            by_text = {q['text']: (q, qrels[q['id']]) for q in queries}
            q, doc = by_text['rus_Cyrl question a1']
            self.assertEqual((q['id'], doc, q['lang'], q['mteb_id']), ('belebele:test:query:2', 'belebele:doc:1', 'ru', 'Q0'))
            self.assertEqual(q['original_id'], 'https://x/a#q1')
            manifest = json.loads((out / 'eng_Latn-rus_Cyrl' / 'manifest.json').read_text())
            self.assertEqual((manifest['corpus_count'], manifest['queries_per_split'], manifest['query_lang']),
                             (2, {'test': 3}, 'rus_Cyrl'))
            self.assertEqual(manifest['mteb_reference']['subset'], 'eng_Latn-rus_Cyrl')

    def test_invalid_upstream_rejected_without_output(self):
        def dup_text(rows): rows[1]['question'] = rows[0]['question']
        def other_passage(rows): rows[1]['flores_passage'] = 'Different'
        def drop(rows): rows.pop()
        def wrong_dialect(rows): rows[0]['dialect'] = 'ukr_Cyrl'
        def bad_number(rows): rows[0]['question_number'] = '1'
        def space_link(rows): rows[0]['link'] = 'https://x/ b'
        cases = {'duplicate question text': dup_text, 'several passage texts': other_passage,
                 'question keys differ': drop, 'dialect': wrong_dialect, 'question_number': bad_number,
                 'whitespace-free': space_link}
        for message, edit in cases.items():
            with self.subTest(message), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                raw = fixture(root, edit={'rus_Cyrl': edit})
                with self.assertRaisesRegex(ValueError, message): imp.convert(raw, root / 'out', verify=False)
                self.assertFalse((root / 'out').exists())

    def test_existing_output_and_pinned_hashes_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); raw = fixture(root); (root / 'out').mkdir()
            with self.assertRaisesRegex(ValueError, 'must be new'): imp.convert(raw, root / 'out', verify=False)
            with self.assertRaisesRegex(ValueError, 'byte-size mismatch'): imp.convert(raw, root / 'out2', verify=True)
            self.assertFalse((root / 'out2').exists())

    def test_pinned_direction_is_english_corpus(self):
        self.assertEqual(imp.CORPUS_LANG, 'eng_Latn')
        self.assertIn('rus_Cyrl', imp.QUERY_LANGS)
        self.assertEqual(imp.EXPECTED, {'corpus': 488, 'queries': 900, 'qrels': 900})


if __name__ == '__main__': unittest.main()
