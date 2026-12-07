#!/usr/bin/env python3
"""Offline generation-contract tests: no network/model calls."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('local_generation', Path(__file__).with_name('generate.py'))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

PASSAGE = 'The service starts automatically when the unit is enabled.'
DRAFT = {'question': 'Как включить автоматический запуск службы?', 'answer': 'Включить unit.', 'supporting_quote': PASSAGE}


class GenerationTests(unittest.TestCase):
    def test_exact_supporting_quote_and_russian_question(self):
        self.assertEqual(gen.validate_draft(json.dumps(DRAFT), PASSAGE), DRAFT)
        bad = dict(DRAFT, supporting_quote='Invented quotation from a missing document.')
        with self.assertRaises(ValueError): gen.validate_draft(json.dumps(bad), PASSAGE)
        with self.assertRaises(ValueError): gen.validate_draft(json.dumps(dict(DRAFT, question='What is a service?')), PASSAGE)

    def test_skip_and_invalid_shapes(self):
        self.assertEqual(gen.validate_draft('{"skip_reason":"not substantive"}', ''), {'skip_reason': 'not substantive'})
        for raw in ('[]', '{}', '{"skip_reason":""}', '```json\n{}\n```'):
            with self.assertRaises(ValueError): gen.validate_draft(raw, PASSAGE)

    def test_direct_loopback_no_tools(self):
        client = gen.LocalClient(8080, 'test-local-key')
        reply = {'model': 'local-test', 'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(DRAFT)}}], 'usage': {}}
        with mock.patch.object(client, 'request', return_value=reply) as request:
            client.generate('local-test', {'text': PASSAGE}, 42)
            body = request.call_args.args[2]
            self.assertNotIn('tools', body)
            self.assertEqual(body['tool_choice'], 'none')
            self.assertNotIn('http', body['messages'][0]['content'])
        with mock.patch.object(client, 'request', return_value=dict(reply, model='different')):
            with self.assertRaises(ValueError): client.generate('local-test', {'text': PASSAGE}, 42)

    def test_pending_annotation_and_input_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root / 'input'; source.mkdir()
            row = {'id': 'c1', 'doc_id': 'd1', 'split': 'train', 'query': None, 'query_origin': 'not_generated',
                   'annotation': {'status': 'pending', 'relevant_chunk_ids': [], 'judgments': []}}
            (source / 'candidates.jsonl').write_text(json.dumps(row) + '\n')
            (source / 'chunks.jsonl').write_text(json.dumps({'id': 'c1', 'doc_id': 'd1', 'text': PASSAGE}) + '\n')
            before = (source / 'candidates.jsonl').read_bytes()
            client = mock.Mock(); client.model.return_value = 'local-test'; client.generate.return_value = DRAFT, {'seed': 42}, {}
            with mock.patch('builtins.print'): summary = gen.generate(source, root / 'out', client)
            result = json.loads((root / 'out' / 'candidates.jsonl').read_text())
            self.assertEqual(result['annotation'], row['annotation'])
            self.assertEqual(result['query'], DRAFT['question'])
            self.assertFalse(result['generation']['human_verified'])
            self.assertEqual(summary['failures'], 0)
            self.assertEqual((source / 'candidates.jsonl').read_bytes(), before)
            with self.assertRaises(ValueError): gen.generate(source, root / 'out', client)

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'input.jsonl'; path.write_text('{"id":"same"}\n' * 2)
            with self.assertRaises(ValueError): gen.load_jsonl(path)


if __name__ == '__main__': unittest.main()
