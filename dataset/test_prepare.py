"""Offline synthetic fixtures: no corpus files, encoder, or network required."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

MODULE_PATH = Path(__file__).with_name("prepare.py")
spec = importlib.util.spec_from_file_location("dataset_prepare", MODULE_PATH)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def fixture(source="alpha", topic="configuration", docs=80, chunks=3, lang="en"):
    return [
        {"id": f"{source}/{topic}/doc-{doc}#{chunk}",
         "doc_id": f"{source}/{topic}/doc-{doc}", "source": source, "lang": lang,
         "title": f"Synthetic document {doc}", "section": "Example section",
         "text": f"Synthetic text {doc}/{chunk}. Not a real document.",
         "tokens": 12, "extra": {"preserve": [True, "текст"]}}
        for doc in range(docs) for chunk in range(chunks)
    ]


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.corpus = self.root / "corpus.jsonl"
        self.diagnostic = self.root / "weak.json"
        self.diagnostic.write_text("[]", encoding="utf-8")
        self.rows = (fixture() + fixture("alpha", "reference") + fixture("beta")
                     + fixture("gamma", "configuration", docs=3, chunks=1))
        self.write_rows(self.rows)

    def write_rows(self, rows):
        self.corpus.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def run_prepare(self, name="out", **kwargs):
        return prepare.prepare(self.corpus, self.root / name, diagnostic_queries=self.diagnostic, **kwargs)

    def read_candidates(self, name="out"):
        return [json.loads(line) for line in (self.root / name / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]

    def assert_invalid(self, raw):
        self.corpus.write_bytes(raw)
        with self.assertRaises(prepare.InputError):
            self.run_prepare()
        self.assertFalse((self.root / "out").exists())

    def test_determinism_and_seed_variation(self):
        self.run_prepare("one", seed=42)
        self.run_prepare("two", seed=42)
        for filename in ("chunks.jsonl", "candidates.jsonl", "manifest.json"):
            self.assertEqual((self.root / "one" / filename).read_bytes(), (self.root / "two" / filename).read_bytes())
        self.run_prepare("three", seed=43)
        self.assertNotEqual(self.read_candidates("one"), self.read_candidates("three"))

    def test_document_split_and_target_sizes(self):
        manifest = self.run_prepare(sample_size=120)
        candidates = self.read_candidates()
        assignments = {}
        document_counts = {}
        for row in candidates:
            self.assertEqual(row["split"], prepare.document_split(row["doc_id"], 42, 0.2))
            self.assertEqual(assignments.setdefault(row["doc_id"], row["split"]), row["split"])
            document_counts[row["doc_id"]] = document_counts.get(row["doc_id"], 0) + 1
        self.assertTrue(any(count > 1 for count in document_counts.values()))
        self.assertEqual(manifest["split_sizes"], {"train": 96, "test": 24})
        self.assertEqual({split: sum(r["split"] == split for r in candidates) for split in ("train", "test")},
                         manifest["split_sizes"])
        # Reordering corpus can change sampled chunks, never the doc assignment.
        self.write_rows(list(reversed(self.rows)))
        self.run_prepare("reversed", sample_size=120)
        for row in self.read_candidates("reversed"):
            if row["doc_id"] in assignments:
                self.assertEqual(row["split"], assignments[row["doc_id"]])

    def test_source_then_topic_balance_and_sparse_backfill(self):
        self.write_rows(fixture() + fixture("alpha", "reference") + fixture("beta"))
        self.run_prepare(sample_size=60)
        for split, size in (("train", 48), ("test", 12)):
            rows = [row for row in self.read_candidates() if row["split"] == split]
            self.assertEqual(len([r for r in rows if r["source"] == "alpha"]), size // 2)
            self.assertEqual(len([r for r in rows if r["source"] == "beta"]), size // 2)
            for topic in ("configuration", "reference"):
                self.assertEqual(len([r for r in rows if r["source"] == "alpha" and r["topic_hint"] == topic]), size // 4)
        self.assertEqual(prepare.allocate({"a": 1, "b": 20}, 10, prepare.rng_for(42)), {"a": 1, "b": 9})

    def test_language_filter_and_diagnostic_boundary_quarantine(self):
        self.rows += fixture("alpha", "configuration", lang="ru", docs=1)
        # Use distinct IDs/doc_ids for a translated document.
        self.rows[-3:] = [{**r, "id": r["id"].replace("alpha/", "alpha/ru/", 1),
                           "doc_id": r["doc_id"].replace("alpha/", "alpha/ru/", 1)} for r in self.rows[-3:]]
        self.write_rows(self.rows)
        prefix = "alpha/configuration"
        self.diagnostic.write_text(json.dumps([{"relevant_doc_prefixes": [prefix]}]), encoding="utf-8")
        manifest = self.run_prepare()
        self.assertTrue(all(row["corpus_lang"] == "en" for row in self.read_candidates()))
        self.assertTrue(all(not prepare.matches_prefix(row["doc_id"], [prefix]) for row in self.read_candidates()))
        self.assertEqual(manifest["excluded_rows"]["diagnostic_document"], 240)
        self.assertEqual(manifest["excluded_rows"]["language"], 3)
        self.assertTrue(prepare.matches_prefix("Systemd/config", ["Systemd"]))
        self.assertFalse(prepare.matches_prefix("Systemd-networkd", ["Systemd"]))

    def test_preserves_ids_text_metadata_and_empty_annotation(self):
        source_bytes = self.corpus.read_bytes()
        manifest = self.run_prepare()
        originals = {row["id"]: row for row in self.rows}
        sampled = [json.loads(line) for line in (self.root / "out" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(sampled), 60)
        self.assertEqual(len({r["id"] for r in sampled}), 60)
        for row in sampled:
            self.assertEqual(row, originals[row["id"]])
        self.assertEqual([r["id"] for r in sampled], [r["id"] for r in self.read_candidates()])
        self.assertEqual(self.corpus.read_bytes(), source_bytes)
        self.assertEqual(manifest["corpus_sha256"], hashlib.sha256(source_bytes).hexdigest())
        for row in self.read_candidates():
            self.assertIsNone(row["query"])
            self.assertIsNone(row["generation"])
            self.assertEqual(row["query_origin"], "not_generated")
            self.assertEqual(row["annotation"]["status"], "pending")
            self.assertEqual(row["annotation"]["relevant_chunk_ids"], [])
            self.assertEqual(row["annotation"]["judgments"], [])

    def test_existing_directory_or_file_preserved(self):
        for name, directory in (("directory", True), ("file", False)):
            out = self.root / name
            if directory:
                out.mkdir()
                marker = out / "candidates.jsonl"
            else:
                marker = out
            marker.write_bytes(b"previous human edits\n")
            with self.assertRaises(prepare.InputError):
                self.run_prepare(name)
            self.assertEqual(marker.read_bytes(), b"previous human edits\n")

    def test_malformed_json_and_encoding(self):
        for raw in (b"not-json\n", b"\n", b"[]\n", b"\xff\n", b'{"id": NaN}\n', b'{"id": 1e999}\n'):
            with self.subTest(raw=raw):
                self.assert_invalid(raw)

    def test_missing_or_wrong_fields(self):
        for field in ("id", "doc_id", "source", "lang", "text"):
            for value in (None, "", 7, " "):
                with self.subTest(field=field, value=value):
                    self.assert_invalid((json.dumps({**self.rows[0], field: value}) + "\n").encode())
        for field, value in (("tokens", True), ("tokens", -1), ("title", []), ("topic", "")):
            with self.subTest(field=field, value=value):
                self.assert_invalid((json.dumps({**self.rows[0], field: value}) + "\n").encode())

    def test_duplicate_ids_even_outside_selected_language(self):
        self.write_rows([self.rows[0], {**self.rows[0], "lang": "ru"}])
        with self.assertRaisesRegex(prepare.InputError, "duplicate chunk ID"):
            self.run_prepare()
        self.assertFalse((self.root / "out").exists())

    def test_inconsistent_document_metadata(self):
        self.write_rows([self.rows[0], {**self.rows[1], "source": "different"}])
        with self.assertRaisesRegex(prepare.InputError, "inconsistent metadata"):
            self.run_prepare()

    def test_invalid_parameters_empty_or_insufficient_corpus(self):
        for kwargs in ({"sample_size": 0}, {"sample_size": -1}, {"test_fraction": float("nan")},
                       {"test_fraction": 0}, {"test_fraction": 1}, {"seed": True}, {"language": ""}):
            with self.subTest(kwargs=kwargs), self.assertRaises(prepare.InputError):
                self.run_prepare(**kwargs)
        for rows in ([], [self.rows[0]]):
            self.write_rows(rows)
            with self.assertRaisesRegex(prepare.InputError, "only .* available"):
                self.run_prepare()
            self.assertFalse((self.root / "out").exists())

    def test_invalid_diagnostic_inputs(self):
        for value in ({}, [1], [{}], [{"relevant_doc_prefixes": [""]}], [{"relevant_doc_prefixes": "prefix"}]):
            self.diagnostic.write_text(json.dumps(value), encoding="utf-8")
            with self.subTest(value=value), self.assertRaises(prepare.InputError):
                self.run_prepare()
            self.assertFalse((self.root / "out").exists())

    def test_corpus_changed_between_passes_no_output(self):
        original = prepare.records
        passes = 0

        def changed(path, digest):
            nonlocal passes
            passes += 1
            if passes == 2:
                # Syntactically valid whitespace change, identical parsed records.
                self.corpus.write_bytes(b" " + self.corpus.read_bytes())
            yield from original(path, digest)

        with mock.patch.object(prepare, "records", changed), self.assertRaisesRegex(prepare.InputError, "changed between passes"):
            self.run_prepare()
        self.assertFalse((self.root / "out").exists())

    def test_topic_metadata_proxy(self):
        base = self.rows[0]
        self.assertEqual(prepare.topic_hint({**base, "topic": "human-defined-topic"}), "human-defined-topic")
        self.assertEqual(prepare.topic_hint({**base, "doc_id": "archwiki/en/Example", "lang": "en", "source": "archwiki"}), "flat")
        self.assertEqual(prepare.topic_hint({**base, "doc_id": "man-arch/example.5", "source": "man-arch"}), "man-section-5")

    def test_isolated_cli_end_to_end_and_preservation(self):
        command = [sys.executable, "-I", str(MODULE_PATH), "--corpus", str(self.corpus),
                   "--out", str(self.root / "cli"), "--diagnostic-queries", str(self.diagnostic),
                   "--sample-size", "20", "--seed", "7"]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("20 unreviewed candidates", result.stdout)
        saved = (self.root / "cli" / "candidates.jsonl").read_bytes()
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertEqual((self.root / "cli" / "candidates.jsonl").read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
