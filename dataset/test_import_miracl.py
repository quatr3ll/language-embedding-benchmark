"""Offline, synthetic tests for the MIRACL importer; no downloaded code runs."""

import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

MODULE = Path(__file__).with_name("import_miracl.py")
spec = importlib.util.spec_from_file_location("import_miracl", MODULE)
miracl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(miracl)


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.output = self.root / "output"
        self.rows = [{"docid": "123#0", "title": "Заголовок", "text": "Первый текст."},
                     {"docid": "456#1", "title": "", "text": "Второй текст."}]
        self.contents = {"corpus/docs-0.jsonl.gz": None,
                         "queries/train.tsv": b"1\tTrain question\n2\tSecond question\n",
                         "queries/dev.tsv": "1\tВопрос разработки\n".encode(),
                         "queries/testA.tsv": b"1\tTest A question\n",
                         "queries/testB.tsv": b"1\tTest B question\n",
                         "qrels/train.tsv": b"1\tQ0\t123#0\t1\n1\tQ0\t456#1\t0\n2\tQ0\t456#1\t2\n",
                         "qrels/dev.tsv": b"1\tQ0\t123#0\t1\n"}
        self.refresh()

    def refresh(self):
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows).encode()
        if self.contents["corpus/docs-0.jsonl.gz"] is None:
            self.contents["corpus/docs-0.jsonl.gz"] = gzip.compress(payload, mtime=0)
        entries = []
        recorded = []
        for name, content in self.contents.items():
            path = self.raw / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            kind = name.split("/")[0]
            entry = {"local_name": name, "kind": kind, "size_bytes": len(content),
                     "upstream_sha256": hashlib.sha256(content).hexdigest(),
                     "url": "https://example.invalid/synthetic/" + name,
                     "revision": "synthetic-offline-fixture", "repo": "synthetic/offline",
                     "upstream_path": name}
            if kind in ("queries", "qrels"):
                entry["split"] = Path(name).stem
            entries.append(entry)
            recorded.append({**entry, **miracl.file_hashes(path)})
        self.plan = {"source": "miracl-ru", "revisions": miracl.REVISIONS, "files": entries}
        self.manifest = {"status": "complete", "revisions": miracl.REVISIONS, "files": recorded}

    def change_rows(self, rows):
        self.rows = rows
        self.contents["corpus/docs-0.jsonl.gz"] = None
        self.refresh()

    def run_import(self, **kwargs):
        with mock.patch.object(miracl, "log"):
            return miracl.import_dataset(self.raw, self.output, self.plan, self.manifest, **kwargs)

    def assert_blocked(self, message=None):
        with self.assertRaises(miracl.ImportError) as caught:
            self.run_import()
        if message:
            self.assertIn(message, str(caught.exception))
        self.assertFalse((self.output / "manifest.json").exists())
        return caught.exception

    def test_schema_counts_splits_zeros_and_shared_corpus(self):
        manifest = self.run_import(expected_queries={"train": 2, "dev": 1})
        with gzip.open(self.output / "corpus.jsonl.gz", "rt", encoding="utf-8") as handle:
            docs = [json.loads(line) for line in handle]
        self.assertEqual(docs[0], {"id": "miracl-ru:doc:123#0", "original_id": "123#0",
                                  "source": "miracl-ru", "lang": "ru", "title": "Заголовок", "text": "Первый текст."})
        queries = [json.loads(line) for line in (self.output / "queries.jsonl").read_text().splitlines()]
        self.assertEqual(queries[2], {"id": "miracl-ru:dev:query:1", "original_id": "1",
                                     "source": "miracl-ru", "split": "dev", "lang": "ru", "text": "Вопрос разработки"})
        self.assertEqual({q["split"] for q in queries}, {"train", "dev", "testA", "testB"})
        qrels = [json.loads(line) for line in (self.output / "qrels.jsonl").read_text().splitlines()]
        self.assertEqual(qrels[1], {"query_id": "miracl-ru:train:query:1", "corpus_id": "miracl-ru:doc:456#1",
                                   "relevance": 0, "source": "miracl-ru", "split": "train",
                                   "annotation_origin": "upstream_human_judgments"})
        self.assertEqual(len(qrels), 4)  # Do not synthesize unjudged pairs.
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["corpus_count"], 2)
        self.assertEqual(manifest["corpus_scope"], "original_full_corpus")
        self.assertEqual(manifest["queries_per_split"], {"train": 2, "dev": 1, "testA": 1, "testB": 1})
        self.assertEqual(manifest["qrels_per_split"], {"train": 3, "dev": 1})
        self.assertEqual(manifest["positive_qrels_per_split"], {"train": 2, "dev": 1})
        self.assertEqual(manifest["missing_reference_counts"]["corpus_references"], 0)
        self.assertFalse(manifest["evaluation"]["testA"]["evaluable"])
        self.assertFalse(manifest["evaluation"]["testB"]["evaluable"])
        self.assertTrue(manifest["evaluation"]["dev"]["evaluable"])
        for name, metadata in manifest["files"].items():
            actual = miracl.file_hashes(self.output / name)
            self.assertEqual(actual["sha256"], metadata["sha256"])
            self.assertEqual(actual["size_bytes"], metadata["bytes"])
            self.assertEqual(set(metadata), {"sha256", "bytes"})
        self.assertFalse((self.output / "validation.sqlite3").exists())
        self.assertEqual(json.loads((self.output / "manifest.json").read_text()), manifest)

    def test_duplicate_docs_within_and_across_shards(self):
        self.change_rows(self.rows + [self.rows[0]])
        self.assert_blocked("duplicate corpus")

    def test_duplicate_doc_across_shards(self):
        self.contents["corpus/docs-1.jsonl.gz"] = self.contents["corpus/docs-0.jsonl.gz"]
        self.refresh()
        self.assert_blocked("duplicate corpus")

    def test_duplicate_query_same_split(self):
        self.contents["queries/train.tsv"] += b"1\tDuplicate\n"
        self.refresh()
        self.assert_blocked("duplicate query")

    def test_duplicate_qrel_even_with_changed_relevance(self):
        self.contents["qrels/train.tsv"] += b"1\tQ0\t123#0\t0\n"
        self.refresh()
        self.assert_blocked("duplicate qrel")

    def test_missing_references_exact_counts_and_no_drop(self):
        self.contents["qrels/train.tsv"] += b"999\tQ0\tmissing\t1\n1\tQ0\tmissing\t0\n"
        self.contents["qrels/dev.tsv"] += b"1\tQ0\tmissing\t1\n"
        self.refresh()
        self.assert_blocked("1 query references, 3 corpus references (1 distinct docs)")
        report = json.loads((self.output / "validation-errors.json").read_text())
        self.assertEqual(report["missing_reference_counts"]["unique_corpus_ids"], 1)
        self.assertEqual(report["missing_reference_counts"]["per_split"]["train"], {"query_references": 1, "corpus_references": 2})
        self.assertEqual(report["qrels_per_split"], {"train": 5, "dev": 2})
        self.assertEqual(len((self.output / "qrels.jsonl.partial").read_text().splitlines()), 7)
        self.assertTrue((self.raw / "qrels/train.tsv").exists())

    def test_query_reference_is_checked_within_split(self):
        self.contents["queries/dev.tsv"] = b"9\tDifferent dev qid\n"
        self.refresh()
        self.assert_blocked("1 query references, 0 corpus references")

    def test_missing_qrels_split_is_rejected(self):
        self.plan["files"] = [e for e in self.plan["files"] if e["local_name"] != "qrels/dev.tsv"]
        self.manifest["files"] = [e for e in self.manifest["files"] if e["local_name"] != "qrels/dev.tsv"]
        self.assert_blocked("mandatory")

    def test_empty_qrels_split(self):
        self.contents["qrels/dev.tsv"] = b""
        self.refresh()
        self.assert_blocked("Empty qrels")

    def test_empty_query_split(self):
        self.contents["queries/testA.tsv"] = b""
        self.refresh()
        self.assert_blocked("Empty query")

    def test_malformed_corpus_fields(self):
        self.change_rows([{"docid": "x", "title": "T", "text": 123}])
        self.assert_blocked("invalid text")

    def test_document_id_must_be_string(self):
        self.change_rows([{"docid": 123, "title": "T", "text": "Text"}])
        self.assert_blocked("invalid ID")

    def test_document_id_whitespace_rejected(self):
        self.change_rows([{"docid": "123 #0", "title": "T", "text": "Text"}])
        self.assert_blocked("whitespace/control character")

    def test_blank_document_text_rejected(self):
        self.change_rows([{"docid": "123#0", "title": "T", "text": " "}])
        self.assert_blocked("invalid text")

    def test_empty_corpus_shard_rejected(self):
        self.change_rows([])
        self.assert_blocked("Empty corpus shard")

    def test_missing_corpus_field(self):
        self.change_rows([{"docid": "x", "text": "T"}])
        self.assert_blocked("missing corpus fields")

    def test_malformed_corpus_json(self):
        self.contents["corpus/docs-0.jsonl.gz"] = gzip.compress(b"{bad json}\n")
        self.refresh()
        self.assert_blocked("malformed corpus JSON")

    def test_blank_corpus_row_is_not_silently_skipped(self):
        self.contents["corpus/docs-0.jsonl.gz"] = gzip.compress(b"\n")
        self.refresh()
        self.assert_blocked("malformed corpus JSON")

    def test_invalid_utf8(self):
        self.contents["queries/train.tsv"] = b"1\t\xff\n"
        self.refresh()
        self.assert_blocked("encoding/gzip")

    def test_invalid_gzip(self):
        self.contents["corpus/docs-0.jsonl.gz"] = b"not gzip"
        self.refresh()
        self.assert_blocked("encoding/gzip")

    def test_malformed_queries(self):
        self.contents["queries/train.tsv"] = b"1\tQuestion\textra\n"
        self.refresh()
        self.assert_blocked("qid TAB query")

    def test_blank_query_text(self):
        self.contents["queries/train.tsv"] = b"1\t \n"
        self.refresh()
        self.assert_blocked("query text")

    def test_bad_qrel_relevance(self):
        self.contents["qrels/train.tsv"] = b"1\tQ0\t123#0\t1.0\n"
        self.refresh()
        self.assert_blocked("integer relevance")

    def test_bad_qrel_column_count(self):
        self.contents["qrels/train.tsv"] = b"1\t123#0\t1\n"
        self.refresh()
        self.assert_blocked("integer relevance")

    def test_bad_qrel_q0(self):
        self.contents["qrels/train.tsv"] = b"1\tWRONG\t123#0\t1\n"
        self.refresh()
        self.assert_blocked("integer relevance")

    def test_negative_integer_relevance_preserved(self):
        self.contents["qrels/train.tsv"] = b"1\tQ0\t123#0\t-1\n"
        self.refresh()
        manifest = self.run_import()
        first = json.loads((self.output / "qrels.jsonl").read_text().splitlines()[0])
        self.assertEqual(first["relevance"], -1)
        self.assertEqual(manifest["positive_qrels_per_split"]["train"], 0)

    def test_expected_query_counts_checked(self):
        with self.assertRaisesRegex(miracl.ImportError, "Query count mismatch"):
            self.run_import(expected_queries={"train": 4683})
        self.assertFalse((self.output / "manifest.json").exists())

    def test_existing_output_untouched(self):
        self.output.mkdir()
        sentinel = self.output / "manifest.json"
        sentinel.write_text("unchanged")
        with self.assertRaises(FileExistsError):
            self.run_import()
        self.assertEqual(sentinel.read_text(), "unchanged")

    def test_size_checksum_failure_before_output_created(self):
        (self.raw / "queries/train.tsv").write_bytes(b"corrupt")
        self.assert_blocked("Size mismatch")
        self.assertFalse(self.output.exists())

    def test_sha_checksum_failure_same_size(self):
        path = self.raw / "queries/train.tsv"
        path.write_bytes(b"X" * path.stat().st_size)
        self.assert_blocked("SHA256 mismatch")
        self.assertFalse(self.output.exists())

    def test_upstream_git_blob_checksum(self):
        entry = self.plan["files"][1].copy()
        entry.pop("upstream_sha256")
        path = self.raw / entry["local_name"]
        entry["git_oid"] = miracl.file_hashes(path)["git_blob_sha1"]
        miracl.verify_file(path, entry)
        entry["git_oid"] = "0" * 40
        with self.assertRaisesRegex(miracl.ImportError, "Git blob SHA1"):
            miracl.verify_file(path, entry)

    def test_raw_manifest_recorded_checksum_failure(self):
        self.manifest["files"][0]["sha256"] = "0" * 64
        self.assert_blocked("Recorded SHA256")

    def test_raw_manifest_missing_file(self):
        self.manifest["files"].pop()
        self.assert_blocked("missing/unexpected")

    def test_raw_manifest_provenance_mismatch(self):
        self.manifest["files"][0]["revision"] = "different"
        self.assert_blocked("provenance mismatch")

    def test_raw_manifest_incomplete(self):
        self.manifest["status"] = "partial"
        self.assert_blocked("Incomplete")

    def test_download_checksum_failure_keeps_partial_no_complete_file(self):
        entry = self.plan["files"][1].copy()
        entry["local_name"] = "new/download.tsv"
        with mock.patch.object(miracl, "request", return_value=io.BytesIO(b"X" * entry["size_bytes"])):
            with self.assertRaisesRegex(miracl.ImportError, "SHA256 mismatch"):
                miracl.download_one(self.raw, entry)
        self.assertFalse((self.raw / entry["local_name"]).exists())
        self.assertEqual(len(list((self.raw / "new").glob("*.partial-*"))), 1)
        self.assertFalse((self.raw / "raw-source-manifest.json").exists())

    def test_interrupted_download_keeps_partial_no_success_marker(self):
        entry = self.plan["files"][1].copy()
        entry["local_name"] = "interrupted/download.tsv"
        class BrokenResponse(io.BytesIO):
            def read(self, size=-1):
                if self.tell():
                    raise OSError("synthetic disconnected stream")
                return super().read(4)
        with mock.patch.object(miracl, "request", return_value=BrokenResponse(b"abcdefgh")):
            with self.assertRaisesRegex(OSError, "disconnected"):
                miracl.download_one(self.raw, entry, attempts=1)
        self.assertFalse((self.raw / entry["local_name"]).exists())
        partials = list((self.raw / "interrupted").glob("*.partial-*"))
        self.assertEqual(len(partials), 1)
        self.assertEqual(partials[0].read_bytes(), b"abcd")
        self.assertFalse((self.raw / "raw-source-manifest.json").exists())

    def test_api_snapshot_hash_failure(self):
        path = self.raw / "metadata/tree.json"
        path.parent.mkdir()
        path.write_bytes(b"[]")
        self.plan["api_snapshots"] = [{"local_name": "metadata/tree.json", "size_bytes": 2, "sha256": "0" * 64}]
        self.assert_blocked("API tree snapshot checksum")
        self.assertFalse(self.output.exists())

    def test_duplicate_raw_manifest_file(self):
        self.manifest["files"].append(self.manifest["files"][0])
        self.assert_blocked("duplicate/missing/unexpected")

    def test_download_resumes_only_verified_complete_file(self):
        entry = self.plan["files"][1]
        with mock.patch.object(miracl, "request", side_effect=AssertionError("No network expected")):
            self.assertEqual(miracl.download_one(self.raw, entry)["sha256"], entry["upstream_sha256"])
        path = self.raw / entry["local_name"]
        path.write_bytes(b"broken")
        with mock.patch.object(miracl, "request", side_effect=AssertionError("No network expected")):
            with self.assertRaises(miracl.ImportError):
                miracl.download_one(self.raw, entry)

    def test_partial_download_not_resumed(self):
        entry = self.plan["files"][1].copy()
        entry["local_name"] = "new/download.tsv"
        path = self.raw / entry["local_name"]
        path.parent.mkdir()
        previous = path.with_name(path.name + ".partial-old")
        previous.write_bytes(b"partial")
        content = self.contents["queries/train.tsv"]
        with mock.patch.object(miracl, "request", return_value=io.BytesIO(content)):
            miracl.download_one(self.raw, entry)
        self.assertEqual(path.read_bytes(), content)
        self.assertEqual(previous.read_bytes(), b"partial")

    def test_new_directory_suffix(self):
        result = miracl.new_directory(self.raw, suffix=True)
        self.assertEqual(result, self.root / "raw-1")
        self.assertTrue(result.is_dir())

    def test_path_traversal_rejected(self):
        for name in ("../outside", "/absolute"):
            with self.subTest(name=name), self.assertRaises(miracl.ImportError):
                miracl.safe_path(self.raw, name)

    def test_output_inside_raw_rejected(self):
        self.output = self.raw / "nested"
        self.assert_blocked("must be separate")

    def test_canonical_bytes_are_deterministic_across_runs(self):
        first_manifest = self.run_import()
        first_output = self.output
        self.output = self.root / "second-output"
        second_manifest = self.run_import()
        self.assertEqual(first_manifest["files"], second_manifest["files"])
        for name in ("corpus.jsonl.gz", "queries.jsonl", "qrels.jsonl"):
            self.assertEqual((first_output / name).read_bytes(), (self.output / name).read_bytes())

    def test_manifest_written_last_and_failure_no_success_marker(self):
        original = miracl.json_write
        seen = []
        def observe(path, data):
            seen.append(path.name)
            if path.name == "manifest.json":
                self.assertTrue(all((self.output / name).exists() for name in ("corpus.jsonl.gz", "queries.jsonl", "qrels.jsonl")))
                self.assertFalse((self.output / "validation.sqlite3").exists())
            return original(path, data)
        with mock.patch.object(miracl, "json_write", side_effect=observe):
            self.run_import()
        self.assertEqual(seen, ["manifest.json"])

    def test_official_validation_rejects_synthetic_plan(self):
        with self.assertRaisesRegex(miracl.ImportError, "26 official"):
            miracl.validate_official_plan(self.plan)


if __name__ == "__main__":
    unittest.main()
