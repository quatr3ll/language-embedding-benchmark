#!/usr/bin/env python3
"""Strict, streaming import of the original MIRACL Russian retrieval benchmark.

Standard library only. Never imports or executes upstream dataset code.
Run with python -I -B; raw downloads and outputs belong outside this repository.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request

QUERY_REPO = "miracl/miracl"
CORPUS_REPO = "miracl/miracl-corpus"
QUERY_REVISION = "5be20db9509754dadad47689368639fcec739c00"
CORPUS_REVISION = "d921ec7e349ce0d28daf30b2da9da5ee698bef0d"
REVISIONS = {QUERY_REPO: QUERY_REVISION, CORPUS_REPO: CORPUS_REVISION}
SPLITS = {"train": "train", "dev": "dev", "test-a": "testA", "test-b": "testB"}
EXPECTED_QUERIES = {"train": 4683, "dev": 1252}
USER_AGENT = "retrieval-dataset-importer/1.0"
LICENSE_CAVEATS = [
    "The upstream Hugging Face cards declare apache-2.0; upstream loader license fields are empty.",
    "Wikipedia-derived text has underlying attribution/share-alike obligations. The card declaration does not establish that all underlying text can be freely relicensed under Apache-2.0.",
    "Keep upstream notices and original document IDs. Consult the original Wikipedia sources and applicable content licenses before redistribution; this import does not reconstruct per-passage attribution histories.",
    "Original corpus card reports 9.543 million Russian passages, whereas the Hugging Face viewer reports about 7.95 million. The discrepancy is unresolved; this import counts all 20 original pinned shards rather than assuming either count.",
]


class ImportError(ValueError):
    """Invalid or incomplete upstream data; no successful output manifest is written."""


def log(message):
    print(message, flush=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_write(path, data):
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def new_directory(path, suffix=False):
    path = Path(path)
    if not suffix:
        path.mkdir(parents=True, exist_ok=False)
        return path
    candidate = path
    number = 1
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = path.with_name(f"{path.name}-{number}")
            number += 1


def safe_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ImportError(f"Unsafe input filename: {name!r}")
    target = root / relative
    if not target.resolve().is_relative_to(root.resolve()):
        raise ImportError(f"Input escapes raw directory: {name!r}")
    return target


def file_hashes(path):
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            sha256.update(chunk)
            git_sha1.update(chunk)
    return {"size_bytes": size, "sha256": sha256.hexdigest(), "git_blob_sha1": git_sha1.hexdigest()}


def verify_file(path, entry, recorded=None):
    actual = file_hashes(path)
    if actual["size_bytes"] != entry["size_bytes"]:
        raise ImportError(f"Size mismatch for {entry['local_name']}: expected {entry['size_bytes']}, got {actual['size_bytes']}")
    expected_sha = entry.get("upstream_sha256")
    if expected_sha and actual["sha256"] != expected_sha:
        raise ImportError(f"SHA256 mismatch for {entry['local_name']}")
    if not expected_sha and entry.get("git_oid") and actual["git_blob_sha1"] != entry["git_oid"]:
        raise ImportError(f"Git blob SHA1 mismatch for {entry['local_name']}")
    if recorded and actual["sha256"] != recorded["sha256"]:
        raise ImportError(f"Recorded SHA256 mismatch for {entry['local_name']}")
    return actual


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def fetch_bytes(url, attempts=4):
    for attempt in range(attempts):
        try:
            with request(url) as response:
                return response.read()
        except (OSError, urllib.error.URLError):
            if attempt + 1 == attempts:
                raise
            time.sleep(2 ** attempt)


def build_plan(raw_dir):
    """Save pinned API tree snapshots and a plan before downloading data files."""
    files = []
    snapshots = []

    def tree(repo, revision, subpath, label):
        url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}"
        if subpath:
            url += "/" + subpath
        url += "?recursive=false"
        content = fetch_bytes(url)
        name = f"metadata/{label}.json"
        target = safe_path(raw_dir, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        snapshots.append({"local_name": name, "url": url, "repo": repo,
                          "revision": revision, "sha256": hashlib.sha256(content).hexdigest(),
                          "size_bytes": len(content)})
        rows = json.loads(content)
        if not isinstance(rows, list):
            raise ImportError(f"Unexpected API tree response for {label}")
        return {row["path"]: row for row in rows if row.get("type") == "file"}

    def add(repo, revision, row, kind, split=None):
        local_name = ("corpus/" if kind == "corpus" else "queries/" if kind == "queries"
                      else "qrels/" if kind == "qrels" else "notices/" + repo.split("/")[-1] + "/") + Path(row["path"]).name
        if local_name.endswith(".py"):
            local_name += ".txt"  # Static provenance notice, never executable/imported.
        lfs = row.get("lfs", {})
        entry = {"local_name": local_name, "upstream_path": row["path"], "repo": repo,
                 "revision": revision, "url": f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{row['path']}",
                 "size_bytes": row["size"], "git_oid": row["oid"],
                 "upstream_sha256": lfs.get("oid"), "kind": kind}
        if split is not None:
            entry["split"] = split
        if kind == "corpus" and (not re.fullmatch(r"[0-9a-f]{64}", lfs.get("oid", "")) or lfs.get("size") != row["size"]):
            raise ImportError("Corpus API entry lacks consistent size and LFS SHA256")
        files.append(entry)

    for repo, revision, label, loader in (
            (QUERY_REPO, QUERY_REVISION, "query-root-tree", "miracl.py"),
            (CORPUS_REPO, CORPUS_REVISION, "corpus-root-tree", "miracl-corpus.py")):
        rows = tree(repo, revision, "", label)
        for name in ("README.md", loader):
            if name not in rows:
                raise ImportError(f"Missing metadata file {repo}/{name}")
            add(repo, revision, rows[name], "notice")
        for name, row in rows.items():
            if re.match(r"^(LICENSE|COPYING|NOTICE)(\.|$)", Path(name).name, re.I):
                add(repo, revision, row, "notice")

    topics = tree(QUERY_REPO, QUERY_REVISION, "miracl-v1.0-ru/topics", "query-topics-tree")
    judgments = tree(QUERY_REPO, QUERY_REVISION, "miracl-v1.0-ru/qrels", "query-qrels-tree")
    for upstream_split, canonical_split in SPLITS.items():
        path = f"miracl-v1.0-ru/topics/topics.miracl-v1.0-ru-{upstream_split}.tsv"
        add(QUERY_REPO, QUERY_REVISION, topics[path], "queries", canonical_split)
        if canonical_split in ("train", "dev"):
            path = f"miracl-v1.0-ru/qrels/qrels.miracl-v1.0-ru-{upstream_split}.tsv"
            add(QUERY_REPO, QUERY_REVISION, judgments[path], "qrels", canonical_split)
    corpus = tree(CORPUS_REPO, CORPUS_REVISION, "miracl-corpus-v1.0-ru", "corpus-shards-tree")
    expected = {f"miracl-corpus-v1.0-ru/docs-{number}.jsonl.gz" for number in range(20)}
    if set(corpus) != expected:
        raise ImportError("Pinned corpus does not contain exactly the expected 20 original shards")
    for number in range(20):
        add(CORPUS_REPO, CORPUS_REVISION, corpus[f"miracl-corpus-v1.0-ru/docs-{number}.jsonl.gz"], "corpus")
    plan = {"schema_version": 1, "source": "miracl-ru", "revisions": REVISIONS,
            "created_at": utc_now(), "files": files, "api_snapshots": snapshots,
            "data_bytes": sum(f["size_bytes"] for f in files if f["kind"] != "notice"),
            "corpus_bytes": sum(f["size_bytes"] for f in files if f["kind"] == "corpus"),
            "notice_bytes": sum(f["size_bytes"] for f in files if f["kind"] == "notice"),
            "license_caveats": LICENSE_CAVEATS}
    if plan["corpus_bytes"] != 1575287888:
        raise ImportError(f"Unexpected pinned corpus byte total: {plan['corpus_bytes']}")
    json_write(raw_dir / "download-plan.json", plan)
    return plan


def validate_official_plan(plan):
    if plan.get("revisions") != REVISIONS or plan.get("source") != "miracl-ru":
        raise ImportError("Download plan revisions/source do not match pinned MIRACL")
    expected = {(CORPUS_REPO, f"miracl-corpus-v1.0-ru/docs-{i}.jsonl.gz", "corpus", None) for i in range(20)}
    expected.update((QUERY_REPO, f"miracl-v1.0-ru/topics/topics.miracl-v1.0-ru-{s}.tsv", "queries", c) for s, c in SPLITS.items())
    expected.update((QUERY_REPO, f"miracl-v1.0-ru/qrels/qrels.miracl-v1.0-ru-{s}.tsv", "qrels", s) for s in ("train", "dev"))
    data = [f for f in plan["files"] if f["kind"] != "notice"]
    actual = {(f["repo"], f["upstream_path"], f["kind"], f.get("split")) for f in data}
    if actual != expected or len(data) != 26:
        raise ImportError("Download plan does not describe all 26 official Russian data files")
    if len({f["local_name"] for f in plan["files"]}) != len(plan["files"]):
        raise ImportError("Duplicate filenames in download plan")
    for entry in plan["files"]:
        repo = entry["repo"]
        revision = REVISIONS.get(repo)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{entry['upstream_path']}"
        if entry["revision"] != revision or entry["url"] != url:
            raise ImportError("Unpinned or unofficial download URL")
        if entry["kind"] == "corpus" and not re.fullmatch(r"[0-9a-f]{64}", entry.get("upstream_sha256") or ""):
            raise ImportError("Corpus SHA256 is mandatory")


def download_one(raw_dir, entry, attempts=4):
    path = safe_path(raw_dir, entry["local_name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        # Resume only complete files that pass all upstream checks; no byte-range resume.
        return verify_file(path, entry)
    for attempt in range(attempts):
        partial = path.with_name(path.name + f".partial-{time.time_ns()}")
        try:
            with request(entry["url"]) as response, partial.open("xb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
            actual = verify_file(partial, entry)
            partial.rename(path)
            return actual
        except ImportError:
            raise  # Retain corrupt/partial bytes for diagnosis, never mark success.
        except (OSError, urllib.error.URLError):
            if attempt + 1 == attempts:
                raise
            time.sleep(2 ** attempt)


def download_sources(raw_dir, plan):
    manifest_path = raw_dir / "raw-source-manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_sources(raw_dir, plan, existing)
        log("All previously downloaded inputs reverified")
        return existing
    verified = []
    for number, entry in enumerate(plan["files"], 1):
        log(f"Downloading/verifying {number}/{len(plan['files'])}: {entry['local_name']}")
        actual = download_one(raw_dir, entry)
        verified.append({**entry, **actual,
                         "verification": "upstream_lfs_sha256_and_size" if entry.get("upstream_sha256") else "upstream_git_blob_sha1_and_size"})
    manifest = {"schema_version": 1, "status": "complete", "source": "miracl-ru",
                "revisions": plan["revisions"], "completed_at": utc_now(), "files": verified,
                "api_snapshots": plan.get("api_snapshots", []), "license_caveats": LICENSE_CAVEATS}
    json_write(manifest_path, manifest)
    return manifest


def verify_sources(raw_dir, plan, manifest):
    if manifest.get("status") != "complete" or manifest.get("revisions") != plan["revisions"]:
        raise ImportError("Incomplete or mismatched raw source manifest")
    recorded = {f["local_name"]: f for f in manifest["files"]}
    if len(recorded) != len(manifest["files"]) or set(recorded) != {f["local_name"] for f in plan["files"]}:
        raise ImportError("Raw source manifest has duplicate/missing/unexpected files")
    for entry in plan["files"]:
        saved = recorded[entry["local_name"]]
        if any(saved.get(key) != value for key, value in entry.items()):
            raise ImportError(f"Raw provenance mismatch for {entry['local_name']}")
        verify_file(safe_path(raw_dir, entry["local_name"]), entry, saved)
    for snapshot in plan.get("api_snapshots", []):
        actual = file_hashes(safe_path(raw_dir, snapshot["local_name"]))
        if actual["sha256"] != snapshot["sha256"] or actual["size_bytes"] != snapshot["size_bytes"]:
            raise ImportError("API tree snapshot checksum mismatch")


def require_string(value, field, location, nonempty=True):
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ImportError(f"{location}: invalid {field}")
    return value


def valid_id(value, location):
    require_string(value, "ID", location)
    if any(c.isspace() or ord(c) < 32 for c in value):
        raise ImportError(f"{location}: whitespace/control character in ID")
    return value


def write_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


@contextmanager
def gzip_writer(path):
    with path.open("xb") as binary:
        with gzip.GzipFile(filename="", fileobj=binary, mode="wb", compresslevel=1, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as handle:
                yield handle


def import_dataset(raw_dir, output_dir, plan, raw_manifest, expected_queries=None):
    """Imports verified input files. An existing output is never modified.

    Synthetic plans are supported for offline tests; the CLI always validates the
    complete official plan and checks train/dev counts.
    """
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    if output_dir.resolve().is_relative_to(raw_dir.resolve()) or raw_dir.resolve().is_relative_to(output_dir.resolve()):
        raise ImportError("Raw and output directories must be separate")
    verify_sources(raw_dir, plan, raw_manifest)
    new_directory(output_dir)
    db = sqlite3.connect(output_dir / "validation.sqlite3")
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA cache_size=-65536")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE docs (id TEXT PRIMARY KEY) WITHOUT ROWID")
    db.execute("CREATE TABLE queries (split TEXT, id TEXT, PRIMARY KEY(split,id)) WITHOUT ROWID")
    db.execute("CREATE TABLE qrels (split TEXT, qid TEXT, docid TEXT, PRIMARY KEY(split,qid,docid)) WITHOUT ROWID")
    db.execute("CREATE TABLE missing_docs (id TEXT PRIMARY KEY) WITHOUT ROWID")
    counts = {split: 0 for split in SPLITS.values()}
    qrels_counts = {split: 0 for split in ("train", "dev")}
    positives = dict(qrels_counts)
    missing = {"query_references": 0, "corpus_references": 0, "unique_corpus_ids": 0,
               "per_split": {s: {"query_references": 0, "corpus_references": 0} for s in qrels_counts}}
    examples = []
    corpus_count = 0
    shard_counts = {}
    try:
        corpus_entries = [e for e in plan["files"] if e["kind"] == "corpus"]
        query_entries = [e for e in plan["files"] if e["kind"] == "queries"]
        qrels_entries = [e for e in plan["files"] if e["kind"] == "qrels"]
        if not corpus_entries or sorted(e.get("split") for e in query_entries) != sorted(SPLITS.values()) or sorted(e.get("split") for e in qrels_entries) != ["dev", "train"]:
            raise ImportError("Corpus, all original query splits, and train/dev qrels are mandatory")
        with gzip_writer(output_dir / "corpus.jsonl.gz.partial") as out:
            for entry in corpus_entries:
                shard_count = 0
                batch = []
                location = entry["local_name"]
                with gzip.open(safe_path(raw_dir, location), "rt", encoding="utf-8", newline="") as source:
                    for lineno, line in enumerate(source, 1):
                        where = f"{location}:{lineno}"
                        try:
                            row = json.loads(line)
                        except (ValueError, TypeError) as error:
                            raise ImportError(f"{where}: malformed corpus JSON") from error
                        if not isinstance(row, dict) or not {"docid", "title", "text"}.issubset(row):
                            raise ImportError(f"{where}: missing corpus fields")
                        docid = valid_id(row["docid"], where)
                        title = require_string(row["title"], "title", where, nonempty=False)
                        text = require_string(row["text"], "text", where)
                        batch.append((docid,))
                        write_row(out, {"id": f"miracl-ru:doc:{docid}", "original_id": docid,
                                        "source": "miracl-ru", "lang": "ru", "title": title, "text": text})
                        shard_count += 1
                        if len(batch) == 10000:
                            try:
                                db.executemany("INSERT INTO docs VALUES (?)", batch)
                            except sqlite3.IntegrityError as error:
                                raise ImportError(f"{where}: duplicate corpus document ID") from error
                            db.commit()
                            batch.clear()
                try:
                    db.executemany("INSERT INTO docs VALUES (?)", batch)
                except sqlite3.IntegrityError as error:
                    raise ImportError(f"{location}: duplicate corpus document ID") from error
                db.commit()
                if not shard_count:
                    raise ImportError(f"Empty corpus shard: {location}")
                shard_counts[location] = shard_count
                corpus_count += shard_count
                log(f"Corpus shard {location}: {shard_count} rows; cumulative {corpus_count}")
        with (output_dir / "queries.jsonl.partial").open("x", encoding="utf-8", newline="\n") as out:
            for entry in query_entries:
                split, location = entry["split"], entry["local_name"]
                with safe_path(raw_dir, location).open("r", encoding="utf-8", newline="") as source:
                    for lineno, line in enumerate(source, 1):
                        where = f"{location}:{lineno}"
                        fields = line.rstrip("\r\n").split("\t")
                        if len(fields) != 2:
                            raise ImportError(f"{where}: expected qid TAB query")
                        qid = valid_id(fields[0], where)
                        text = require_string(fields[1], "query text", where)
                        try:
                            db.execute("INSERT INTO queries VALUES (?,?)", (split, qid))
                        except sqlite3.IntegrityError as error:
                            raise ImportError(f"{where}: duplicate query ID in {split}") from error
                        write_row(out, {"id": f"miracl-ru:{split}:query:{qid}", "original_id": qid,
                                        "source": "miracl-ru", "split": split, "lang": "ru", "text": text})
                        counts[split] += 1
                if counts[split] == 0:
                    raise ImportError(f"Empty query split: {split}")
        db.commit()
        if expected_queries:
            for split, expected in expected_queries.items():
                if counts[split] != expected:
                    raise ImportError(f"Query count mismatch for {split}: expected {expected}, got {counts[split]}")
        with (output_dir / "qrels.jsonl.partial").open("x", encoding="utf-8", newline="\n") as out:
            for entry in qrels_entries:
                split, location = entry["split"], entry["local_name"]
                with safe_path(raw_dir, location).open("r", encoding="utf-8", newline="") as source:
                    for lineno, line in enumerate(source, 1):
                        where = f"{location}:{lineno}"
                        fields = line.rstrip("\r\n").split("\t")
                        if len(fields) != 4 or fields[1] != "Q0" or not re.fullmatch(r"[+-]?[0-9]+", fields[3]):
                            raise ImportError(f"{where}: expected qid TAB Q0 TAB docid TAB integer relevance")
                        qid, docid = valid_id(fields[0], where), valid_id(fields[2], where)
                        relevance = int(fields[3])
                        try:
                            db.execute("INSERT INTO qrels VALUES (?,?,?)", (split, qid, docid))
                        except sqlite3.IntegrityError as error:
                            raise ImportError(f"{where}: duplicate qrel pair in {split}") from error
                        no_query = db.execute("SELECT 1 FROM queries WHERE split=? AND id=?", (split, qid)).fetchone() is None
                        no_doc = db.execute("SELECT 1 FROM docs WHERE id=?", (docid,)).fetchone() is None
                        for key, absent in (("query_references", no_query), ("corpus_references", no_doc)):
                            if absent:
                                missing[key] += 1
                                missing["per_split"][split][key] += 1
                        if no_doc:
                            db.execute("INSERT OR IGNORE INTO missing_docs VALUES (?)", (docid,))
                        if (no_query or no_doc) and len(examples) < 20:
                            examples.append({"split": split, "query_id": qid, "corpus_id": docid,
                                             "missing_query": no_query, "missing_corpus": no_doc})
                        write_row(out, {"query_id": f"miracl-ru:{split}:query:{qid}",
                                        "corpus_id": f"miracl-ru:doc:{docid}", "relevance": relevance,
                                        "source": "miracl-ru", "split": split,
                                        "annotation_origin": "upstream_human_judgments"})
                        qrels_counts[split] += 1
                        positives[split] += relevance > 0
                if qrels_counts[split] == 0:
                    raise ImportError(f"Empty qrels split: {split}")
        db.commit()
        missing["unique_corpus_ids"] = db.execute("SELECT count(*) FROM missing_docs").fetchone()[0]
        if missing["query_references"] or missing["corpus_references"]:
            json_write(output_dir / "validation-errors.json", {
                "status": "blocked", "missing_reference_counts": missing, "examples": examples,
                "corpus_count": corpus_count, "queries_per_split": counts,
                "qrels_per_split": qrels_counts, "positive_qrels_per_split": positives,
                "note": "No qrels were dropped or repaired. All references were checked. Raw inputs and partial canonical output are preserved; no complete manifest exists."})
            raise ImportError(f"Missing references: {missing['query_references']} query references, "
                              f"{missing['corpus_references']} corpus references ({missing['unique_corpus_ids']} distinct docs); "
                              "see validation-errors.json; strict import blocked")
    except (UnicodeError, EOFError, gzip.BadGzipFile) as error:
        raise ImportError(f"Malformed input encoding/gzip: {error}") from error
    finally:
        db.close()
    # Complete validation precedes promotion and the final success marker.
    files = {}
    for name in ("corpus.jsonl.gz", "queries.jsonl", "qrels.jsonl"):
        partial = output_dir / (name + ".partial")
        hashes = file_hashes(partial)
        files[name] = {"bytes": hashes["size_bytes"], "sha256": hashes["sha256"]}
        partial.rename(output_dir / name)
    (output_dir / "validation.sqlite3").unlink()
    manifest = {"schema_version": 1, "status": "complete", "source": "miracl-ru",
                "corpus_scope": "original_full_corpus", "revisions": plan["revisions"],
                "completed_at": utc_now(), "files": files, "input_files": raw_manifest["files"],
                "api_snapshots": plan.get("api_snapshots", []), "corpus_count": corpus_count,
                "corpus_shard_counts": shard_counts, "queries_per_split": counts,
                "qrels_per_split": qrels_counts, "positive_qrels_per_split": positives,
                "missing_reference_counts": missing, "license_caveats": LICENSE_CAVEATS,
                "split_policy": "Preserve original train/dev/testA/testB; no random re-split; one shared full corpus.",
                "evaluation": {"train": {"evaluable": True}, "dev": {"evaluable": True},
                               "testA": {"evaluable": False, "reason": "No public qrels in pinned source"},
                               "testB": {"evaluable": False, "reason": "No public qrels in pinned source"}},
                "qrels_policy": "Original integer judgments, including zero, preserved. Unjudged pairs are absent, never synthesized as zero.",
                "provenance": {"dataset_cards": [e["local_name"] for e in plan["files"] if e["kind"] == "notice"],
                               "annotation_origin": "upstream_human_judgments",
                               "corpus_origin": "Wikipedia passages from original MIRACL release",
                               "upstream_code_executed": False,
                               "expected_train_dev_queries": expected_queries or {},
                               "corpus_count_discrepancy": "Unresolved 9.543M card vs ~7.95M viewer; actual original-shard count recorded."}}
    json_write(output_dir / "manifest.json", manifest)
    log("IMPORT COMPLETE " + json.dumps({"corpus_count": corpus_count, "queries_per_split": counts,
                                         "qrels_per_split": qrels_counts, "positive_qrels_per_split": positives}))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suffix-if-exists", action="store_true", help="Choose a fresh numbered directory instead of overwriting")
    parser.add_argument("--resume-raw", action="store_true", help="Reuse only upstream-verified complete raw files from an existing download plan")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parent.parent
    for path in (args.raw_dir, args.output_dir):
        if path.resolve().is_relative_to(repo):
            parser.error("Raw data and output must be outside the repository")
    try:
        if args.output_dir.exists() and not args.suffix_if_exists:
            raise FileExistsError(f"Output already exists: {args.output_dir}")
        output_dir = args.output_dir
        if args.suffix_if_exists:
            number = 1
            while output_dir.exists():
                output_dir = args.output_dir.with_name(f"{args.output_dir.name}-{number}")
                number += 1
        if args.resume_raw:
            raw_dir = args.raw_dir
            plan = json.loads((raw_dir / "download-plan.json").read_text(encoding="utf-8"))
        else:
            raw_dir = new_directory(args.raw_dir, suffix=args.suffix_if_exists)
            plan = build_plan(raw_dir)
        validate_official_plan(plan)
        log(f"RAW DIRECTORY {raw_dir}")
        log(f"OUTPUT DIRECTORY {output_dir}")
        log(f"BEGIN DOWNLOADS: {plan['data_bytes']} data bytes plus {plan['notice_bytes']} notice bytes")
        raw_manifest = download_sources(raw_dir, plan)
        if not args.download_only:
            import_dataset(raw_dir, output_dir, plan, raw_manifest, expected_queries=EXPECTED_QUERIES)
        return 0
    except (ImportError, OSError, ValueError, KeyError, urllib.error.URLError) as error:
        print(f"IMPORT BLOCKED: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
