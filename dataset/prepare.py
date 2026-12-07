#!/usr/bin/env python3
"""Prepare reproducible, unlabelled retrieval-question candidates; stdlib only."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys

SCHEMA_VERSION = 1
DEFAULT_DIAGNOSTIC = Path(__file__).resolve().parents[1] / "eval" / "queries.json"


class InputError(ValueError):
    """An invalid corpus, configuration, or diagnostic exclusion file."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest_key(seed, *parts):
    return hashlib.sha256(encode([SCHEMA_VERSION, seed, *parts]).encode("utf-8")).digest()


def rng_for(seed, *parts):
    return random.Random(int.from_bytes(digest_key(seed, *parts), "big"))


def document_split(doc_id, seed, test_fraction):
    """Stable assignment independent of Python hash randomization and row order."""
    value = int.from_bytes(digest_key(seed, "document-split", doc_id)[:8], "big")
    return "test" if value < int(test_fraction * (1 << 64)) else "train"


def topic_hint(record):
    """Coarse metadata proxy, not an inferred or human-verified semantic topic."""
    explicit = record.get("topic")
    if explicit is not None:
        return explicit
    parts = record["doc_id"].split("/")[1:]
    if parts and parts[0] == record["lang"]:
        parts = parts[1:]
    if record["source"].startswith("man-") and parts:
        section = parts[-1].rsplit(".", 1)[-1]
        if section and section[0].isdigit():
            return "man-section-" + section
    return parts[0] if len(parts) > 1 else "flat"


def reject_constant(value):
    raise InputError("non-standard JSON constant " + value)


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise InputError("JSON number exceeds finite float range")
    return number


def parse_json(raw, location):
    try:
        return json.loads(raw, parse_constant=reject_constant, parse_float=finite_float)
    except (ValueError, UnicodeError) as exc:
        raise InputError(f"{location}: invalid JSON/UTF-8 ({exc})") from exc


def records(path, digest):
    """Stream and validate every row, including rows later excluded from sampling."""
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            location = f"corpus line {line_number}"
            record = parse_json(raw, location)
            if not isinstance(record, dict):
                raise InputError(f"{location}: expected an object")
            for field in ("id", "doc_id", "source", "lang", "text"):
                value = record.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise InputError(f"{location}: {field} must be a nonempty string")
                if field != "text" and value != value.strip():
                    raise InputError(f"{location}: {field} has surrounding whitespace")
            for field in ("title", "section", "url", "date", "distro"):
                if field in record and not isinstance(record[field], str):
                    raise InputError(f"{location}: {field} must be a string")
            if "topic" in record and (
                not isinstance(record["topic"], str) or not record["topic"].strip()
            ):
                raise InputError(f"{location}: topic must be a nonempty string")
            if "tokens" in record and (
                type(record["tokens"]) is not int or record["tokens"] < 0
            ):
                raise InputError(f"{location}: tokens must be a nonnegative integer")
            yield line_number, record


def diagnostic_prefixes(path):
    raw = path.read_bytes()
    rows = parse_json(raw, "diagnostic queries")
    if not isinstance(rows, list):
        raise InputError("diagnostic queries: expected an array")
    prefixes = set()
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("relevant_doc_prefixes"), list):
            raise InputError(f"diagnostic query {number}: expected relevant_doc_prefixes array")
        for prefix in row["relevant_doc_prefixes"]:
            if not isinstance(prefix, str) or not prefix or prefix != prefix.strip() or prefix.endswith("/"):
                raise InputError(f"diagnostic query {number}: invalid document prefix")
            prefixes.add(prefix)
    return tuple(sorted(prefixes)), hashlib.sha256(raw).hexdigest()


def matches_prefix(doc_id, prefixes):
    # Exact or slash-descendant matches, as in eval; Systemd != Systemd-networkd.
    return any(doc_id == prefix or doc_id.startswith(prefix + "/") for prefix in prefixes)


def allocate(capacities, total, rng):
    """Equal round-robin quotas with seeded tie-breaking and sparse-cell backfill."""
    if total > sum(capacities.values()):
        raise InputError(f"requested {total} candidates but only {sum(capacities.values())} available")
    keys = sorted(key for key, capacity in capacities.items() if capacity > 0)
    rng.shuffle(keys)
    quotas = dict.fromkeys(keys, 0)
    while total:
        for key in keys:
            if quotas[key] < capacities[key]:
                quotas[key] += 1
                total -= 1
                if not total:
                    break
    return {key: size for key, size in quotas.items() if size}


def balanced_quotas(counts, split_sizes, seed):
    quotas = {}
    for split, size in split_sizes.items():
        by_source = defaultdict(Counter)
        for (row_split, source, topic), count in counts.items():
            if row_split == split:
                by_source[source][topic] = count
        source_sizes = allocate(
            {source: sum(topics.values()) for source, topics in by_source.items()},
            size, rng_for(seed, "source-quotas", split),
        )
        for source, source_size in source_sizes.items():
            topic_sizes = allocate(by_source[source], source_size, rng_for(seed, "topic-quotas", split, source))
            quotas.update({(split, source, topic): count for topic, count in topic_sizes.items()})
    return quotas


def stratum(record, seed, test_fraction):
    return document_split(record["doc_id"], seed, test_fraction), record["source"], topic_hint(record)


def candidate(record, cell):
    split, source, topic = cell
    return {
        "schema_version": SCHEMA_VERSION,
        "id": record["id"],
        "doc_id": record["doc_id"],
        "split": split,
        "source": source,
        "topic_hint": topic,
        "corpus_lang": record["lang"],
        "query_lang": "ru",
        "query": None,
        "query_origin": "not_generated",
        "generation": None,
        "annotation": {
            "status": "pending",
            "reviewer_id": None,
            "reviewed_at": None,
            "relevant_chunk_ids": [],
            "judgments": [],
            "notes": "",
        },
    }


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(encode(row) + "\n")


def prepare(corpus, out, sample_size=60, seed=42, test_fraction=0.2,
            language="en", diagnostic_queries=DEFAULT_DIAGNOSTIC):
    corpus, out, diagnostic_queries = Path(corpus), Path(out), Path(diagnostic_queries)
    if type(sample_size) is not int or sample_size <= 0:
        raise InputError("sample size must be a positive integer")
    if type(seed) is not int:
        raise InputError("seed must be an integer")
    if not math.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise InputError("test fraction must be finite and strictly between 0 and 1")
    if not isinstance(language, str) or not language.strip() or language != language.strip():
        raise InputError("language must be a nonempty code or all")
    if out.exists() or out.is_symlink():
        raise InputError("output path already exists; choose a new directory")

    prefixes, diagnostic_hash = diagnostic_prefixes(diagnostic_queries)
    counts, scanned_languages, excluded = Counter(), Counter(), Counter()
    seen_ids, documents = set(), {}
    first_hash = hashlib.sha256()
    for line_number, record in records(corpus, first_hash):
        chunk_id, doc_id = record["id"], record["doc_id"]
        if chunk_id in seen_ids:
            raise InputError(f"corpus line {line_number}: duplicate chunk ID {chunk_id!r}")
        seen_ids.add(chunk_id)
        metadata = record["source"], record["lang"], topic_hint(record)
        if doc_id in documents and documents[doc_id] != metadata:
            raise InputError(f"corpus line {line_number}: inconsistent metadata for doc_id {doc_id!r}")
        documents[doc_id] = metadata
        scanned_languages[record["lang"]] += 1
        if matches_prefix(doc_id, prefixes):
            excluded["diagnostic_document"] += 1
        elif language != "all" and record["lang"] != language:
            excluded["language"] += 1
        else:
            counts[stratum(record, seed, test_fraction)] += 1
    corpus_hash = first_hash.hexdigest()
    total_rows, total_docs = len(seen_ids), len(documents)
    # IDs are retained only for first-pass duplicate detection, never all corpus text.
    del seen_ids, documents
    test_size = math.floor(sample_size * test_fraction + 0.5)
    split_sizes = {"train": sample_size - test_size, "test": test_size}
    quotas = balanced_quotas(counts, split_sizes, seed)
    reservoirs = {cell: [] for cell in quotas}
    streams = {cell: rng_for(seed, "reservoir", *cell) for cell in quotas}
    seen_in_cell = Counter()
    second_hash = hashlib.sha256()
    for _, record in records(corpus, second_hash):
        if matches_prefix(record["doc_id"], prefixes) or (language != "all" and record["lang"] != language):
            continue
        cell = stratum(record, seed, test_fraction)
        if cell not in quotas:
            continue
        seen_in_cell[cell] += 1
        bucket, capacity = reservoirs[cell], quotas[cell]
        if len(bucket) < capacity:
            bucket.append(record)
        else:
            index = streams[cell].randrange(seen_in_cell[cell])
            if index < capacity:
                bucket[index] = record
    if second_hash.hexdigest() != corpus_hash:
        raise InputError("corpus changed between passes; no output written")

    chosen = sorted(
        ((record, cell) for cell, bucket in reservoirs.items() for record in bucket),
        key=lambda item: (item[1][0], item[0]["id"]),
    )
    if len(chosen) != sample_size:
        raise InputError("sampling count mismatch; no output written")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "sampler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": sys.version.split()[0],
        "corpus_sha256": corpus_hash,
        "diagnostic_queries_sha256": diagnostic_hash,
        "excluded_doc_prefixes": list(prefixes),
        "parameters": {
            "sample_size": sample_size, "seed": seed, "test_fraction": test_fraction,
            "language": language, "balance": "source-then-topic-round-robin",
            "topic_policy": "explicit-topic-or-doc-path-or-man-section",
            "diagnostic_policy": "exclude-from-all-candidate-splits",
        },
        "corpus_rows": total_rows,
        "corpus_documents": total_docs,
        "corpus_language_counts": dict(scanned_languages),
        "excluded_rows": dict(excluded),
        "split_sizes": split_sizes,
        "sampled_documents": [
            {"doc_id": doc_id, "split": split}
            for doc_id, split in sorted({(row["doc_id"], cell[0]) for row, cell in chosen})
        ],
        "strata": [
            {"split": split, "source": source, "topic_hint": topic,
             "eligible": count, "sampled": quotas.get((split, source, topic), 0)}
            for (split, source, topic), count in sorted(counts.items())
        ],
        "annotation_status": "unreviewed_no_queries_no_qrels",
    }
    # No output is created before complete validation and both corpus passes.
    # mkdir is exclusive, so a concurrent run cannot overwrite this run's output.
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    write_jsonl(out / "chunks.jsonl", (row for row, _ in chosen))
    write_jsonl(out / "candidates.jsonl", (candidate(row, cell) for row, cell in chosen))
    # Written last: absence means interrupted/incomplete output, not a valid run.
    with (out / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path, help="existing chunk JSONL (read-only)")
    parser.add_argument("--out", required=True, type=Path, help="new output directory; never overwritten")
    parser.add_argument("--sample-size", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--language", default="en", help="corpus language code, or all (default: en)")
    parser.add_argument("--diagnostic-queries", type=Path, default=DEFAULT_DIAGNOSTIC,
                        help="weak-label JSON array supplying quarantined document prefixes")
    args = parser.parse_args(argv)
    try:
        manifest = prepare(args.corpus, args.out, args.sample_size, args.seed,
                           args.test_fraction, args.language, args.diagnostic_queries)
    except (InputError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"Prepared {args.sample_size} unreviewed candidates: "
          f"{manifest['split_sizes']['train']} train, {manifest['split_sizes']['test']} test")
    print(f"Output: {args.out}; no questions generated and no relevance labels asserted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
