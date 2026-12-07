#!/usr/bin/env python3
"""Offline CPU retrieval comparison. No model loading, networking or source writes."""
import argparse
import gc
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

DEFAULT_DIRS = {"granite": "granite-fp16", "harrier": "harrier-bf16", "gemma": "gemma-bf16"}
INDEX_VERSION = "retrieval-eval-fts5-v1"
NP = None  # numpy is imported only after CLI parsing (even --help needs only stdlib).


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def mappings(values):
    result = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not path or name in result:
            raise ValueError(f"Expected unique safe model=/absolute/path, got {value!r}")
        result[name] = Path(path).expanduser().resolve()
    return result


def read_queries(path):
    queries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(queries, list) or not queries:
        raise ValueError("queries must be a nonempty ordered JSON array")
    seen = set()
    for row in queries:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
            raise ValueError("Query ids must be unique nonempty strings")
        seen.add(row["id"])
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ValueError(f"Empty query: {row['id']}")
        prefixes = row.get("relevant_doc_prefixes")
        if not isinstance(prefixes, list) or any(not isinstance(p, str) or not p for p in prefixes):
            raise ValueError(f"Invalid relevance prefixes: {row['id']}")
        if type(row.get("negative")) is not bool or (row["negative"] and prefixes) or (not row["negative"] and not prefixes):
            raise ValueError(f"Positive queries need prefixes; negatives need none: {row['id']}")
    if not any(not q["negative"] for q in queries):
        raise ValueError("At least one positive query is required")
    return queries


def topic_match(doc_id, prefixes):
    # A document or descendants of a document-path prefix; not a lexical substring.
    return any(doc_id == p or doc_id.startswith(p.rstrip("/") + "/") for p in prefixes)


def open_index(path, chunks, ids, hashes):
    expected = {"version": INDEX_VERSION, "chunks_sha256": hashes["chunks_sha256"],
                "ids_sha256": hashes["ids_sha256"], "rows": str(len(ids))}
    if path.exists():
        conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        try:
            actual = dict(conn.execute("SELECT key,value FROM metadata"))
            if actual != expected:
                raise ValueError("Index cache hashes/version do not match; use a new --index-cache path")
            if conn.execute("SELECT count(*) FROM chunks").fetchone()[0] != len(ids):
                raise ValueError("Index cache row count mismatch")
            if [r[0] for r in conn.execute("SELECT id FROM chunks ORDER BY rowid")] != ids:
                raise ValueError("Index cache id order mismatch")
            return conn
        except Exception:
            conn.close()
            raise
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".building")
    if temporary.exists():
        raise ValueError(f"Incomplete build already exists: {temporary}; choose a new cache path")
    conn = sqlite3.connect(temporary)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA cache_size=-32768")
        conn.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("CREATE TABLE chunks(rowid INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, doc_id TEXT NOT NULL, title TEXT, section TEXT, text TEXT, url TEXT, lang TEXT)")
        conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(title,section,text,content='chunks',content_rowid='rowid',tokenize='unicode61 remove_diacritics 2')")
        count = 0
        batch = []
        with chunks.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if count >= len(ids) or row["id"] != ids[count]:
                    raise ValueError(f"Corpus/ids.txt alignment mismatch at row {count}")
                batch.append((count + 1, row["id"], row["doc_id"], row.get("title", ""), row.get("section", ""), row["text"], row.get("url", ""), row.get("lang", "")))
                count += 1
                if len(batch) == 1000:
                    conn.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", batch)
                    conn.commit()
                    batch.clear()
            if batch:
                conn.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", batch)
        if count != len(ids):
            raise ValueError(f"Corpus has {count} rows but ids.txt has {len(ids)}")
        print(f"Building FTS5 index for {count} aligned chunks", flush=True)
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
        conn.executemany("INSERT INTO metadata VALUES (?,?)", expected.items())
        conn.commit()
        conn.close()
        temporary.rename(path)
        return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    except Exception:
        conn.close()
        temporary.unlink(missing_ok=True)
        raise


def lexical(conn, text, pool):
    # OR ensures Russian natural-language queries can still match Latin tech names.
    # Quote every token so user input cannot inject FTS syntax; no translation/stemming.
    tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)))
    if not tokens:
        return []
    expression = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
    return [(int(i) - 1, float(score)) for i, score in conn.execute(
        "SELECT rowid,bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score ASC,rowid ASC LIMIT ?", (expression, pool))]


def top_indices(scores, pool):
    count = min(pool, len(scores))
    if count == len(scores):
        candidates = NP.arange(len(scores))
    else:
        threshold = NP.partition(scores, len(scores) - count)[len(scores) - count]
        candidates = NP.flatnonzero(scores >= threshold)
    order = NP.lexsort((candidates, -scores[candidates]))
    return candidates[order[:count]].tolist()


def fuse(dense, bm25, weight):
    scores = {}
    for ranking, w in ((dense, weight), (bm25, 1.0 - weight)):
        for rank, index in enumerate(ranking, 1):
            scores[index] = scores.get(index, 0.0) + w / (60.0 + rank)
    return sorted(scores, key=lambda i: (-scores[i], i)), scores


def metrics(records):
    positive = [r for r in records if not r["negative"]]
    n = len(positive)
    if not n:
        return {"n": 0, "MRR@10": None, "hit@1": None, "hit@5": None, "hit@10": None}
    ranks = [r["first_weak_topic_rank_at_10"] for r in positive]
    return {"n": n, "MRR@10": sum(1.0/r if r else 0.0 for r in ranks)/n,
            **{f"hit@{k}": sum(bool(r and r <= k) for r in ranks)/n for k in (1, 5, 10)}}


def distribution(values):
    if not len(values):
        return None
    a = NP.asarray(values, dtype=NP.float32)
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std()),
            **{name: float(value) for name, value in zip(("min", "p05", "p25", "p50", "p75", "p95", "max"), NP.quantile(a, (0, .05, .25, .5, .75, .95, 1)))}}


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def summary(results):
    lines = ["# Offline retrieval comparison", "", "**Weak document-topic labels, NOT human chunk-level qrels.** A hit only means a retrieved chunk belongs to a named document/path subtree; it does not prove that the chunk answers the query. Unnamed documents may also be useful. English/Russian pairs are dependent; no significance claims or tuned winner.", "", "Negatives are presumed out-of-domain probes, not exhaustively judged empty answer sets. They are excluded from MRR/hit metrics. Cosine is uncalibrated; no universal retrieval/rejection floor is inferred.", "", "RRF: k=60, fixed candidate pool per retriever, 1-based ranks; weighted variants use dense/BM25 weights 0.75/0.25 and 0.25/0.75. FTS5 Unicode61 OR tokens, no translation, stemming or stopword removal. Rankings and metrics are at chunk level; multiple chunks from one document may occupy top positions.", "", "| Model | Variant | n | MRR@10 | hit@1 | hit@5 | hit@10 |", "|---|---|---:|---:|---:|---:|---:|"]
    for model, data in results["models"].items():
        for variant, info in data["variants"].items():
            m = info["metrics"]
            lines.append(f"| {model} | {variant} | {m['n']} | {m['MRR@10']:.4f} | {m['hit@1']:.4f} | {m['hit@5']:.4f} | {m['hit@10']:.4f} |")
    for model, data in results["models"].items():
        lines += ["", f"## {model}", "", f"Scan wall time: {data['seconds']:.2f}s (loading, normalization and all queries; excludes shared FTS build).", "", "Dense top-1 cosine distributions (descriptive, not calibrated):", "", "```json", json.dumps(data["dense_top1_cosine_by_group"], ensure_ascii=False, indent=2), "```"]
        for variant, info in data["variants"].items():
            lines += ["", f"### {variant}", ""]
            for row in info["queries"]:
                flag = "negative probe" if row["negative"] else f"weak-topic rank@10={row['first_weak_topic_rank_at_10']}"
                lines += [f"#### {row['id']} ({flag})", "", row["query"], ""]
                for rank, hit in enumerate(row["top_hits"][:5], 1):
                    marker = "topic match" if hit["weak_topic_match"] else "unjudged"
                    lines.append(f"{rank}. `{hit['id']}` — cosine {hit['cosine']:.5f}, {marker}; {hit['snippet'].replace(chr(10), ' ')}")
                lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query-vectors", action="append", required=True, metavar="MODEL=PATH")
    ap.add_argument("--document-vectors", "--doc-vectors", action="append", default=[], metavar="MODEL=DIRECTORY")
    corpus_dir = Path(os.environ.get("RAG_CORPUS_DIR", "data/rag-corpus"))
    ap.add_argument("--vectors-root", type=Path, default=corpus_dir / "vectors")
    ap.add_argument("--queries", type=Path, default=Path(__file__).resolve().with_name("queries.json"))
    ap.add_argument("--chunks", "--corpus", type=Path, default=corpus_dir / "chunks/chunks-400.jsonl")
    ap.add_argument("--index-cache", type=Path, default=Path(__file__).resolve().with_name("chunks.sqlite"))
    ap.add_argument("--out", type=Path, required=True, help="NEW directory; existing directories are refused")
    ap.add_argument("--pool", type=int, default=100, help="Candidates per dense/BM25 retriever (>=10)")
    args = ap.parse_args()
    global NP
    import numpy as np
    NP = np
    if args.pool < 10:
        raise ValueError("--pool must be at least 10")
    out = args.out.expanduser().resolve()
    if out.exists():
        raise ValueError(f"--out must be a NEW directory: {out}")
    qpaths = mappings(args.query_vectors)
    overrides = mappings(args.document_vectors)
    if set(overrides) - set(qpaths):
        raise ValueError("Document override specified for a model without query vectors")
    directories = {}
    for name in qpaths:
        if name not in overrides and name not in DEFAULT_DIRS:
            raise ValueError(f"Unknown model {name}; supply --document-vectors {name}=DIRECTORY")
        directories[name] = overrides.get(name, args.vectors_root / DEFAULT_DIRS.get(name, ""))
    queries_path = args.queries.expanduser().resolve()
    chunks = args.chunks.expanduser().resolve()
    queries = read_queries(queries_path)
    ids = None
    models_meta = {}
    common_hash = None
    for name, directory in directories.items():
        digest = sha256(directory / "ids.txt")
        if common_hash is not None and digest != common_hash:
            raise ValueError("All models must have identical ids.txt in identical order")
        common_hash = digest
        if ids is None:
            ids = (directory / "ids.txt").read_text(encoding="utf-8").splitlines()
            if not ids or len(set(ids)) != len(ids):
                raise ValueError("Document ids must be nonempty and unique")
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        q = np.load(qpaths[name], mmap_mode="r", allow_pickle=False)
        d = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
        if q.ndim != 2 or d.ndim != 2 or q.shape != (len(queries), d.shape[1]) or d.shape[0] != len(ids):
            raise ValueError(f"Shape mismatch for {name}: query={q.shape}, docs={d.shape}, expected {len(queries)} queries/{len(ids)} chunks")
        if not np.issubdtype(q.dtype, np.floating) or not np.issubdtype(d.dtype, np.floating):
            raise ValueError("Embedding arrays must be floating point")
        if meta.get("chunks") != len(ids) or meta.get("dim") != d.shape[1]:
            raise ValueError(f"meta.json dimensions/count mismatch for {name}")
        models_meta[name] = {"source_metadata": meta, "document_directory": str(directory), "document_shape": list(d.shape), "document_dtype": str(d.dtype), "document_vectors_sha256": sha256(directory / "vectors.npy"), "query_vectors": str(qpaths[name]), "query_vectors_sha256": sha256(qpaths[name])}
        del q, d
    hashes = {"chunks_sha256": sha256(chunks), "ids_sha256": common_hash, "queries_sha256": sha256(queries_path)}
    conn = open_index(args.index_cache.expanduser().resolve(), chunks, ids, hashes)
    doc_ids = [r[0] for r in conn.execute("SELECT doc_id FROM chunks ORDER BY rowid")]
    docs = set(doc_ids)
    prefix_counts = {}
    for row in queries:
        for prefix in row["relevant_doc_prefixes"]:
            matches = [d for d in docs if topic_match(d, [prefix])]
            if not matches:
                raise ValueError(f"Expected document prefix absent from corpus: {prefix} ({row['id']})")
            prefix_counts[prefix] = len(matches)
    bm = [lexical(conn, q["query"], args.pool) for q in queries]
    cached_hits = {}
    def hit(index, scores, prefixes, rank_score):
        if index not in cached_hits:
            row = conn.execute("SELECT id,doc_id,title,section,text,url,lang FROM chunks WHERE rowid=?", (index + 1,)).fetchone()
            cached_hits[index] = {"id": row[0], "doc_id": row[1], "title": row[2], "section": row[3], "snippet": row[4][:280], "url": row[5], "lang": row[6]}
        return {**cached_hits[index], "cosine": float(scores[index]), "ranking_score": float(rank_score), "weak_topic_match": topic_match(doc_ids[index], prefixes)}
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "queries.json", queries)
    results = {"methodology": "Weak document-topic labels, not human qrels; negatives are unjudged out-of-domain probes excluded from metrics; no calibrated cosine floor.", "pool": args.pool, "rrf_k": 60, "chunk_count": len(ids), "hashes": hashes, "expected_prefix_document_counts": prefix_counts, "queries": queries, "models": {}}
    for name, directory in directories.items():
        print(f"Evaluating {name}: loading one matrix as float32", flush=True)
        started = time.perf_counter()
        source = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
        matrix = np.array(source, dtype=np.float32, order="C", copy=True)
        del source
        norm_min, norm_max = math.inf, 0.0
        for start in range(0, len(matrix), 4096):
            block = matrix[start:start+4096]
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite document embeddings in {name}")
            norms = np.linalg.norm(block, axis=1)
            if not np.isfinite(norms).all() or (norms <= 0).any():
                raise ValueError(f"Zero or invalid document embedding norms in {name}")
            norm_min, norm_max = min(norm_min, float(norms.min())), max(norm_max, float(norms.max()))
            block /= norms[:, None]
        del block, norms
        qv = np.array(np.load(qpaths[name], allow_pickle=False), dtype=np.float32, copy=True)
        norms = np.linalg.norm(qv, axis=1)
        if not np.isfinite(qv).all() or not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError(f"Non-finite or zero query embeddings in {name}")
        qv /= norms[:, None]
        variants = {k: [] for k in ("dense", "bm25", "rrf_50_50", "rrf_75_25", "rrf_25_75")}
        cosines = []
        for qi, query in enumerate(queries):
            scores = matrix @ qv[qi]
            dense = top_indices(scores, args.pool)
            lexical_ids = [i for i, _ in bm[qi]]
            rank_maps = {"dense": (dense, {i: float(scores[i]) for i in dense}), "bm25": (lexical_ids, dict(bm[qi]))}
            for key, weight in (("rrf_50_50", .5), ("rrf_75_25", .75), ("rrf_25_75", .25)):
                rank_maps[key] = fuse(dense, lexical_ids, weight)
            cosines.append({"id": query["id"], "negative": query["negative"], "top1": float(scores[dense[0]]), "all_document_cosines": distribution(scores), "top10_cosines": distribution(scores[dense[:10]])})
            for key, (ranking, rank_scores) in rank_maps.items():
                top = [hit(i, scores, query["relevant_doc_prefixes"], rank_scores[i]) for i in ranking[:10]]
                first = next((r for r, h in enumerate(top, 1) if h["weak_topic_match"]), None)
                variants[key].append({**query, "first_weak_topic_rank_at_10": None if query["negative"] else first, "top_hits": top})
            print(f"  {name}: {qi+1}/{len(queries)} {query['id']}", flush=True)
        data = {**models_meta[name], "seconds": time.perf_counter() - started, "original_document_norm_range": [norm_min, norm_max], "cosine_distributions": cosines, "dense_top1_cosine_by_group": {group: distribution([r["top1"] for r in cosines if r["negative"] == neg]) for group, neg in (("positive_weak_topic", False), ("negative_probes", True))}, "variants": {key: {"metrics": metrics(rows), "metrics_by_language": {lang: metrics([r for r in rows if r["id"].endswith("-" + lang)]) for lang in ("ru", "en")}, "queries": rows} for key, rows in variants.items()}}
        results["models"][name] = data
        write_json(out / f"{name}.json", data)
        del matrix, qv, scores
        gc.collect()
    conn.close()
    write_json(out / "results.json", results)
    with (out / "summary.md").open("x", encoding="utf-8") as stream:
        stream.write(summary(results))
    print(f"Completed. Results: {out / 'results.json'}; summary: {out / 'summary.md'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
