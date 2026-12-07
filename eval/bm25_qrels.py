#!/usr/bin/env python3
"""Full-corpus SQLite FTS5 lexical baseline for the canonical retrieval suite.

Offline, stdlib only; no stemming/translation, models, API calls or source writes.
Produces a canonical TREC run, then scores all queries with exact passage qrels.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

spec = importlib.util.spec_from_file_location('exact_qrels', Path(__file__).with_name('score_qrels.py'))
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
INDEX_VERSION = 'canonical-fts5-v1'


def open_index(dataset, path, manifest):
    corpus_hash = score.sha256(dataset / 'corpus.jsonl.gz')
    expected_hash = manifest.get('files', {}).get('corpus.jsonl.gz', {}).get('sha256')
    if expected_hash and expected_hash != corpus_hash:
        raise ValueError('Corpus hash disagrees with import manifest')
    metadata = {'version': INDEX_VERSION, 'corpus_sha256': corpus_hash,
                'source': manifest['source'], 'rows': str(manifest['corpus_count'])}
    if path.exists():
        conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            if dict(conn.execute('SELECT key,value FROM metadata')) != metadata:
                raise ValueError('Index metadata mismatch; choose a new index path')
            if conn.execute('SELECT count(*) FROM docs').fetchone()[0] != manifest['corpus_count']:
                raise ValueError('Index row count mismatch')
            return conn
        except Exception:
            conn.close(); raise
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.building')
    if temporary.exists():
        raise ValueError('Incomplete index exists; inspect it and choose a new index path')
    conn = sqlite3.connect(temporary)
    try:
        conn.execute('PRAGMA cache_size=-65536')
        conn.execute('PRAGMA temp_store=FILE')
        conn.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        conn.execute('CREATE TABLE docs(rowid INTEGER PRIMARY KEY,id TEXT UNIQUE NOT NULL,original_id TEXT NOT NULL,title TEXT NOT NULL,text TEXT NOT NULL)')
        conn.execute("CREATE VIRTUAL TABLE fts USING fts5(title,text,content='docs',content_rowid='rowid',tokenize='unicode61 remove_diacritics 2')")
        batch, count = [], 0
        for row in score.records(dataset / 'corpus.jsonl.gz'):
            did = score.identifier(row.get('id')); oid = score.identifier(row.get('original_id'))
            if row.get('source') != manifest['source'] or not isinstance(row.get('title'), str) or not isinstance(row.get('text'), str) or not row['text'].strip():
                raise ValueError('Invalid canonical corpus source/title/text')
            count += 1
            batch.append((count, did, oid, row['title'], row['text']))
            if len(batch) == 10000:
                conn.executemany('INSERT INTO docs VALUES (?,?,?,?,?)', batch); conn.commit(); batch.clear()
                print('indexed', count, flush=True)
        conn.executemany('INSERT INTO docs VALUES (?,?,?,?,?)', batch)
        if count != manifest['corpus_count']:
            raise ValueError('Corpus count disagrees with import manifest')
        print('building FTS5', count, flush=True)
        conn.execute("INSERT INTO fts(fts) VALUES ('rebuild')")
        if score.sha256(dataset / 'corpus.jsonl.gz') != corpus_hash:
            raise ValueError('Corpus changed during index construction')
        conn.executemany('INSERT INTO metadata VALUES (?,?)', metadata.items())
        conn.commit(); conn.close()
        # Atomic promotion without overwriting an index created by another process.
        import os
        os.link(temporary, path)
        temporary.unlink()
        return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    except Exception:
        conn.close()
        # Keep failed builds for inspection; do not delete existing work.
        raise


def retrieve(conn, query, top_k, exclude_original_id=None):
    tokens = list(dict.fromkeys(re.findall(r'[^\W_]+', query.casefold(), re.UNICODE)))
    if not tokens: return []
    expression = ' OR '.join('"' + t.replace('"', '""') + '"' for t in tokens)
    sql = ('SELECT docs.id,bm25(fts) AS cost FROM fts JOIN docs ON docs.rowid=fts.rowid '
           'WHERE fts MATCH ?')
    params = [expression]
    if exclude_original_id is not None:
        sql += ' AND docs.original_id != ?'; params.append(exclude_original_id)
    sql += ' ORDER BY cost ASC,docs.rowid ASC LIMIT ?'; params.append(top_k)
    return [(did, -cost) for did, cost in conn.execute(sql, params)]


def run(dataset, split, index, out, top_k=100, identical_ids='upstream'):
    if out.exists() or out.is_symlink(): raise ValueError('Output directory must be new')
    if type(top_k) is not int or top_k < 10: raise ValueError('top_k must be at least 10')
    if identical_ids not in ('upstream', 'keep'): raise ValueError('Unknown identical-ID policy')
    started = time.monotonic()
    before = {name: score.sha256(dataset / name) for name in ('manifest.json', 'queries.jsonl', 'qrels.jsonl')}
    manifest, queries, _ = score.load_labels(dataset, split)
    excluded = identical_ids == 'upstream' and bool(manifest.get('mteb_reference', {}).get('ignore_identical_ids'))
    if excluded and any(not isinstance(q.get('original_id'), str) for q in queries.values()):
        raise ValueError('Original query IDs required for upstream identical-ID filtering')
    conn = open_index(dataset, index, manifest)
    try:
        out.mkdir(parents=True, exist_ok=False)
        count = 0
        with (out / 'run.trec').open('x', encoding='utf-8') as f:
            for number, (qid, query) in enumerate(queries.items(), 1):
                hits = retrieve(conn, query['text'], top_k, query['original_id'] if excluded else None)
                for rank, (did, value) in enumerate(hits, 1):
                    f.write(f'{qid} Q0 {did} {rank} {value:.17g} sqlite-fts5\n')
                    count += 1
                if number % 100 == 0: print('retrieved', number, '/', len(queries), flush=True)
        if any(score.sha256(dataset / name) != digest for name, digest in before.items()):
            raise ValueError('Labels/manifest changed during retrieval')
        result = score.evaluate(dataset, split, out / 'run.trec', out / 'scores', (10, 100))
        summary = {key: result[key] for key in ('source', 'split', 'corpus_scope', 'corpus_count', 'queries', 'missing_run_queries', 'metrics')}
        summary.update(status='complete', retriever='SQLite FTS5 BM25', top_k=top_k, returned_rows=count,
                       tokenizer='unicode61 remove_diacritics 2; unique OR tokens; no stemming, stopwords or translation',
                       weights={'title': 1, 'text': 1}, tie_break='original corpus row order',
                       ignore_equal_original_ids=excluded, seconds=time.monotonic() - started,
                       sqlite_version=sqlite3.sqlite_version, python_version=sys.version.split()[0],
                       baseline_code_sha256=score.sha256(Path(__file__)),
                       scoring_code_sha256=result['code_sha256'], dataset_sha256=result['dataset_sha256'],
                       run_sha256=result['run_sha256'],
                       limitation='Untuned lexical baseline, not official leaderboard parity or a tuned multilingual BM25 implementation.')
        with (out / 'summary.json').open('x', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, allow_nan=False); f.write('\n')
        return summary
    finally:
        conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--index', type=Path, required=True, help='Separate reusable index; mismatch is refused')
    p.add_argument('--out', type=Path, required=True, help='New run directory')
    p.add_argument('--top-k', type=int, default=100)
    p.add_argument('--identical-ids', choices=('upstream', 'keep'), default='upstream')
    a = p.parse_args()
    try: result = run(a.dataset, a.split, a.index, a.out, a.top_k, a.identical_ids)
    except (ValueError, OSError, KeyError, TypeError, sqlite3.Error) as error:
        print(f'Lexical baseline failed: {error}', file=sys.stderr); return 1
    print(json.dumps(result)); return 0


if __name__ == '__main__': raise SystemExit(main())
