#!/usr/bin/env python3
"""A5 pool step 2b: build the SQLite FTS5 BM25 index over the canonical approved subset (CPU, stdlib).

Reuses eval/bm25_qrels.open_index unchanged (unicode61 remove_diacritics 2, no stemming),
so pooling queries can use bm25_qrels.retrieve against the same index.
Usage: python3 -I a5_bm25_index.py CORPUS_DIR INDEX_PATH
"""
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location('bm25_qrels', Path(__file__).resolve().parent.parent / 'eval' / 'bm25_qrels.py')
bm25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm25)

corpus, index = Path(sys.argv[1]), Path(sys.argv[2])
if index.exists():
    raise SystemExit('Index path must be new')
manifest = json.loads((corpus / 'manifest.json').read_text())
conn = bm25.open_index(corpus, index, manifest)
print(json.dumps({'rows': conn.execute('SELECT count(*) FROM docs').fetchone()[0],
                  'probe': bm25.retrieve(conn, 'uplinkCapacity mKCP', 3)}))
conn.close()
