#!/usr/bin/env python3
"""A5 pool step 1: write the approved corpus subset as a canonical retrieval corpus (offline, deterministic).

Keeps every chunk (en and ru) whose source is in the approved list of a5_select.py
(decisions/2026-11-12-corpus-licenses.md). Chunk text already starts with its
"title > section" line, so the canonical title is empty and text is used as is.
Output directory must be new: corpus.jsonl.gz (gzip mtime 0) + manifest.json.
Usage: python3 -I a5_subset.py CHUNKS_JSONL OUT_DIR
"""
import gzip
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

spec = importlib.util.spec_from_file_location('a5_select', Path(__file__).with_name('a5_select.py'))
select = importlib.util.module_from_spec(spec)
spec.loader.exec_module(select)
SOURCE = 'ru-tech-a5-approved-subset'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise SystemExit('Output directory must be new')
    out.mkdir(parents=True)
    approved = set(select.APPROVED)
    count, tokens, seen = 0, 0, set()
    by_source, by_lang = Counter(), Counter()
    with open(out / 'corpus.jsonl.gz', 'xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as gz:
        for line in open(src, encoding='utf-8'):
            c = json.loads(line)
            if c['source'] not in approved:
                continue
            if c['id'] in seen or not c['text'].strip():
                raise SystemExit(f'Duplicate or empty chunk: {c["id"]}')
            seen.add(c['id'])
            row = {'id': c['id'], 'original_id': c['id'], 'source': SOURCE, 'title': '', 'text': c['text'],
                   'corpus_source': c['source'], 'lang': c['lang'], 'doc_id': c['doc_id'], 'url': c['url']}
            gz.write((json.dumps(row, ensure_ascii=False) + '\n').encode())
            count += 1; tokens += c['tokens']; by_source[c['source']] += 1; by_lang[c['lang']] += 1
    missing = approved - set(by_source)
    if missing:
        raise SystemExit(f'Approved sources absent from chunks: {sorted(missing)}')
    manifest = {'schema_version': 1, 'source': SOURCE, 'corpus_count': count, 'chunker_tokens_total': tokens,
                'chunks_file': str(src), 'chunks_sha256': sha256(src), 'approved_sources': sorted(approved),
                'by_source': dict(sorted(by_source.items())), 'by_lang': dict(by_lang),
                'code_sha256': {'a5_subset.py': sha256(Path(__file__)), 'a5_select.py': sha256(Path(select.__file__))},
                'files': {'corpus.jsonl.gz': {'sha256': sha256(out / 'corpus.jsonl.gz')}},
                'note': 'Pool/judging corpus for A5; no queries or qrels yet.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'corpus_count': count, 'by_lang': dict(by_lang)}))


if __name__ == '__main__':
    main()
