#!/usr/bin/env python3
"""Import pinned MTEB RuBQRetrieval with full original corpus and exact qrels.

Stdlib only. No model/API keys, remote-code execution, or original QA adaptation.
Run with python -I outside raw-data folders. Existing outputs are never replaced.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

REPO = 'ai-forever/rubq-retrieval'
REVISION = 'e19b6ffa60b3bc248e0b41f4cc37c26a55c2a67b'
SOURCE = 'rubq-retrieval'
FILES = {
    'data/corpus.jsonl.zip': {'bytes': 13658222, 'sha256': 'e85e25931deacb6e6406bb4431c73098a29b405d11073f0ef44f9ada5f401ca8'},
    'data/queries.jsonl': {'bytes': 188000, 'git_blob_sha1': '4d95f21b6321c4e928647006ec92d219363c712f'},
    'data/test.jsonl': {'bytes': 154718, 'git_blob_sha1': 'cf80b33466ddfc3c29878802dedbb327b6ede6a4'},
}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def verify_file(path, expected):
    size = path.stat().st_size
    if size != expected['bytes']: raise ValueError(f'{path.name}: upstream byte-size mismatch')
    if 'sha256' in expected and sha256(path) != expected['sha256']:
        raise ValueError(f'{path.name}: upstream SHA-256 mismatch')
    if 'git_blob_sha1' in expected:
        h = hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as f:
            for block in iter(lambda: f.read(2**20), b''): h.update(block)
        if h.hexdigest() != expected['git_blob_sha1']:
            raise ValueError(f'{path.name}: upstream Git blob hash mismatch')


def download(raw):
    if raw.exists() or raw.is_symlink(): raise ValueError('Raw download directory must be new')
    raw.mkdir(parents=True, exist_ok=False)
    provenance = []
    for remote, expected in FILES.items():
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{remote}'
        path = raw / Path(remote).name
        request = urllib.request.Request(url, headers={'User-Agent': 'retrieval-dataset-importer/1.0'})
        with urllib.request.urlopen(request, timeout=90) as response, path.open('xb') as target:
            remaining = expected['bytes']
            while True:
                chunk = response.read(min(2**20, remaining + 1))
                if not chunk: break
                remaining -= len(chunk)
                if remaining < 0: raise ValueError('Download exceeds upstream size')
                target.write(chunk)
        verify_file(path, expected)
        provenance.append({'file': path.name, 'url': url, 'revision': REVISION,
                           **expected, 'sha256': sha256(path)})
        print('downloaded and verified', path.name, flush=True)
    # Preserve the actual sparse upstream card; do not execute downloaded loaders.
    url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/README.md'
    request = urllib.request.Request(url, headers={'User-Agent': 'retrieval-dataset-importer/1.0'})
    with urllib.request.urlopen(request, timeout=30) as response:
        card = response.read(2**20 + 1)
    if len(card) > 2**20: raise ValueError('Upstream card too large')
    (raw / 'upstream-README.md').write_bytes(card)
    provenance.append({'file': 'upstream-README.md', 'url': url, 'revision': REVISION,
                       'bytes': len(card), 'sha256': sha256(raw / 'upstream-README.md')})
    (raw / 'download-manifest.json').write_text(json.dumps({'source': SOURCE, 'revision': REVISION,
                                                          'status': 'complete', 'files': provenance}, indent=2) + '\n')
    return provenance


def rows(stream):
    for number, line in enumerate(stream, 1):
        row = json.loads(line)
        if not isinstance(row, dict): raise ValueError(f'Line {number}: expected JSON object')
        yield row


def original_id(value):
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError('Expected original string ID, not a row number')
    return value


def doc_id(value): return SOURCE + ':doc:' + original_id(value)
def query_id(value): return SOURCE + ':test:query:' + original_id(value)


def text(row, field, allow_empty=False):
    value = row.get(field)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError('Expected string field ' + field)
    return value


def convert(raw, out, provenance=None, verify=True):
    if out.exists() or out.is_symlink(): raise ValueError('Canonical output directory must be new')
    before = {name: sha256(raw / Path(name).name) for name in FILES}
    if verify:
        for name, expected in FILES.items(): verify_file(raw / Path(name).name, expected)
    out.mkdir(parents=True, exist_ok=False)
    seen_docs, seen_queries, seen_qrels = set(), set(), set()
    corpus_count, positive = 0, 0
    with zipfile.ZipFile(raw / 'corpus.jsonl.zip') as archive:
        # Read a single expected member directly: no extractall/path traversal/symlinks.
        if archive.namelist() != ['corpus.jsonl']:
            raise ValueError('Unexpected ZIP member list')
        member = archive.getinfo('corpus.jsonl')
        if member.file_size > 128 * 2**20: raise ValueError('Corpus ZIP expansion exceeds bound')
        with archive.open(member) as binary, io.TextIOWrapper(binary, encoding='utf-8') as source:
            # mtime/name fixed for byte-reproducible gzip output.
            with (out / 'corpus.jsonl.gz').open('xb') as target:
                with gzip.GzipFile(fileobj=target, mode='wb', filename='', mtime=0) as compressed:
                    for row in rows(source):
                        oid = original_id(row.get('_id'))
                        if oid in seen_docs: raise ValueError('Duplicate original corpus ID')
                        seen_docs.add(oid)
                        result = {'id': doc_id(oid), 'original_id': oid, 'source': SOURCE, 'lang': 'ru',
                                  'title': text(row, 'title', True), 'text': text(row, 'text')}
                        compressed.write((json.dumps(result, ensure_ascii=False) + '\n').encode())
                        corpus_count += 1
    with (raw / 'queries.jsonl').open(encoding='utf-8') as source, (out / 'queries.jsonl').open('x', encoding='utf-8') as target:
        for row in rows(source):
            oid = original_id(row.get('_id'))
            if oid in seen_queries: raise ValueError('Duplicate original query ID')
            seen_queries.add(oid)
            result = {'id': query_id(oid), 'original_id': oid, 'source': SOURCE, 'split': 'test',
                      'lang': 'ru', 'text': text(row, 'text')}
            target.write(json.dumps(result, ensure_ascii=False) + '\n')
    coverage = Counter()
    with (raw / 'test.jsonl').open(encoding='utf-8') as source, (out / 'qrels.jsonl').open('x', encoding='utf-8') as target:
        for row in rows(source):
            qid, did = original_id(row.get('query-id')), original_id(row.get('corpus-id'))
            rel = row.get('score')
            if type(rel) is not int or rel < 0: raise ValueError('Expected nonnegative integer relevance')
            if qid not in seen_queries or did not in seen_docs: raise ValueError('Qrel references absent query/document')
            if (qid, did) in seen_qrels: raise ValueError('Duplicate qrel')
            seen_qrels.add((qid, did))
            if rel > 0: positive += 1; coverage[qid] += 1
            result = {'query_id': query_id(qid), 'corpus_id': doc_id(did), 'relevance': rel,
                      'source': SOURCE, 'split': 'test', 'annotation_origin': 'upstream_human_judgments'}
            target.write(json.dumps(result, ensure_ascii=False) + '\n')
    if not seen_queries or any(coverage[qid] == 0 for qid in seen_queries):
        raise ValueError('Each test query must retain at least one positive qrel')
    if verify and (corpus_count, len(seen_queries), len(seen_qrels)) != (56826, 1692, 2845):
        raise ValueError('Pinned upstream counts disagree with canonical output')
    if before != {name: sha256(raw / Path(name).name) for name in FILES}:
        raise ValueError('Raw inputs changed during conversion')
    manifest = {'schema_version': 1, 'status': 'complete', 'source': SOURCE, 'dataset_repo': REPO,
                'revision': REVISION, 'corpus_scope': 'original_full_corpus', 'corpus_count': corpus_count,
                'queries_per_split': {'test': len(seen_queries)}, 'qrels_per_split': {'test': len(seen_qrels)},
                'positive_qrels_per_split': {'test': positive}, 'missing_query_references': 0, 'missing_corpus_references': 0,
                'annotation_origin': 'upstream_human_judgments',
                'upstream_helper_configs': {'queries': 'queries', 'corpus': 'corpus', 'default': 'test'},
                'mteb_reference': {'commit': '652cacc6d2ecfb5eb9fa01a76842b23287dc117b', 'task': 'RuBQRetrieval',
                                   'main_score': 'ndcg_at_10', 'ignore_identical_ids': True},
                'parity_caveat': 'Typed canonical namespaces prevent query/doc ID collision. For strict MTEB parity, '
                                 'retrieval must additionally ignore hits with equal ORIGINAL query/document IDs '
                                 'before truncation; generic exact-qrels scoring does not do this.',
                'license': {'declared': 'CC-BY-SA-4.0', 'retrieval_repo_license_missing': True,
                            'evidence': ['https://github.com/embeddings-benchmark/mteb/blob/652cacc6d2ecfb5eb9fa01a76842b23287dc117b/mteb/tasks/retrieval/rus/ru_bq_retrieval.py',
                                         'https://github.com/vladislavneon/RuBQ/blob/master/LICENSE.txt'],
                            'caveat': 'Retrieval card has no license/attribution. Preserve upstream RuBQ and Wikipedia '
                                      'provenance and share-alike requirements; repository code license cannot relicense data.'},
                'input_sha256': before, 'downloads': provenance or [], 'code_sha256': sha256(Path(__file__)),
                'files': {name: {'sha256': sha256(out / name), 'bytes': (out / name).stat().st_size}
                          for name in ('corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')}}
    with (out / 'manifest.json').open('x', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False); f.write('\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, required=True, help='New download folder, or verified existing inputs with --convert-only')
    p.add_argument('--out', type=Path, required=True, help='New canonical output folder')
    p.add_argument('--convert-only', action='store_true', help='Read already downloaded files; no networking')
    a = p.parse_args()
    try:
        if a.out.exists() or a.out.is_symlink(): raise ValueError('Canonical output directory must be new')
        if a.convert_only:
            provenance = json.loads((a.raw / 'download-manifest.json').read_text())['files']
        else: provenance = download(a.raw)
        result = convert(a.raw, a.out, provenance)
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as error:
        print('RuBQ import failed: ' + str(error), file=sys.stderr); return 1
    print(json.dumps({k: result[k] for k in ('status', 'source', 'corpus_count', 'queries_per_split', 'qrels_per_split')}))
    return 0


if __name__ == '__main__': raise SystemExit(main())
