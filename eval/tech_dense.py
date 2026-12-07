#!/usr/bin/env python3
"""A6: technical track (tech-en, tech-mixed) x query languages, one retriever per call.

Document vectors cover the whole approved en+ru subset once; each dataset takes
its rows by chunk ID, so both corpora share one encoding. Existing A5 vectors are
reused after checking that revision, corpus and model files are unchanged; missing
ones (EmbeddingGemma 2 and its GGUF quants) are encoded here. Search is exact
float32 NumPy. Subcommands: check (no GPU), run KEY, bm25, report.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gguf = load(HERE / 'dense_gguf.py')
dense = gguf.dense
scorer = gguf.scorer

import os
DATA = Path(os.environ.get('DATA_ROOT') or os.environ.get('RETRIEVAL_DATA') or 'data/retrieval-bench-data')
SUBSET = DATA / 'a5-subset-20261122'
OLD_VECTORS = DATA / 'a5-vectors-20261122'
# Env overrides (2026-12-06, naturalness comparison): TECH_TAG picks tech-{en,mixed}-<tag>, TECH_ROOT the output dir
# name under DATA, TECH_LANGS a comma list of splits. Defaults reproduce A6.
_TAG = os.environ.get('TECH_TAG', '20261202')
DATASETS = {'tech-en': DATA / f'tech-en-{_TAG}', 'tech-mixed': DATA / f'tech-mixed-{_TAG}'}
ROOT = DATA / os.environ.get('TECH_ROOT', 'a6-tech-20261204')
LANGS = tuple(os.environ.get('TECH_LANGS', 'ru,en,sk,sk_nodiac').split(','))
CACHE = Path(os.environ.get('HF_HUB_CACHE', Path.home() / '.cache/huggingface/hub'))
DOWNLOADS = Path(os.environ.get('EMBED_DOWNLOADS', 'data/embedding-benchmark-downloads-20261111'))
GEMMA2 = Path(os.environ.get('GEMMA2_DIR', 'data/embeddinggemma-2'))
LLAMA = Path(os.environ.get('LLAMA_SERVER', 'llama-server'))
OLD = ('granite', 'harrier', 'gemma', 'e5', 'bge', 'qwen-embedding')
ST = OLD + ('gemma2',)
GGUF = ('gemma2-q8',)
KEYS = ST + GGUF


def snapshot(key):
    revision = dense.REVISIONS[key]
    if key == 'gemma2':
        return GEMMA2 / 'hf'
    if key in ('e5', 'bge', 'qwen-embedding'):
        return DOWNLOADS / dense.MODELS[key]['repo'].replace('/', '--')
    return CACHE / ('models--' + dense.MODELS[key]['repo'].replace('/', '--')) / 'snapshots' / revision


def vector_dir(key):
    return (OLD_VECTORS if key in OLD else ROOT / 'doc-vectors') / key


def subset_rows():
    manifest = json.loads((SUBSET / 'manifest.json').read_text())
    digest = scorer.sha256(SUBSET / 'corpus.jsonl.gz')
    if digest != manifest['files']['corpus.jsonl.gz']['sha256']:
        raise ValueError('Subset corpus checksum mismatch')
    return list(scorer.records(SUBSET / 'corpus.jsonl.gz')), digest


def load_vectors(key, ids, corpus_hash):
    import numpy as np
    directory = vector_dir(key)
    summary = json.loads((directory / 'summary.json').read_text())
    if summary['corpus_sha256'] != corpus_hash:
        raise ValueError(f'{key}: vectors belong to another corpus')
    if (directory / 'document-ids.txt').read_text().splitlines() != ids:
        raise ValueError(f'{key}: document ID order mismatch')
    expected = summary['documents']['vector_sha256']
    if scorer.sha256(directory / 'document-vectors.npy') != expected:
        raise ValueError(f'{key}: vector file changed')
    return np.load(directory / 'document-vectors.npy', mmap_mode='r', allow_pickle=False), summary


def verify_model(key, summary=None):
    """Model files must match the ones that produced the document vectors."""
    if key in GGUF:
        digest = gguf.verify(GEMMA2 / 'gguf' / gguf.FILES[key])
        if summary and summary['model_sha256'] != digest:
            raise ValueError(f'{key}: GGUF differs from the one that encoded documents')
        return digest
    hashes = dense.validate_snapshot(snapshot(key), dense.REVISIONS[key])
    if summary:
        if summary['model_revision'] != dense.REVISIONS[key]:
            raise ValueError(f'{key}: revision differs from document vectors')
        for name, entry in summary['model_files'].items():
            if hashes.get(name, {}).get('sha256') != entry['sha256']:
                raise ValueError(f'{key}: model file differs from document vectors: {name}')
    return hashes


def encode_gguf_documents(key, rows, corpus_hash):
    out = vector_dir(key)
    digest = verify_model(key)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'server.log').open('x') as log:
        process, base, command = gguf.start_server(LLAMA, GEMMA2 / 'gguf' / gguf.FILES[key], log, 99, 32, 0)
        try:
            meta = gguf.encode(base, [dense.document_text(r) for r in rows], gguf.DOCUMENT,
                               out / 'document-vectors.npy', 32, 512)
        finally:
            process.terminate()
            process.wait(60)
    (out / 'document-ids.txt').write_text('\n'.join(r['id'] for r in rows) + '\n')
    (out / 'summary.json').write_text(json.dumps({'model_key': key, 'model_sha256': digest, 'corpus_sha256': corpus_hash,
                                                  'documents': meta, 'server_command': command[1:]}, indent=2) + '\n')


def queries():
    """Every query text once; both datasets must agree on them."""
    texts = {}
    for name, path in DATASETS.items():
        seen = {}
        for row in scorer.records(path / 'queries.jsonl'):
            seen[(row['split'], row['original_id'])] = row['text']
        if texts and seen != texts:
            raise ValueError('Query texts differ between datasets')
        texts = seen
    return texts


def encode_queries(key, texts, out):
    import numpy as np
    if key in GGUF:
        summary = json.loads((vector_dir(key) / 'summary.json').read_text())
        verify_model(key, summary)
        with (out / 'server.log').open('x') as log:
            process, base, _ = gguf.start_server(LLAMA, GEMMA2 / 'gguf' / gguf.FILES[key], log, 99, 32, 0)
            try:
                gguf.encode(base, texts, gguf.QUERY, out / 'query-vectors.npy', 32, 512)
            finally:
                process.terminate()
                process.wait(60)
    else:
        import torch
        from sentence_transformers import SentenceTransformer
        config = dense.MODELS[key]
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        model = SentenceTransformer(str(snapshot(key)), device='cuda', trust_remote_code=False, local_files_only=True,
                                    model_kwargs={'dtype': {'fp16': torch.float16, 'bf16': torch.bfloat16}[config['dtype']]})
        model.max_seq_length = 512
        if key == 'qwen-embedding':
            model.tokenizer.padding_side = 'left'
        dense.encode(model, texts, config['query'], out / 'query-vectors.npy', config['dim'], 64, 512)
    return np.load(out / 'query-vectors.npy', allow_pickle=False)


def search_and_score(tag, rows, documents, query_keys, query_vectors, out, datasets=DATASETS):
    """query_keys[i] = (split, original query ID) for query_vectors[i]."""
    import numpy as np
    position = {row['id']: i for i, row in enumerate(rows)}
    results = {}
    for name, path in datasets.items():
        corpus = list(scorer.records(path / 'corpus.jsonl.gz'))
        ids = [r['id'] for r in corpus]
        originals = [r['original_id'] for r in corpus]
        matrix = np.asarray(documents[[position[o] for o in originals]], dtype=np.float32)
        qid = {(r['split'], r['original_id']): r['id'] for r in scorer.records(path / 'queries.jsonl')}
        for split in LANGS:
            directory = out / name / split
            directory.mkdir(parents=True, exist_ok=False)
            wanted = [i for i, key in enumerate(query_keys) if key[0] == split]
            similarities = query_vectors[wanted] @ matrix.T
            with (directory / 'run.trec').open('x') as stream:
                for i, scores in zip(wanted, similarities):
                    top = dense.ordered_top(scores, originals, None, 100, False)
                    for rank, index in enumerate(top, 1):
                        stream.write(f'{qid[query_keys[i]]} Q0 {ids[index]} {rank} {float(scores[index]):.10g} {tag}\n')
            results[f'{name}/{split}'] = scorer.evaluate(path, split, directory / 'run.trec', directory / 'scores')['metrics']
    return results


def finish(out, tag, results):
    (out / 'summary.json').write_text(json.dumps({'status': 'complete', 'retriever': tag, 'metrics': results,
                                                  'code_sha256': scorer.sha256(Path(__file__))}, indent=2) + '\n')


def run(key):
    out = ROOT / 'runs' / key
    if (out / 'summary.json').exists():
        print('skip (complete)', key)
        return
    if out.exists():
        out.rename(out.with_name(f'{key}.interrupted-{int(__import__("time").time())}'))
    rows, corpus_hash = subset_rows()
    directory = vector_dir(key)
    if key not in OLD and not (directory / 'summary.json').exists():
        if directory.exists():
            directory.rename(directory.with_name(f'{key}.interrupted-{int(__import__("time").time())}'))
        if key in GGUF:
            encode_gguf_documents(key, rows, corpus_hash)
        else:
            subprocess.run([sys.executable, '-I', '-B', str(HERE.parent / 'annotation' / 'a5_encode.py'),
                            '--corpus', str(SUBSET), '--model', key, '--model-path', str(snapshot(key)),
                            '--revision', dense.REVISIONS[key], '--out', str(directory)], check=True)
    documents, summary = load_vectors(key, [r['id'] for r in rows], corpus_hash)
    verify_model(key, summary)
    texts = queries()
    out.mkdir(parents=True)
    vectors = encode_queries(key, list(texts.values()), out)
    tag = f'dense_{key}'
    finish(out, tag, search_and_score(tag, rows, documents, list(texts), vectors, out))
    print('complete', key)


def bm25():
    lexical = load(HERE / 'bm25_qrels.py')
    out = ROOT / 'runs' / 'bm25'
    if (out / 'summary.json').exists():
        print('skip (complete) bm25')
        return
    if out.exists():
        out.rename(out.with_name(f'bm25.interrupted-{int(__import__("time").time())}'))
    results = {}
    for name, path in DATASETS.items():
        for split in LANGS:
            directory = out / name / split
            directory.parent.mkdir(parents=True, exist_ok=True)
            lexical.run(path, split, ROOT / f'{name}-fts5.sqlite', directory)
            report = json.loads(next(directory.rglob('results.json')).read_text())
            results[f'{name}/{split}'] = report['metrics']
    finish(out, 'bm25', results)
    print('complete bm25')


def unjudged_pairs(runs_root, datasets=DATASETS, depth=10):
    """(dataset-independent query ID, chunk ID) pairs in any top-depth with no judgment at all."""
    judged, found = set(), {}
    for name, path in datasets.items():
        original_query = {r['id']: r['original_id'] for r in scorer.records(path / 'queries.jsonl')}
        for r in scorer.records(path / 'qrels.jsonl'):
            judged.add((original_query[r['query_id']], r['corpus_id'].split(':doc:', 1)[1]))
    for run_file in sorted(runs_root.glob('*/*/*/run.trec')):
        system, name, split = run_file.parts[-4:-1]
        if '.interrupted-' in system:
            continue
        for line in run_file.read_text().splitlines():
            q, _, d, rank, _, _ = line.split()
            if int(rank) <= depth:
                pair = (q.rsplit(':', 1)[1], d.split(':doc:', 1)[1])
                if pair not in judged:
                    found.setdefault(pair, set()).add(f'{system}/{name}/{split}')
    return found


def report():
    runs = ROOT / 'runs'
    systems = {p.parent.name: json.loads(p.read_text())['metrics'] for p in sorted(runs.glob('*/summary.json'))}
    lines = ['# A6 technical track, raw tables', '',
             'Judged@10 is the share of returned top-10 chunks that have any judgment; unjudged ones score zero.']
    for name in DATASETS:
        for metric in ('nDCG@10', 'Recall@10', 'MRR@10', 'JudgedFractionOfReturned@10'):
            lines += ['', f'## {name}: {metric}', '', '| Retriever | ' + ' | '.join(LANGS) + ' |', '| --- |' + ' ---: |' * len(LANGS)]
            lines += [f'| {s} | ' + ' | '.join(f'{m[f"{name}/{l}"][metric]:.3f}' for l in LANGS) + ' |' for s, m in systems.items()]
    pairs = unjudged_pairs(runs)
    with (ROOT / 'unjudged-top10.jsonl').open('w') as f:
        for (query, chunk), where in sorted(pairs.items()):
            f.write(json.dumps({'qid': query, 'chunk_id': chunk, 'retrieved_by': sorted(where)}, ensure_ascii=False) + '\n')
    lines += ['', f'Unjudged query-chunk pairs in some top-10: {len(pairs)} (`unjudged-top10.jsonl`).']
    (ROOT / 'tables.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def check():
    rows, corpus_hash = subset_rows()
    ids = [r['id'] for r in rows]
    known = set(ids)
    for name, path in DATASETS.items():
        if any(r['original_id'] not in known for r in scorer.records(path / 'corpus.jsonl.gz')):
            raise ValueError(f'{name}: chunk absent from subset')
    texts = queries()
    print('subset', len(rows), 'query texts', len(texts), flush=True)
    for key in KEYS:
        if key in OLD:
            _, summary = load_vectors(key, ids, corpus_hash)
            verify_model(key, summary)
            print('ok', key, 'vectors reused, model files match', flush=True)
        else:
            verify_model(key)
            print('ok', key, 'model verified, documents to encode', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('check', 'run', 'bm25', 'report'))
    p.add_argument('key', nargs='?', choices=KEYS)
    a = p.parse_args()
    if (a.command == 'run') != bool(a.key):
        p.error('a model key goes with run, and only with run')
    run(a.key) if a.command == 'run' else {'check': check, 'bm25': bm25, 'report': report}[a.command]()
