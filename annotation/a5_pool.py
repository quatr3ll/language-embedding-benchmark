#!/usr/bin/env python3
"""A5 pool step 3: candidate pool per question = union of top-K from BM25 and six dense models (offline GPU).

Inputs: review-published.json (qid, id = "<chunk id>::<n>", question), canonical subset,
BM25 index (a5_bm25_index.py), vector root (a5_encode_all.sh; every model summary must match
the subset corpus hash). Query prefixes and dtypes come from eval/dense_qrels.py.
The source chunk is always in the pool (judged 2 by design, decisions/2026-11-20-a4-annotation-design.md).
Output directory must be new: pool.jsonl, runs/<system>.trec (top 100), summary.json.
The source-chunk hit rate in summary is a pool diagnostic, not a benchmark score (questions are unreviewed and
were written from these chunks).
Usage: python -I -B a5_pool.py --questions JSON --corpus DIR --bm25 SQLITE --vectors DIR --out NEW_DIR [--k 10]
"""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dense = load('dense_qrels', HERE.parent / 'eval' / 'dense_qrels.py')
bm25 = load('bm25_qrels', HERE.parent / 'eval' / 'bm25_qrels.py')
encoder = load('a5_encode', HERE / 'a5_encode.py')
scorer = dense.scorer
ORDER = ['bm25', 'granite', 'harrier', 'gemma', 'e5', 'bge', 'qwen-embedding']
DEPTH = 100


def model_paths():
    cache = Path(os.environ.get('HF_HUB_CACHE', Path.home() / '.cache/huggingface/hub'))
    downloads = Path(os.environ.get('EMBED_DOWNLOADS', 'data/embedding-benchmark-downloads-20261111'))
    r = dense.REVISIONS
    return {'granite': cache / 'models--ibm-granite--granite-embedding-311m-multilingual-r2/snapshots' / r['granite'],
            'harrier': cache / 'models--microsoft--harrier-oss-v1-270m/snapshots' / r['harrier'],
            'gemma': cache / 'models--unsloth--embeddinggemma-300m/snapshots' / r['gemma'],
            'e5': downloads / 'intfloat--multilingual-e5-base', 'bge': downloads / 'BAAI--bge-m3',
            'qwen-embedding': downloads / 'Qwen--Qwen3-Embedding-0.6B'}


def dense_runs(key, path, questions, vectors, corpus_hash, corpus_ids):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    summary = json.loads((vectors / key / 'summary.json').read_text())
    if summary['status'] != 'complete' or summary['corpus_sha256'] != corpus_hash or summary['model_revision'] != dense.REVISIONS[key]:
        raise ValueError(f'{key}: vectors do not match corpus/revision')
    if (vectors / key / 'document-ids.txt').read_text().split('\n')[:-1] != corpus_ids:
        raise ValueError(f'{key}: document id order differs from corpus')
    if scorer.sha256(vectors / key / 'document-vectors.npy') != summary['documents']['vector_sha256']:
        raise ValueError(f'{key}: vector file hash mismatch')
    config = dense.MODELS[key]
    dense.validate_snapshot(path, dense.REVISIONS[key])
    encoder.verify_download(key, path, dense.REVISIONS[key])
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}[config['dtype']]
    model = SentenceTransformer(str(path), device='cuda', trust_remote_code=False, local_files_only=True, model_kwargs={'dtype': dtype})
    model.max_seq_length = 512
    if key == 'qwen-embedding':
        model.tokenizer.padding_side = 'left'
    texts = [config['query'] + q['question'] for q in questions]
    q = dense.normalize(model.encode(texts, batch_size=64, prompt='', normalize_embeddings=True, convert_to_numpy=True,
                                     show_progress_bar=False), config['dim'])
    del model
    torch.cuda.empty_cache()
    docs = torch.tensor(np.load(vectors / key / 'document-vectors.npy', allow_pickle=False), device='cuda', dtype=torch.float32)
    runs = {}
    with torch.inference_mode():
        sims = (torch.tensor(q, device='cuda') @ docs.T).cpu().numpy()
    for question, scores in zip(questions, sims):
        top = dense.ordered_top(scores, [None] * len(scores), 'x', DEPTH, exclude=False)
        runs[question['qid']] = [(corpus_ids[i], float(scores[i])) for i in top]
    del docs
    torch.cuda.empty_cache()
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--questions', type=Path, required=True)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--bm25', type=Path, required=True)
    p.add_argument('--vectors', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--k', type=int, default=10)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit('Output directory must be new')
    started = time.monotonic()
    manifest = json.loads((a.corpus / 'manifest.json').read_text())
    corpus_hash = scorer.sha256(a.corpus / 'corpus.jsonl.gz')
    if corpus_hash != manifest['files']['corpus.jsonl.gz']['sha256']:
        raise SystemExit('Corpus checksum mismatch')
    corpus_ids = [row['id'] for row in scorer.records(a.corpus / 'corpus.jsonl.gz')]
    known = set(corpus_ids)
    questions = json.loads(a.questions.read_text())
    for q in questions:
        q['source_chunk'] = q['id'].split('::')[0]
        if q['source_chunk'] not in known:
            raise SystemExit(f'{q["qid"]}: source chunk not in corpus')
    runs = {}
    conn = bm25.open_index(a.corpus, a.bm25, manifest)
    runs['bm25'] = {q['qid']: bm25.retrieve(conn, q['question'], DEPTH) for q in questions}
    conn.close()
    for key, path in model_paths().items():
        print(json.dumps({'phase': 'queries', 'model': key}), flush=True)
        runs[key] = dense_runs(key, path, questions, a.vectors, corpus_hash, corpus_ids)
    a.out.mkdir(parents=True)
    (a.out / 'runs').mkdir()
    for system in ORDER:
        with (a.out / 'runs' / f'{system}.trec').open('x') as f:
            for q in questions:
                for rank, (did, value) in enumerate(runs[system][q['qid']], 1):
                    f.write(f'{q["qid"]} Q0 {did} {rank} {value:.10g} {system}\n')
    sizes, hits = [], {s: {'at_k': 0, 'at_100': 0} for s in ORDER}
    with (a.out / 'pool.jsonl').open('x') as f:
        for q in questions:
            pool = {q['source_chunk']: {'source': True, 'ranks': {}}}
            for system in ORDER:
                ranked = [did for did, _ in runs[system][q['qid']]]
                if q['source_chunk'] in ranked[:a.k]:
                    hits[system]['at_k'] += 1
                if q['source_chunk'] in ranked:
                    hits[system]['at_100'] += 1
                for rank, did in enumerate(ranked[:a.k], 1):
                    pool.setdefault(did, {'source': False, 'ranks': {}})['ranks'][system] = rank
            # Order: source first, then by number of systems that retrieved it, then best rank.
            items = sorted(pool.items(), key=lambda kv: (not kv[1]['source'], -len(kv[1]['ranks']),
                                                         min(kv[1]['ranks'].values(), default=0), kv[0]))
            sizes.append(len(items))
            f.write(json.dumps({'qid': q['qid'], 'type': q['type'], 'question': q['question'], 'source_chunk': q['source_chunk'],
                                'candidates': [{'id': did, **meta} for did, meta in items]}, ensure_ascii=False) + '\n')
    sizes.sort()
    summary = {'questions': len(questions), 'k': a.k, 'depth_saved': DEPTH, 'systems': ORDER, 'corpus_sha256': corpus_hash,
               'questions_sha256': scorer.sha256(a.questions),
               'pool_size': {'min': sizes[0], 'median': sizes[len(sizes) // 2], 'max': sizes[-1], 'total': sum(sizes)},
               'source_chunk_hits_diagnostic': hits,
               'note': 'Diagnostic only: questions unreviewed, written from source chunks; pool biased to these 7 systems.',
               'code_sha256': scorer.sha256(Path(__file__)), 'seconds': time.monotonic() - started}
    (a.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary['pool_size']), json.dumps(hits))


if __name__ == '__main__':
    main()
