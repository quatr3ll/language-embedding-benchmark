#!/usr/bin/env python3
"""Offline GPU dense retrieval over an imported full corpus; no model downloads.

Run with python -I from outside model/dataset directories. Use pinned local model
snapshots. Each output directory is new; completed runs include source hashes.
The common max-length track includes model-specific prefixes in its token limit.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

spec = importlib.util.spec_from_file_location('score_qrels', Path(__file__).with_name('score_qrels.py'))
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)

MODELS = {
    'granite': {'repo': 'ibm-granite/granite-embedding-311m-multilingual-r2', 'dim': 768, 'dtype': 'fp16', 'query': '', 'document': ''},
    'harrier': {'repo': 'microsoft/harrier-oss-v1-270m', 'dim': 640, 'dtype': 'bf16', 'query': 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ', 'document': ''},
    'gemma': {'repo': 'unsloth/embeddinggemma-300m', 'dim': 768, 'dtype': 'bf16', 'query': 'task: search result | query: ', 'document': 'title: none | text: '},
    'gemma2': {'repo': 'google/embeddinggemma-2', 'dim': 768, 'dtype': 'bf16', 'query': 'task: search result | query: ', 'document': 'title: none | text: '},
    'e5': {'repo': 'intfloat/multilingual-e5-base', 'dim': 768, 'dtype': 'fp16', 'query': 'query: ', 'document': 'passage: '},
    'bge': {'repo': 'BAAI/bge-m3', 'dim': 1024, 'dtype': 'fp16', 'query': '', 'document': ''},
    'qwen-embedding': {'repo': 'Qwen/Qwen3-Embedding-0.6B', 'dim': 1024, 'dtype': 'bf16', 'query': 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:', 'document': ''},
}
REVISIONS = {
    'granite': '44399559930365213510b1ee2eb15ded83374f0e',
    'harrier': '31de22b673913c7d658c0f03f792d77c2dcf8ebd',
    'gemma': 'bfa3c846ac738e62aa61806ef9112d34acb1dc5a',
    'gemma2': 'f9972ac22e696a105c482202646979e33e4b5a1e',
    'e5': 'd128750597153bb5987e10b1c3493a34e5a4502a',
    'bge': '5617a9f61b028005a4858fdac845db406aefb181',
    'qwen-embedding': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
}
ALLOWED_MODULES = {'sentence_transformers.models.' + name for name in ('Transformer', 'Pooling', 'Normalize', 'Dense')}
# sentence-transformers >= 6 saves the same built-in classes under new paths (EmbeddingGemma 2).
ALLOWED_MODULES |= {'sentence_transformers.base.modules.transformer.Transformer',
                    'sentence_transformers.base.modules.normalize.Normalize',
                    'sentence_transformers.sentence_transformer.modules.pooling.Pooling'}
# Enforce offline loading and safe deserialization even in downstream loaders.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'


def validate_snapshot(path, revision):
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Expected immutable 40-character model revision')
    if not path.is_dir():
        raise ValueError('Missing local model snapshot')
    modules = path / 'modules.json'
    if modules.exists():
        for row in json.loads(modules.read_text()):
            if row.get('type') not in ALLOWED_MODULES:
                raise ValueError('Only installed built-in SentenceTransformer modules are allowed')
            relative = Path(row.get('path', ''))
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe module path')
            if row['type'].endswith('.Dense'):
                dense = json.loads((path / relative / 'config.json').read_text())
                if dense.get('activation_function') not in (None, 'torch.nn.modules.linear.Identity', 'torch.nn.modules.activation.Tanh'):
                    raise ValueError('Unaudited Dense activation')
    else:
        raise ValueError('Explicit audited SentenceTransformer modules.json required')
    for config in path.rglob('config*.json'):
        data = json.loads(config.read_text())
        if data.get('auto_map'):
            # Native transformers support is required; no repository code runs.
            print(json.dumps({'notice': 'auto_map present; trust_remote_code remains false', 'file': str(config.relative_to(path))}), flush=True)
    return {str(p.relative_to(path)): {'bytes': p.stat().st_size, 'sha256': scorer.sha256(p)}
            for p in sorted(path.rglob('*')) if p.is_file() and p.suffix in ('.json', '.safetensors', '.bin', '.model', '.txt') and p.name != 'manifest.json'}


def document_text(row):
    title = row.get('title', '')
    if not isinstance(title, str):
        raise ValueError('Expected string corpus title')
    return (title + '\n' if title else '') + row['text']


def normalize(vectors, dimension):
    import numpy as np
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != dimension or not np.isfinite(values).all():
        raise ValueError('Invalid embedding shape or nonfinite values')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('Zero embedding')
    return values / norms


def ordered_top(scores, originals, query_original, k, exclude=True):
    import numpy as np
    values = np.asarray(scores)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite similarity')
    indices = np.arange(len(values))
    if exclude:
        indices = indices[np.asarray(originals) != query_original]
    # Stable score-descending order; corpus row index breaks ties, including at k.
    return indices[np.argsort(-values[indices], kind='stable')[:k]]


def encode(model, texts, prefix, destination, dimension, batch, max_length):
    import numpy as np
    import torch
    matrix = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32, shape=(len(texts), dimension))
    truncated = 0
    token_total = 0
    torch.cuda.synchronize()
    started = time.monotonic()
    for offset in range(0, len(texts), batch):
        chunk = [prefix + t for t in texts[offset:offset + batch]]
        lengths = [len(ids) for ids in model.tokenizer(chunk, truncation=False, padding=False)['input_ids']]
        truncated += sum(n > max_length for n in lengths)
        token_total += sum(min(n, max_length) for n in lengths)
        result = model.encode(chunk, batch_size=batch, prompt='', normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        matrix[offset:offset + len(chunk)] = normalize(result, dimension)
        if offset == 0 or (offset // batch) % 50 == 0:
            print(json.dumps({'phase': 'encode', 'file': destination.name, 'completed': offset + len(chunk), 'total': len(texts)}), flush=True)
    matrix.flush()
    torch.cuda.synchronize()
    return {'seconds': time.monotonic() - started, 'rows': len(texts), 'truncated_rows': truncated,
            'post_prefix_input_tokens_capped': token_total, 'vector_sha256': scorer.sha256(destination)}


def run(dataset, split, model_key, model_path, revision, out, batch=64, max_length=512, top_k=100):
    import gc
    import numpy as np
    import torch
    import transformers
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    if out.exists() or out.is_symlink():
        raise ValueError('Output directory must be new')
    if batch < 1 or not 1 <= max_length <= 512 or top_k < 100:
        raise ValueError('Positive batch, common max_length <=512 and top_k >=100 required')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for this runner')
    config = MODELS[model_key]
    if revision != REVISIONS[model_key]:
        raise ValueError('Model revision differs from pinned benchmark revision')
    if model_key in ('granite', 'harrier', 'gemma') and model_path.name != revision:
        raise ValueError('Expected pinned Hugging Face cache snapshot path')
    model_hashes = validate_snapshot(model_path, revision)
    download_manifest_hash = None
    if model_key in ('gemma2', 'e5', 'bge', 'qwen-embedding'):
        download_manifest_path = model_path.parent / 'manifest.json'
        download_manifest_hash = scorer.sha256(download_manifest_path)
        downloaded = json.loads(download_manifest_path.read_text())
        matching = [m for m in downloaded['models'] if m['repo'] == config['repo'] and m['revision'] == revision
                    and Path(m['absolute_directory']).name == model_path.name]
        if downloaded['status'] != 'all-files-verified' or len(matching) != 1:
            raise ValueError('Missing verified pinned download provenance')
        for entry in matching[0]['files']:
            file = model_path / entry['relative_path']
            if file.stat().st_size != entry['size_bytes'] or scorer.sha256(file) != entry['sha256']:
                raise ValueError('Model file differs from verified download')
    data_hashes = {name: scorer.sha256(dataset / name) for name in ('manifest.json', 'corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')}
    manifest, queries, labels = scorer.load_labels(dataset, split)
    for name, metadata in manifest['files'].items():
        if data_hashes.get(name) != metadata['sha256']:
            raise ValueError('Canonical data checksum mismatch')
    docs = list(scorer.records(dataset / 'corpus.jsonl.gz'))
    ids = [scorer.identifier(row['id']) for row in docs]
    originals = [scorer.identifier(row['original_id']) for row in docs]
    if len(ids) != manifest['corpus_count'] or len(set(ids)) != len(ids) or len(set(originals)) != len(originals):
        raise ValueError('Corpus count/ID mismatch')
    if any(row.get('source') != manifest['source'] for row in docs):
        raise ValueError('Corpus source mismatch')
    texts = [document_text(row) for row in docs]
    if any(not row['text'].strip() for row in docs):
        raise ValueError('Empty corpus text')
    qids = list(queries)
    query_texts = [queries[qid]['text'] for qid in qids]
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}[config['dtype']]
    begin = time.monotonic()
    model = SentenceTransformer(str(model_path), device='cuda', trust_remote_code=False, local_files_only=True,
                                model_kwargs={'dtype': dtype})
    model.max_seq_length = max_length
    if model_key == 'qwen-embedding':
        model.tokenizer.padding_side = 'left'
    load_s = time.monotonic() - begin
    prompts = getattr(model, 'prompts', {})
    # Fail if saved presets disagree with the audited task prefixes.
    preset = {'granite': 'query', 'harrier': 'web_search_query', 'gemma': 'query', 'gemma2': 'query', 'e5': None, 'bge': None, 'qwen-embedding': 'query'}[model_key]
    if preset in prompts and prompts[preset] != config['query']:
        raise ValueError('Local model query prompt differs from audited configuration')
    model.encode([config['document'] + texts[0]], prompt='', batch_size=1, show_progress_bar=False)
    torch.cuda.reset_peak_memory_stats()
    doc_meta = encode(model, texts, config['document'], out / 'document-vectors.npy', config['dim'], batch, max_length)
    query_meta = encode(model, query_texts, config['query'], out / 'query-vectors.npy', config['dim'], batch, max_length)
    encoding_peak = torch.cuda.max_memory_allocated()
    del model, docs, texts, query_texts
    gc.collect()
    torch.cuda.empty_cache()
    document_vectors = np.load(out / 'document-vectors.npy', mmap_mode='r', allow_pickle=False)
    query_vectors = np.load(out / 'query-vectors.npy', mmap_mode='r', allow_pickle=False)
    matrix = torch.tensor(np.asarray(document_vectors), device='cuda', dtype=torch.float32)
    exclude = bool(manifest.get('mteb_reference', {}).get('ignore_identical_ids'))
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (out / 'run.trec').open('x') as stream, torch.inference_mode():
        for offset in range(0, len(qids), 32):
            qmatrix = torch.tensor(np.asarray(query_vectors[offset:offset + 32]), device='cuda', dtype=torch.float32)
            similarities = (qmatrix @ matrix.T).cpu().numpy()
            for qid, scores in zip(qids[offset:offset + 32], similarities):
                selected = ordered_top(scores, originals, queries[qid]['original_id'], top_k, exclude)
                for rank, index in enumerate(selected, 1):
                    stream.write(f'{qid} Q0 {ids[index]} {rank} {float(scores[index]):.10g} dense_{model_key}\n')
    torch.cuda.synchronize()
    search_s = time.monotonic() - begin
    search_peak = torch.cuda.max_memory_allocated()
    (out / 'document-ids.txt').write_text('\n'.join(ids) + '\n')
    (out / 'query-ids.txt').write_text('\n'.join(qids) + '\n')
    report = scorer.evaluate(dataset, split, out / 'run.trec', out / 'scores')
    if any(scorer.sha256(dataset / name) != digest for name, digest in data_hashes.items()):
        raise ValueError('Dataset changed during encoding')
    if any(scorer.sha256(model_path / name) != entry['sha256'] for name, entry in model_hashes.items()):
        raise ValueError('Model snapshot changed during run')
    summary = {'schema_version': 1, 'status': 'complete', 'model_key': model_key, 'model_repo': config['repo'],
               'model_revision': revision, 'model_files': model_hashes, 'download_manifest_sha256': download_manifest_hash,
               'source': manifest['source'], 'split': split,
               'corpus_count': len(ids), 'query_count': len(qids), 'dataset_hashes': data_hashes,
               'embedding_dim': config['dim'], 'compute_dtype': config['dtype'], 'stored_vector_dtype': 'float32',
               'query_prefix': config['query'], 'document_prefix': config['document'], 'max_length': max_length,
               'title_handling': 'prepend nonempty title + newline; EmbeddingGemma prefix title:none; RuBQ titles empty',
               'batch_size': batch, 'seed': 42, 'load_seconds': load_s, 'documents': doc_meta, 'queries': query_meta,
               'retrieval': {'method': 'exact exhaustive normalized dot product', 'score_dtype': 'float32', 'tf32': False,
                             'top_k': top_k, 'exclude_identical_original_ids': exclude, 'tie_break': 'corpus row order',
                             'seconds': search_s}, 'vram_allocated_peak_mib': {'encode': encoding_peak / 2**20, 'search': search_peak / 2**20},
               'wall_seconds': time.monotonic() - started, 'metrics': report['metrics'],
               'missing_run_queries': report['missing_run_queries'], 'run_sha256': report['run_sha256'],
               'runtime': {'torch': torch.__version__, 'transformers': transformers.__version__,
                           'sentence_transformers': sentence_transformers.__version__, 'numpy': np.__version__,
                           'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)},
               'code_sha256': scorer.sha256(Path(__file__)), 'scorer_sha256': scorer.sha256(Path(scorer.__file__)),
               'caveats': ['Common 512-token track, not each model maximum context.', 'Single run; timing not a controlled hardware benchmark.',
                           'Model-training overlap with evaluation data must be audited; no guaranteed unseen-data claim.',
                           'No official MTEB parity or significance claim.']}
    with (out / 'summary.json').open('x') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': 'complete', 'model': model_key, 'metrics': report['metrics'], 'wall_seconds': summary['wall_seconds']}), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--max-length', type=int, default=512)
    a = p.parse_args()
    run(a.dataset, a.split, a.model, a.model_path, a.revision, a.out, a.batch, a.max_length)
