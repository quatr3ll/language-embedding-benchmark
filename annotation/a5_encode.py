#!/usr/bin/env python3
"""A5 pool step 2: encode the canonical approved subset with one pinned model (offline GPU, documents only).

Same model configuration, prefixes, dtypes, 512-token common budget and snapshot
checks as eval/dense_qrels.py (imported, not changed). Documents are encoded in
character-length order for speed and stored in corpus row order.
Output directory must be new: document-vectors.npy (float32, unit norm),
document-ids.txt, summary.json. Queries are encoded later, in the pooling step.
Usage: python -I -B a5_encode.py --corpus DIR --model KEY --model-path SNAPSHOT --revision SHA --out NEW_DIR
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location('dense_qrels', Path(__file__).resolve().parent.parent / 'eval' / 'dense_qrels.py')
dense = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dense)  # also forces HF offline + weights-only loading
scorer = dense.scorer


def verify_download(model_key, model_path, revision):
    if model_key not in ('gemma2', 'e5', 'bge', 'qwen-embedding'):
        if model_path.name != revision:
            raise ValueError('Expected pinned Hugging Face cache snapshot path')
        return None
    manifest_path = model_path.parent / 'manifest.json'
    downloaded = json.loads(manifest_path.read_text())
    matching = [m for m in downloaded['models'] if m['repo'] == dense.MODELS[model_key]['repo'] and m['revision'] == revision
                and Path(m['absolute_directory']).name == model_path.name]
    if downloaded['status'] != 'all-files-verified' or len(matching) != 1:
        raise ValueError('Missing verified pinned download provenance')
    for entry in matching[0]['files']:
        file = model_path / entry['relative_path']
        if file.stat().st_size != entry['size_bytes'] or scorer.sha256(file) != entry['sha256']:
            raise ValueError('Model file differs from verified download')
    return scorer.sha256(manifest_path)


def encode_sorted(model, texts, prefix, destination, dimension, batch, max_length, group=40):
    import numpy as np
    import torch
    order = sorted(range(len(texts)), key=lambda i: (-len(texts[i]), i))
    matrix = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32, shape=(len(texts), dimension))
    truncated = token_total = 0
    torch.cuda.synchronize()
    started = time.monotonic()
    step = batch * group
    for offset in range(0, len(order), step):
        idx = order[offset:offset + step]
        chunk = [prefix + texts[i] for i in idx]
        lengths = [len(ids) for ids in model.tokenizer(chunk, truncation=False, padding=False)['input_ids']]
        truncated += sum(n > max_length for n in lengths)
        token_total += sum(min(n, max_length) for n in lengths)
        result = model.encode(chunk, batch_size=batch, prompt='', normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        matrix[np.asarray(idx)] = dense.normalize(result, dimension)
        print(json.dumps({'phase': 'encode', 'completed': offset + len(idx), 'total': len(texts),
                          'seconds': round(time.monotonic() - started, 1)}), flush=True)
    matrix.flush()
    torch.cuda.synchronize()
    return {'seconds': time.monotonic() - started, 'rows': len(texts), 'truncated_rows': truncated,
            'post_prefix_input_tokens_capped': token_total, 'vector_sha256': scorer.sha256(destination)}


def run(corpus, model_key, model_path, revision, out, batch=64, max_length=512):
    import numpy as np
    import torch
    import transformers
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    if out.exists() or out.is_symlink():
        raise ValueError('Output directory must be new')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    config = dense.MODELS[model_key]
    if revision != dense.REVISIONS[model_key]:
        raise ValueError('Model revision differs from pinned benchmark revision')
    model_hashes = dense.validate_snapshot(model_path, revision)
    download_manifest_hash = verify_download(model_key, model_path, revision)
    manifest = json.loads((corpus / 'manifest.json').read_text())
    corpus_hash = scorer.sha256(corpus / 'corpus.jsonl.gz')
    if corpus_hash != manifest['files']['corpus.jsonl.gz']['sha256']:
        raise ValueError('Corpus checksum mismatch')
    docs = list(scorer.records(corpus / 'corpus.jsonl.gz'))
    ids = [row['id'] for row in docs]
    if len(ids) != manifest['corpus_count'] or len(set(ids)) != len(ids):
        raise ValueError('Corpus count/ID mismatch')
    texts = [dense.document_text(row) for row in docs]
    del docs
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}[config['dtype']]
    model = SentenceTransformer(str(model_path), device='cuda', trust_remote_code=False, local_files_only=True,
                                model_kwargs={'dtype': dtype})
    model.max_seq_length = max_length
    if model_key == 'qwen-embedding':
        model.tokenizer.padding_side = 'left'
    prompts = getattr(model, 'prompts', {})
    preset = {'granite': 'query', 'harrier': 'web_search_query', 'gemma': 'query', 'gemma2': 'query', 'e5': None, 'bge': None, 'qwen-embedding': 'query'}[model_key]
    if preset in prompts and prompts[preset] != config['query']:
        raise ValueError('Local model query prompt differs from audited configuration')
    load_s = time.monotonic() - started
    torch.cuda.reset_peak_memory_stats()
    doc_meta = encode_sorted(model, texts, config['document'], out / 'document-vectors.npy', config['dim'], batch, max_length)
    peak = torch.cuda.max_memory_allocated()
    (out / 'document-ids.txt').write_text('\n'.join(ids) + '\n')
    if scorer.sha256(corpus / 'corpus.jsonl.gz') != corpus_hash:
        raise ValueError('Corpus changed during encoding')
    if any(scorer.sha256(model_path / name) != entry['sha256'] for name, entry in model_hashes.items()):
        raise ValueError('Model snapshot changed during run')
    summary = {'schema_version': 1, 'status': 'complete', 'model_key': model_key, 'model_repo': config['repo'],
               'model_revision': revision, 'model_files': model_hashes, 'download_manifest_sha256': download_manifest_hash,
               'corpus_source': manifest['source'], 'corpus_count': len(ids), 'corpus_sha256': corpus_hash,
               'embedding_dim': config['dim'], 'compute_dtype': config['dtype'], 'stored_vector_dtype': 'float32',
               'query_prefix': config['query'], 'document_prefix': config['document'], 'max_length': max_length,
               'title_handling': 'canonical title empty; chunk text starts with its "title > section" line',
               'batch_size': batch, 'encode_order': 'character length descending, stored in corpus row order',
               'seed': 42, 'load_seconds': load_s, 'documents': doc_meta, 'vram_allocated_peak_mib': peak / 2**20,
               'wall_seconds': time.monotonic() - started,
               'runtime': {'torch': torch.__version__, 'transformers': transformers.__version__,
                           'sentence_transformers': sentence_transformers.__version__, 'numpy': np.__version__,
                           'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)},
               'code_sha256': scorer.sha256(Path(__file__)), 'dense_qrels_sha256': scorer.sha256(Path(dense.__file__))}
    with (out / 'summary.json').open('x') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': 'complete', 'model': model_key, 'seconds': doc_meta['seconds'],
                      'truncated_rows': doc_meta['truncated_rows'], 'vram_peak_mib': round(peak / 2**20)}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--model', choices=dense.MODELS, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--max-length', type=int, default=512)
    a = p.parse_args()
    run(a.corpus, a.model, a.model_path, a.revision, a.out, a.batch, a.max_length)
