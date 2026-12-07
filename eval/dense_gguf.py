#!/usr/bin/env python3
"""Full-corpus dense retrieval with GGUF embedding models served by llama-server.

Same corpora, prefixes, 512-token budget, ranking and scorer as dense_qrels.py;
only the encoder differs. Starts a private llama-server on 127.0.0.1, never
touches other services and downloads nothing. Search is exact float32 NumPy.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request


def sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dense = sibling('dense_qrels')
scorer = dense.scorer
QUERY = dense.MODELS['gemma2']['query']
DOCUMENT = dense.MODELS['gemma2']['document']
REPO = 'unsloth/embeddinggemma-2-GGUF'
REVISION = '031f0d4b35536f69ab3509d4893c923264fcf253'
FILES = {'gemma2-bf16': 'embeddinggemma-2-BF16.gguf', 'gemma2-f16': 'embeddinggemma-2-F16.gguf',
         'gemma2-q8': 'embeddinggemma-2-Q8_0.gguf', 'gemma2-q6': 'embeddinggemma-2-UD-Q6_K_XL.gguf',
         'gemma2-q5': 'embeddinggemma-2-UD-Q5_K_XL.gguf', 'gemma2-q4': 'embeddinggemma-2-UD-Q4_K_XL.gguf'}
DIM = 768
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def verify(model_file):
    """Check the file against the verified download manifest one level up."""
    manifest = json.loads((model_file.parent.parent / 'manifest.json').read_text())
    for model in manifest['models']:
        if model['repo'] == REPO and model['revision'] == REVISION and manifest['status'] == 'all-files-verified':
            for entry in model['files']:
                if entry['relative_path'] == model_file.name:
                    if model_file.stat().st_size != entry['size_bytes'] or scorer.sha256(model_file) != entry['sha256']:
                        raise ValueError('Model file differs from verified download')
                    return entry['sha256']
    raise ValueError('Model file missing from verified download manifest')


def post(base, route, body):
    request = urllib.request.Request(base + route, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with OPENER.open(request, timeout=600) as response:
        return json.load(response)


def truncate(tokens, max_length):
    """Right truncation that keeps the final EOS, as the Hugging Face tokenizer does."""
    return tokens if len(tokens) <= max_length else tokens[:max_length - 1] + tokens[-1:]


def start_server(binary, model_file, log, gpu_layers, batch, threads):
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    command = [str(binary), '--model', str(model_file), '--embeddings', '--host', '127.0.0.1', '--port', str(port),
               '--parallel', str(batch), '--ctx-size', str(batch * 1024), '--batch-size', '8192', '--ubatch-size', '2048',
               '--n-gpu-layers', str(gpu_layers)]
    if gpu_layers == 0:
        command += ['--device', 'none']
    if threads:
        command += ['--threads', str(threads)]
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    base = f'http://127.0.0.1:{port}'
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError('llama-server exited during load; see server.log')
        try:
            with OPENER.open(base + '/health', timeout=5):
                return process, base, command
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    process.kill()
    raise RuntimeError('llama-server did not become healthy')


def tokenize(base, text, max_length):
    tokens = post(base, '/tokenize', {'content': text, 'add_special': True, 'parse_special': False})['tokens']
    if len(tokens) < 3:
        raise ValueError('Unexpected tokenization')
    return truncate(tokens, max_length), len(tokens)


def embed(base, token_lists):
    import numpy as np
    rows = sorted(post(base, '/v1/embeddings', {'input': token_lists})['data'], key=lambda r: r['index'])
    if len(rows) != len(token_lists):
        raise ValueError('Embedding count mismatch')
    return dense.normalize(np.asarray([r['embedding'] for r in rows], dtype=np.float32), DIM)


def encode(base, texts, prefix, destination, batch, max_length):
    import numpy as np
    matrix = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32, shape=(len(texts), DIM))
    truncated = total = 0
    started = time.monotonic()
    for offset in range(0, len(texts), batch):
        prepared = [tokenize(base, prefix + t, max_length) for t in texts[offset:offset + batch]]
        truncated += sum(n > max_length for _, n in prepared)
        total += sum(len(t) for t, _ in prepared)
        matrix[offset:offset + len(prepared)] = embed(base, [t for t, _ in prepared])
        if offset == 0 or (offset // batch) % 50 == 0:
            print(json.dumps({'phase': 'encode', 'file': destination.name, 'completed': offset + len(prepared), 'total': len(texts)}), flush=True)
    matrix.flush()
    return {'seconds': time.monotonic() - started, 'rows': len(texts), 'truncated_rows': truncated,
            'post_prefix_input_tokens_capped': total, 'vector_sha256': scorer.sha256(destination)}


def run(dataset, split, model_key, model_file, binary, out, batch=32, max_length=512, top_k=100, gpu_layers=99, threads=0):
    import numpy as np
    if out.exists() or out.is_symlink():
        raise ValueError('Output directory must be new')
    if batch < 1 or not 1 <= max_length <= 512 or top_k < 100:
        raise ValueError('Positive batch, common max_length <=512 and top_k >=100 required')
    if model_file.name != FILES[model_key]:
        raise ValueError('Model file name differs from the selected key')
    model_hash = verify(model_file)
    data_hashes = {name: scorer.sha256(dataset / name) for name in ('manifest.json', 'corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')}
    manifest, queries, _ = scorer.load_labels(dataset, split)
    for name, metadata in manifest['files'].items():
        if data_hashes.get(name) != metadata['sha256']:
            raise ValueError('Canonical data checksum mismatch')
    docs = list(scorer.records(dataset / 'corpus.jsonl.gz'))
    ids = [scorer.identifier(row['id']) for row in docs]
    originals = [scorer.identifier(row['original_id']) for row in docs]
    if len(ids) != manifest['corpus_count'] or len(set(ids)) != len(ids) or len(set(originals)) != len(originals):
        raise ValueError('Corpus count/ID mismatch')
    texts = [dense.document_text(row) for row in docs]
    qids = list(queries)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    with (out / 'server.log').open('x') as log:
        process, base, command = start_server(binary, model_file, log, gpu_layers, batch, threads)
        try:
            doc_meta = encode(base, texts, DOCUMENT, out / 'document-vectors.npy', batch, max_length)
            query_meta = encode(base, [queries[q]['text'] for q in qids], QUERY, out / 'query-vectors.npy', batch, max_length)
        finally:
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
    document_vectors = np.load(out / 'document-vectors.npy', allow_pickle=False)
    query_vectors = np.load(out / 'query-vectors.npy', allow_pickle=False)
    exclude = bool(manifest.get('mteb_reference', {}).get('ignore_identical_ids'))
    with (out / 'run.trec').open('x') as stream:
        for offset in range(0, len(qids), 32):
            similarities = query_vectors[offset:offset + 32] @ document_vectors.T
            for qid, scores in zip(qids[offset:offset + 32], similarities):
                selected = dense.ordered_top(scores, originals, queries[qid]['original_id'], top_k, exclude)
                for rank, index in enumerate(selected, 1):
                    stream.write(f'{qid} Q0 {ids[index]} {rank} {float(scores[index]):.10g} gguf_{model_key}\n')
    (out / 'document-ids.txt').write_text('\n'.join(ids) + '\n')
    (out / 'query-ids.txt').write_text('\n'.join(qids) + '\n')
    report = scorer.evaluate(dataset, split, out / 'run.trec', out / 'scores')
    version = subprocess.run([str(binary), '--version'], capture_output=True, text=True)
    summary = {'schema_version': 1, 'status': 'complete', 'model_key': model_key, 'model_repo': REPO,
               'model_revision': REVISION, 'model_file': model_file.name, 'model_sha256': model_hash,
               'source': manifest['source'], 'split': split, 'corpus_count': len(ids), 'query_count': len(qids),
               'dataset_hashes': data_hashes, 'embedding_dim': DIM, 'stored_vector_dtype': 'float32',
               'query_prefix': QUERY, 'document_prefix': DOCUMENT, 'max_length': max_length, 'batch_size': batch,
               'gpu_layers': gpu_layers, 'server_command': command[1:], 'llama_version': (version.stdout + version.stderr).strip(),
               'documents': doc_meta, 'queries': query_meta, 'wall_seconds': time.monotonic() - started,
               'metrics': report['metrics'], 'missing_run_queries': report['missing_run_queries'], 'run_sha256': report['run_sha256'],
               'code_sha256': scorer.sha256(Path(__file__)), 'scorer_sha256': scorer.sha256(Path(scorer.__file__))}
    with (out / 'summary.json').open('x') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': 'complete', 'model': model_key, 'metrics': report['metrics'], 'wall_seconds': summary['wall_seconds']}), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--model', choices=FILES, required=True)
    p.add_argument('--model-file', type=Path, required=True)
    p.add_argument('--llama-server', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--gpu-layers', type=int, default=99)
    p.add_argument('--threads', type=int, default=0)
    a = p.parse_args()
    run(a.dataset, a.split, a.model, a.model_file, a.llama_server, a.out, a.batch, a.max_length,
        gpu_layers=a.gpu_layers, threads=a.threads)
