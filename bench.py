#!/usr/bin/env python3
"""Run the benchmark on one embedding model.

    python bench.py --prepare-only
    python bench.py --model BAAI/bge-m3 --preset bge

Downloads the data on the first run, then evaluates the model on the technical
track and Belebele. Add --full to include RuBQ, which nearly doubles the run time.
Use --offline to require prepared datasets and a local or cached model.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
HF_DATASET = 'quatrell/language-embedding-benchmark'
TECH = ('tech-en', 'tech-mixed', 'tech-en-natural162', 'tech-mixed-natural162')
BELEBELE_PAIRS = ('eng_Latn-eng_Latn', 'eng_Latn-rus_Cyrl', 'eng_Latn-slk_Latn')


def load_eval():
    spec = importlib.util.spec_from_file_location('eval_model', ROOT / 'eval/eval_model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def import_public(name, data):
    if (data / name).exists():
        return
    print(f'Preparing {name}...', flush=True)
    raw = data / f'{name}-raw'
    with tempfile.TemporaryDirectory(dir=data, prefix=f'.{name}-') as staging:
        tmp = Path(staging) / name
        inputs = raw if raw.exists() else Path(staging) / 'raw'
        command = [sys.executable, '-I', '-B', str(ROOT / f'dataset/import_{name}.py'),
                   '--raw', str(inputs), '--out', str(tmp)]
        if inputs == raw:
            command.append('--convert-only')
        if subprocess.run(command).returncode:
            sys.exit(f'Could not prepare {name}. Check {raw} or retry with a fresh --data directory.')
        if inputs != raw:
            inputs.rename(raw)
        tmp.rename(data / name)


def fetch(name, base, local):
    """Return the package file as bytes, from a local folder or Hugging Face."""
    if local:
        return (local / name).read_bytes()
    with urllib.request.urlopen(f'{base}/{name}', timeout=60) as response:
        return response.read()


def prepare_tech(data, local):
    if all((data / name).exists() for name in TECH):
        return
    print('Preparing the technical track...', flush=True)
    base = f'https://huggingface.co/datasets/{HF_DATASET}/resolve/main'
    try:
        index = json.loads(fetch('index.json', base, local))

        def checked(name):
            blob = fetch(name, base, local)
            if hashlib.sha256(blob).hexdigest() != index['files'][name]:
                sys.exit(f'{name} is damaged, try again')
            return blob

        rows = []
        for source in index['sources']:
            text = gzip.decompress(checked(f'corpus/{source}.jsonl.gz')).decode('utf-8')
            rows += [json.loads(line) for line in text.split('\n') if line]
        for name in TECH:
            if (data / name).exists():
                continue
            parts = {p: checked(f'{name}/{p}') for p in ('manifest.json', 'queries.jsonl', 'qrels.jsonl')}
            manifest = json.loads(parts['manifest.json'])
            source, info = manifest['source'], index['sets'][name]
            lines = [json.dumps({'id': f'{source}:doc:{r["original_id"]}', 'original_id': r['original_id'], 'source': source,
                                 **{k: v for k, v in r.items() if k != 'original_id'}}, ensure_ascii=False)
                     for r in rows if r['lang'] in info['langs']]
            corpus = ('\n'.join(lines) + '\n').encode('utf-8')
            if hashlib.sha256(corpus).hexdigest() != info['corpus_sha256']:
                sys.exit(f'{name}: rebuilt corpus does not match the original')
            with tempfile.TemporaryDirectory(dir=data, prefix=f'.{name}-') as staging:
                tmp = Path(staging)
                compressed = gzip.compress(corpus, mtime=0)
                (tmp / 'corpus.jsonl.gz').write_bytes(compressed)
                manifest['files']['corpus.jsonl.gz'] = {
                    'sha256': hashlib.sha256(compressed).hexdigest(), 'bytes': len(compressed)}
                parts['manifest.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
                for part, blob in parts.items():
                    (tmp / part).write_bytes(blob)
                tmp.rename(data / name)
    except (OSError, EOFError, ValueError, KeyError) as error:
        sys.exit(f'Could not get the technical track: {error}')


def unjudged(out, data):
    """Top-10 technical results nobody has graded yet. They count as misses until graded."""
    missing = []
    for name in TECH:
        graded = set()
        with (data / name / 'qrels.jsonl').open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                graded.add((row['query_id'], row['corpus_id']))
        for run in sorted((out / 'runs' / name).glob('*/run.trec')):
            with run.open(encoding='utf-8') as f:
                for line in f:
                    query, _, doc, rank, *_ = line.split()
                    if int(rank) <= 10 and (query, doc) not in graded:
                        missing.append([name, query, doc])
    return missing


def dataset_paths(data, full):
    paths = [data / name for name in TECH]
    paths.extend(data / 'belebele' / pair for pair in BELEBELE_PAIRS)
    if full:
        paths.append(data / 'rubq')
    return paths


def prepare_data(ev, data, full, local, offline):
    if not offline:
        data.mkdir(parents=True, exist_ok=True)
        import_public('belebele', data)
        if full:
            import_public('rubq', data)
        prepare_tech(data, local)

    # A partial Belebele import can contain valid pairs and silently skip the rest.
    try:
        root = data / 'belebele'
        summary = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        if summary.get('status') != 'complete' or set(summary.get('pairs', {})) != set(BELEBELE_PAIRS):
            raise ValueError(f'Incomplete Belebele import in {root}')
        datasets = dataset_paths(data, full)
        for path in datasets:
            manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
            ev.verify_dataset_hashes(path, manifest)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        flag = ' --full' if full else ''
        sys.exit(f'Dataset check failed: {error}\nRun python3 bench.py --prepare-only{flag} '
                 'online. Use a fresh --data directory if the cache is damaged.')
    return datasets


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--prepare-only', action='store_true', help='prepare and verify datasets without a model')
    source.add_argument('--model', help='Hugging Face name or local folder')
    source.add_argument('--gguf', type=Path, help='GGUF file (also needs --llama-server)')
    p.add_argument('--name', help='name for the results (default: from the model)')
    p.add_argument('--data', type=Path, default=ROOT / 'data/bench', help='where to keep downloaded data and runs')
    p.add_argument('--tech', type=Path, help='local copy of the technical dataset instead of Hugging Face')
    p.add_argument('--full', action='store_true', help='also run RuBQ (Russian questions, Russian texts)')
    p.add_argument('--offline', action='store_true', help='require prepared datasets and local model files')
    a, extra = p.parse_known_args(argv)
    if a.offline and a.tech:
        p.error('--offline uses prepared data only; run --prepare-only --tech PATH first')
    if any(x.split('=')[0] in ('--out', '--dataset', '--splits') for x in extra):
        p.error('bench.py picks the datasets itself; use eval/eval_model.py for --out, --dataset or --splits')

    ev = load_eval()
    if a.prepare_only:
        if extra or a.name:
            p.error('--prepare-only does not accept model options or --name')
        datasets = prepare_data(ev, a.data, a.full, a.tech, a.offline)
        print(f'Checked {len(datasets)} datasets in {a.data}')
        return

    name = ev.sanitize_tag(a.name or (a.gguf.stem if a.gguf else Path(a.model.rstrip('/')).name))
    out, result = a.data / 'runs' / name, ROOT / 'results/models' / f'{name}.json'
    for path in (out, result):
        if path.exists():
            p.error(f'{path} already exists: remove it or pick another --name')

    args = ['--gguf', str(a.gguf)] if a.gguf else ['--model', a.model]
    for dataset in dataset_paths(a.data, a.full):
        args += ['--dataset', str(dataset)]
    if a.offline:
        args.append('--offline')
    options = ev.parse_args(args + ['--name', name, '--out', str(out), *extra])
    prepare_data(ev, a.data, a.full, a.tech, a.offline)
    ev.run(options)

    summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    encoder = summary['encoder']
    missing = unjudged(out, a.data)
    model = Path(a.model).name if a.model and os.path.exists(a.model) else a.model or a.gguf.name
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps({
        'name': name, 'model': model, 'backend': encoder['backend'],
        'dtype': encoder.get('dtype'), 'max_length': encoder['max_length'],
        'query_prefix': summary['query_prefix'], 'document_prefix': summary['document_prefix'],
        'runs': [{k: r[k] for k in ('dataset', 'split', 'queries', 'metrics')} for r in summary['runs']],
        'unjudged_top10': missing,
    }, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'Full report: {out / "report.md"}\nFor a pull request: {result}')
    if missing:
        print(f'{len(missing)} technical results are not graded yet and count as misses, '
              'so the real score may be higher.')


if __name__ == '__main__':
    main()
