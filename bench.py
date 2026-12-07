#!/usr/bin/env python3
"""Run the benchmark on one embedding model.

    python bench.py --model BAAI/bge-m3 --preset bge

Downloads the data on the first run, then evaluates the model on the technical
track and Belebele. Add --full to include RuBQ, which nearly doubles the run time. Every option of eval/eval_model.py works here too.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
HF_DATASET = 'quatrell/language-embedding-benchmark'
TECH = ('tech-en', 'tech-mixed', 'tech-en-natural162', 'tech-mixed-natural162')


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
    command = [sys.executable, '-I', '-B', str(ROOT / f'dataset/import_{name}.py'),
               '--raw', str(raw), '--out', str(data / name)]
    if subprocess.run(command).returncode:
        sys.exit(f'Could not prepare {name}. If the download was cut off, delete {raw} and try again.')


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
            source, info = json.loads(parts['manifest.json'])['source'], index['sets'][name]
            lines = [json.dumps({'id': f'{source}:doc:{r["original_id"]}', 'original_id': r['original_id'], 'source': source,
                                 **{k: v for k, v in r.items() if k != 'original_id'}}, ensure_ascii=False)
                     for r in rows if r['lang'] in info['langs']]
            corpus = ('\n'.join(lines) + '\n').encode('utf-8')
            if hashlib.sha256(corpus).hexdigest() != info['corpus_sha256']:
                sys.exit(f'{name}: rebuilt corpus does not match the original')
            tmp = data / f'.{name}.tmp'
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            (tmp / 'corpus.jsonl.gz').write_bytes(gzip.compress(corpus, mtime=0))
            for part, blob in parts.items():
                (tmp / part).write_bytes(blob)
            tmp.rename(data / name)
    except OSError as error:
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--model', help='Hugging Face name or local folder')
    source.add_argument('--gguf', type=Path, help='GGUF file (also needs --llama-server)')
    p.add_argument('--name', help='name for the results (default: from the model)')
    p.add_argument('--data', type=Path, default=ROOT / 'data/bench', help='where to keep downloaded data and runs')
    p.add_argument('--tech', type=Path, help='local copy of the technical dataset instead of Hugging Face')
    p.add_argument('--full', action='store_true', help='also run RuBQ (Russian questions, Russian texts)')
    a, extra = p.parse_known_args()
    if any(x.split('=')[0] in ('--out', '--dataset', '--splits') for x in extra):
        p.error('bench.py picks the datasets itself; use eval/eval_model.py for --out, --dataset or --splits')

    ev = load_eval()
    name = ev.sanitize_tag(a.name or (a.gguf.stem if a.gguf else Path(a.model.rstrip('/')).name))
    out, result = a.data / 'runs' / name, ROOT / 'results/models' / f'{name}.json'
    for path in (out, result):
        if path.exists():
            p.error(f'{path} already exists: remove it or pick another --name')

    a.data.mkdir(parents=True, exist_ok=True)
    public_sets = ('belebele', 'rubq') if a.full else ('belebele',)
    for public in public_sets:
        import_public(public, a.data)
    prepare_tech(a.data, a.tech)

    args = ['--gguf', str(a.gguf)] if a.gguf else ['--model', a.model]
    for dataset in (*TECH, *public_sets):
        args += ['--dataset', str(a.data / dataset)]
    ev.main(args + ['--name', name, '--out', str(out), *extra])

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
