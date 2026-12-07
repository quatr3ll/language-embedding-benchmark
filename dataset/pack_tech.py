#!/usr/bin/env python3
"""Pack the technical track for Hugging Face: one corpus file per source, plus questions and grades.

bench.py downloads this package and rebuilds the canonical datasets from it.
"""
import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

SETS = {
    'tech-en': 'tech-en-20261205',
    'tech-mixed': 'tech-mixed-20261205',
    'tech-en-natural162': 'tech-en-20261206-natural162',
    'tech-mixed-natural162': 'tech-mixed-20261206-natural162',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True, help='folder with the canonical tech-* datasets')
    p.add_argument('--out', type=Path, required=True, help='new package folder')
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    shutil.copytree(here / 'hf', a.out)  # dataset card, sources, licenses
    shutil.copyfile(here.parent / 'LICENSE-DATA', a.out / 'LICENSE-DATA')
    (a.out / 'corpus').mkdir()

    order, by_source = [], {}
    with gzip.open(a.data / SETS['tech-mixed'] / 'corpus.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            source = row['original_id'].split('/')[0]
            if source not in by_source:
                order.append(source)
                by_source[source] = []
            # id and source depend on the set; bench.py fills them in again
            by_source[source].append(json.dumps({k: v for k, v in row.items() if k not in ('id', 'source')}, ensure_ascii=False))
    files = []
    for source in order:
        name = f'corpus/{source}.jsonl.gz'
        with gzip.GzipFile(a.out / name, 'wb', mtime=0) as f:
            f.write(('\n'.join(by_source[source]) + '\n').encode())
        files.append(name)

    sets = {}
    for name, folder in SETS.items():
        src = a.data / folder
        manifest = json.loads((src / 'manifest.json').read_text(encoding='utf-8'))
        with gzip.open(src / 'corpus.jsonl.gz', 'rb') as f:
            corpus_sha = hashlib.sha256(f.read()).hexdigest()
        sets[name] = {'langs': sorted(manifest['corpus_by_lang']), 'corpus_sha256': corpus_sha}
        (a.out / name).mkdir()
        # corpus hash is for our .gz and changes when rebuilt; the text hash in index.json is checked instead
        manifest['files'].pop('corpus.jsonl.gz')
        manifest['license_note'] = 'Each documentation source keeps its own license.'
        manifest.pop('note_20261206', None)
        (a.out / name / 'manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for part in ('queries.jsonl', 'qrels.jsonl'):
            (a.out / name / part).write_bytes((src / part).read_bytes())
        files += [f'{name}/{part}' for part in ('manifest.json', 'queries.jsonl', 'qrels.jsonl')]

    index = {'sources': order, 'sets': sets,
             'files': {n: hashlib.sha256((a.out / n).read_bytes()).hexdigest() for n in files}}
    (a.out / 'index.json').write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    print(f'{len(files) + 1} data files, {sum((a.out / n).stat().st_size for n in files) / 1e6:.0f} MB')


if __name__ == '__main__':
    main()
