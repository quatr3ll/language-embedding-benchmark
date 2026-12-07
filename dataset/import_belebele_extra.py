#!/usr/bin/env python3
"""Diagnostic Belebele pairs for the Slovak-penalty question (A6 follow-up, 2026-11-19).

Same pinned revision and the same corpus/query IDs as ``import_belebele.py``, so every
pair here is paired-comparable with the main import (query i = the same parallel question,
doc i = the same FLORES passage). Pairs:

  eng_Latn-ces_Latn         Czech questions          -> English passages
  eng_Latn-ukr_Cyrl         Ukrainian questions      -> English passages
  eng_Latn-slk_Latn_nodiac  Slovak, diacritics removed (NFD, combining marks dropped) -> English
  slk_Latn-slk_Latn         Slovak questions         -> Slovak passages (monolingual)
  rus_Cyrl-rus_Cyrl         Russian questions        -> Russian passages (monolingual control)

Diagnostic only, not part of the v1 track. Stdlib only; run with python -I.
Existing outputs are never replaced.
"""
import argparse
import json
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_belebele as base  # noqa: E402

LANG_FILES = {
    # Git blob SHA-1 and size from the HF API at base.REVISION (2026-11-19); SHA-256 recorded after download.
    'ces_Latn': {'bytes': 1146387, 'git_blob_sha1': 'c1c71ac2bddf7ef9642183000ad545b6fef0d10e'},
    'ukr_Cyrl': {'bytes': 3352860, 'git_blob_sha1': '433f600247d7c2c73d6b6eb357480379cb322bd0'},
}
BASE_LANGS = {'eng_Latn': 'data/eng_Latn.jsonl', 'rus_Cyrl': 'data/rus_Cyrl.jsonl', 'slk_Latn': 'data/slk_Latn.jsonl'}
ISO = {'eng_Latn': 'en', 'rus_Cyrl': 'ru', 'slk_Latn': 'sk', 'ces_Latn': 'cs', 'ukr_Cyrl': 'uk'}
# pair name -> (corpus language, query language, query transform)
PAIRS = {
    'eng_Latn-ces_Latn': ('eng_Latn', 'ces_Latn', None),
    'eng_Latn-ukr_Cyrl': ('eng_Latn', 'ukr_Cyrl', None),
    'eng_Latn-slk_Latn_nodiac': ('eng_Latn', 'slk_Latn', 'strip_diacritics'),
    'slk_Latn-slk_Latn': ('slk_Latn', 'slk_Latn', None),
    'rus_Cyrl-rus_Cyrl': ('rus_Cyrl', 'rus_Cyrl', None),
}


def strip_diacritics(value):
    decomposed = unicodedata.normalize('NFD', value)
    return unicodedata.normalize('NFC', ''.join(c for c in decomposed if unicodedata.category(c) != 'Mn'))


def verify_blob(path, expected):
    import hashlib
    size = path.stat().st_size
    if size != expected['bytes']: raise ValueError(f'{path.name}: byte-size mismatch')
    h = hashlib.sha1(f'blob {size}\0'.encode())
    h.update(path.read_bytes())
    if h.hexdigest() != expected['git_blob_sha1']: raise ValueError(f'{path.name}: Git blob hash mismatch')


def download(raw):
    if raw.exists() or raw.is_symlink(): raise ValueError('Raw download directory must be new')
    raw.mkdir(parents=True)
    provenance = []
    for lang, expected in LANG_FILES.items():
        url = f'https://huggingface.co/datasets/{base.REPO}/resolve/{base.REVISION}/data/{lang}.jsonl'
        path = raw / f'{lang}.jsonl'
        base.fetch(url, path, expected['bytes'])
        verify_blob(path, expected)
        provenance.append({'file': path.name, 'url': url, 'revision': base.REVISION, **expected,
                           'sha256': base.sha256(path)})
        print('downloaded and verified', path.name, flush=True)
    (raw / 'download-manifest.json').write_text(json.dumps({'source': base.SOURCE, 'revision': base.REVISION,
                                                          'status': 'complete', 'files': provenance}, indent=2) + '\n')
    return provenance


def convert(base_raw, extra_raw, out, provenance):
    if out.exists() or out.is_symlink(): raise ValueError('Output directory must be new')
    for name, expected in base.FILES.items(): base.verify_file(base_raw / Path(name).name, expected)
    for lang, expected in LANG_FILES.items(): verify_blob(extra_raw / f'{lang}.jsonl', expected)
    paths = {lang: base_raw / Path(p).name for lang, p in BASE_LANGS.items()}
    paths.update({lang: extra_raw / f'{lang}.jsonl' for lang in LANG_FILES})
    data = {lang: base.load_language(path, lang) for lang, path in paths.items()}
    english = data['eng_Latn']
    for lang, rows in data.items():
        if set(rows) != set(english): raise ValueError(f'{lang}: question keys differ from English')
    # IDs exactly as in import_belebele.py: docs by first link appearance, queries by English file order.
    doc_index = {}
    for link, _ in english: doc_index.setdefault(link, len(doc_index))
    query_index = {key: i for i, key in enumerate(english)}
    out.mkdir(parents=True)
    pairs = {}
    for pair, (corpus_lang, query_lang, transform) in PAIRS.items():
        target = out / pair; target.mkdir()
        passage_of = {link: data[corpus_lang][(link, qn)]['passage'] for (link, qn) in english}
        base.write_gzip(target / 'corpus.jsonl.gz', [
            json.dumps({'id': f'{base.SOURCE}:doc:{i}', 'original_id': link, 'mteb_id': f'C{i}', 'source': base.SOURCE,
                        'lang': ISO[corpus_lang], 'flores_code': corpus_lang, 'title': '', 'text': passage_of[link]},
                       ensure_ascii=False) for link, i in doc_index.items()])
        seen, changed = set(), 0
        with (target / 'queries.jsonl').open('x', encoding='utf-8') as qf, \
                (target / 'qrels.jsonl').open('x', encoding='utf-8') as rf:
            for key, i in query_index.items():
                link, qn = key
                question = data[query_lang][key]['question']
                if transform == 'strip_diacritics':
                    stripped = strip_diacritics(question); changed += stripped != question; question = stripped
                if question in seen: raise ValueError(f'{pair}: duplicate question text after transform')
                seen.add(question)
                qid = f'{base.SOURCE}:{base.SPLIT}:query:{i}'
                qf.write(json.dumps({'id': qid, 'original_id': f'{link}#q{qn}', 'source': base.SOURCE,
                                     'split': base.SPLIT, 'lang': ISO[query_lang], 'flores_code': query_lang,
                                     'transform': transform, 'text': question}, ensure_ascii=False) + '\n')
                rf.write(json.dumps({'query_id': qid, 'corpus_id': f'{base.SOURCE}:doc:{doc_index[link]}',
                                     'relevance': 1, 'source': base.SOURCE, 'split': base.SPLIT,
                                     'annotation_origin': 'upstream_question_passage_link'}) + '\n')
        counts = (len(doc_index), len(query_index))
        if counts != (base.EXPECTED['corpus'], base.EXPECTED['queries']): raise ValueError(f'{pair}: count mismatch')
        manifest = {
            'schema_version': 1, 'status': 'complete', 'purpose': 'diagnostic (Slovak penalty), not v1 track',
            'source': base.SOURCE, 'dataset_repo': base.REPO, 'revision': base.REVISION, 'pair': pair,
            'corpus_lang': corpus_lang, 'query_lang': query_lang, 'query_transform': transform,
            'queries_changed_by_transform': changed if transform else 0,
            'corpus_scope': 'original_full_corpus', 'corpus_count': counts[0],
            'queries_per_split': {base.SPLIT: counts[1]}, 'qrels_per_split': {base.SPLIT: counts[1]},
            'positive_qrels_per_split': {base.SPLIT: counts[1]},
            'missing_query_references': 0, 'missing_corpus_references': 0,
            'annotation_origin': 'upstream_question_passage_link',
            'shared_ids': 'Corpus and query IDs identical to import_belebele.py output; paired comparisons valid.',
            'not_mteb': 'MTEB has no slk-slk/rus-rus monolingual subsets in this form and no diacritics-stripped '
                        'variant; these are our constructions.',
            'license': {'declared': 'CC-BY-SA-4.0', 'caveat': 'FLORES-200 passages; attribution and share-alike.'},
            'downloads': provenance, 'code_sha256': base.sha256(Path(__file__)),
            'files': {name: {'sha256': base.sha256(target / name), 'bytes': (target / name).stat().st_size}
                      for name in ('corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')}}
        with (target / 'manifest.json').open('x', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False); f.write('\n')
        pairs[pair] = {'corpus': counts[0], 'queries': counts[1], 'transform_changed': manifest['queries_changed_by_transform']}
    with (out / 'manifest.json').open('x', encoding='utf-8') as f:
        json.dump({'schema_version': 1, 'status': 'complete', 'revision': base.REVISION, 'pairs': pairs}, f, indent=2)
        f.write('\n')
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base-raw', type=Path, required=True, help='Verified raw folder of import_belebele.py')
    p.add_argument('--raw', type=Path, required=True, help='New folder for the extra downloads (or existing with --convert-only)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--convert-only', action='store_true')
    a = p.parse_args()
    try:
        provenance = (json.loads((a.raw / 'download-manifest.json').read_text())['files'] if a.convert_only
                      else download(a.raw))
        print(json.dumps(convert(a.base_raw, a.raw, a.out, provenance)))
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        print('Belebele extra import failed: ' + str(error), file=sys.stderr); return 1
    return 0


if __name__ == '__main__': raise SystemExit(main())
