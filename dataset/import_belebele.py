#!/usr/bin/env python3
"""Import pinned MTEB BelebeleRetrieval pairs with an English corpus.

Builds three canonical datasets that share one English corpus and one set of
query IDs, so per-query scores are directly comparable across query languages:

  eng_Latn-rus_Cyrl  Russian questions -> English passages   (MTEB subset name)
  eng_Latn-slk_Latn  Slovak questions  -> English passages
  eng_Latn-eng_Latn  English questions -> English passages   (language baseline)

MTEB names a pair CORPUS-QUERIES: in ``BelebeleRetrieval.load_data`` the first
language is the corpus and the second the questions. "rus_Cyrl-eng_Latn" is the
opposite direction (English questions over Russian passages) and is not built.

Stdlib only. No model/API keys and no upstream loader execution.
Run with python -I outside raw-data folders. Existing outputs are never replaced.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

REPO = 'mteb/belebele'
REVISION = '979a211276faa22f671e69d096634193567cfd05'
SOURCE = 'belebele'
SPLIT = 'test'
CORPUS_LANG = 'eng_Latn'
QUERY_LANGS = ('rus_Cyrl', 'slk_Latn', 'eng_Latn')
ISO = {'eng_Latn': 'en', 'rus_Cyrl': 'ru', 'slk_Latn': 'sk'}
FILES = {
    'data/eng_Latn.jsonl': {'bytes': 836071, 'git_blob_sha1': 'a678517e601a401ba28a8c51287b7e186b161ef6',
                            'sha256': '15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31'},
    'data/rus_Cyrl.jsonl': {'bytes': 3574715, 'git_blob_sha1': '5a229a51a29e854e587b6cd98ca71c98f57fae62',
                            'sha256': 'e8b81853605b97e993af07a34ad2c0a48ccd8dab80956b0650a161e8fea00de5'},
    'data/slk_Latn.jsonl': {'bytes': 1086863, 'git_blob_sha1': 'c5fe0eeecf47571ae63634f7bdec13aa543fd670',
                            'sha256': '371a2bebe3eb0c6b7fc0736dc0733c47740df2c3be520845f6d664da7e19c971'},
}
NOTICES = {'README.md': 'upstream-README.md', 'data/README': 'upstream-data-README.txt'}
EXPECTED = {'corpus': 488, 'queries': 900, 'qrels': 900}
MTEB_COMMIT = 'ef22076a0ea84331ed1bc8ad64a23076decc1bfa'
MTEB_TASK_FILE = 'mteb/tasks/retrieval/multilingual/belebele_retrieval.py'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def verify_file(path, expected):
    size = path.stat().st_size
    if size != expected['bytes']: raise ValueError(f'{path.name}: upstream byte-size mismatch')
    h = hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    if h.hexdigest() != expected['git_blob_sha1']: raise ValueError(f'{path.name}: upstream Git blob hash mismatch')
    if sha256(path) != expected['sha256']: raise ValueError(f'{path.name}: upstream SHA-256 mismatch')


def fetch(url, path, limit):
    request = urllib.request.Request(url, headers={'User-Agent': 'retrieval-dataset-importer/1.0'})
    with urllib.request.urlopen(request, timeout=90) as response, path.open('xb') as target:
        remaining = limit
        while True:
            chunk = response.read(min(2**20, remaining + 1))
            if not chunk: break
            remaining -= len(chunk)
            if remaining < 0: raise ValueError(f'{path.name}: download exceeds expected size')
            target.write(chunk)


def download(raw):
    if raw.exists() or raw.is_symlink(): raise ValueError('Raw download directory must be new')
    raw.mkdir(parents=True, exist_ok=False)
    provenance = []
    for remote, expected in FILES.items():
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{remote}'
        path = raw / Path(remote).name
        fetch(url, path, expected['bytes'])
        verify_file(path, expected)
        provenance.append({'file': path.name, 'url': url, 'revision': REVISION, **expected})
        print('downloaded and verified', path.name, flush=True)
    # Cards are kept as notices; the upstream loader (unused/belebele.py) is never fetched.
    for remote, name in NOTICES.items():
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{remote}'
        fetch(url, raw / name, 2**20)
        provenance.append({'file': name, 'url': url, 'revision': REVISION,
                           'bytes': (raw / name).stat().st_size, 'sha256': sha256(raw / name)})
    (raw / 'download-manifest.json').write_text(json.dumps({'source': SOURCE, 'revision': REVISION,
                                                          'status': 'complete', 'files': provenance}, indent=2) + '\n')
    return provenance


def plain_id(value):
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError('Expected nonempty whitespace-free upstream link')
    return value


def text(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip(): raise ValueError('Expected nonempty string field ' + field)
    return value


def load_language(path, lang):
    """Return rows keyed by (link, question_number) in file order, validated."""
    rows, passages, questions = {}, {}, set()
    with path.open(encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            row = json.loads(line)
            if not isinstance(row, dict): raise ValueError(f'{path.name}:{number}: expected JSON object')
            if row.get('dialect') != lang: raise ValueError(f'{path.name}:{number}: dialect is not {lang}')
            link, qn = plain_id(row.get('link')), row.get('question_number')
            if type(qn) is not int or qn not in (1, 2): raise ValueError(f'{path.name}:{number}: bad question_number')
            if (link, qn) in rows: raise ValueError(f'{path.name}: duplicate question key')
            passage, question = text(row, 'flores_passage'), text(row, 'question')
            if passages.setdefault(link, passage) != passage:
                raise ValueError(f'{path.name}: one link has several passage texts')
            # MTEB merges questions with identical text into one query; reject instead of merging silently.
            if question in questions: raise ValueError(f'{path.name}: duplicate question text')
            questions.add(question)
            rows[(link, qn)] = {'passage': passage, 'question': question, 'mteb_order': len(rows)}
    if not rows: raise ValueError(f'{path.name}: empty file')
    return rows


def write_gzip(path, lines):
    with path.open('xb') as raw_file, gzip.GzipFile(fileobj=raw_file, mode='wb', mtime=0) as gz:
        for line in lines: gz.write((line + '\n').encode('utf-8'))


def convert(raw, out, provenance=None, verify=True):
    if out.exists() or out.is_symlink(): raise ValueError('Canonical output directory must be new')
    before = {name: sha256(raw / Path(name).name) for name in FILES}
    if verify:
        for name, expected in FILES.items(): verify_file(raw / Path(name).name, expected)
    data = {lang: load_language(raw / f'{lang}.jsonl', lang) for lang in QUERY_LANGS}
    english = data[CORPUS_LANG]
    for lang, rows in data.items():
        if set(rows) != set(english): raise ValueError(f'{lang}: question keys differ from English')
    # Same order and IDs as MTEB's English corpus: first appearance of each link in the English file.
    doc_index = {}
    for link, _ in english: doc_index.setdefault(link, len(doc_index))
    passage_of = {link: english[(link, qn)]['passage'] for (link, qn) in english}
    # Query IDs follow English file order and are shared by all languages.
    query_index = {key: i for i, key in enumerate(english)}
    out.mkdir(parents=True, exist_ok=False)
    corpus_lines = [json.dumps({'id': f'{SOURCE}:doc:{i}', 'original_id': link, 'mteb_id': f'C{i}',
                                'source': SOURCE, 'lang': ISO[CORPUS_LANG], 'flores_code': CORPUS_LANG,
                                'title': '', 'text': passage_of[link]}, ensure_ascii=False)
                    for link, i in doc_index.items()]
    pairs = {}
    for lang in QUERY_LANGS:
        pair = f'{CORPUS_LANG}-{lang}'
        target = out / pair; target.mkdir()
        write_gzip(target / 'corpus.jsonl.gz', corpus_lines)
        rows = data[lang]
        with (target / 'queries.jsonl').open('x', encoding='utf-8') as qf, (target / 'qrels.jsonl').open('x', encoding='utf-8') as rf:
            for key, i in query_index.items():
                link, qn = key
                qid = f'{SOURCE}:{SPLIT}:query:{i}'
                qf.write(json.dumps({'id': qid, 'original_id': f'{link}#q{qn}', 'mteb_id': f'Q{rows[key]["mteb_order"]}',
                                     'source': SOURCE, 'split': SPLIT, 'lang': ISO[lang], 'flores_code': lang,
                                     'text': rows[key]['question']}, ensure_ascii=False) + '\n')
                rf.write(json.dumps({'query_id': qid, 'corpus_id': f'{SOURCE}:doc:{doc_index[link]}', 'relevance': 1,
                                     'source': SOURCE, 'split': SPLIT,
                                     'annotation_origin': 'upstream_question_passage_link'}, ensure_ascii=False) + '\n')
        counts = (len(doc_index), len(query_index), len(query_index))
        if verify and counts != (EXPECTED['corpus'], EXPECTED['queries'], EXPECTED['qrels']):
            raise ValueError('Pinned upstream counts disagree with canonical output')
        manifest = {
            'schema_version': 1, 'status': 'complete', 'source': SOURCE, 'dataset_repo': REPO, 'revision': REVISION,
            'pair': pair, 'corpus_lang': CORPUS_LANG, 'query_lang': lang,
            'corpus_scope': 'original_full_corpus', 'corpus_count': counts[0],
            'queries_per_split': {SPLIT: counts[1]}, 'qrels_per_split': {SPLIT: counts[2]},
            'positive_qrels_per_split': {SPLIT: counts[2]}, 'missing_query_references': 0, 'missing_corpus_references': 0,
            'annotation_origin': 'upstream_question_passage_link',
            'annotation_caveat': 'The single positive is the passage each question was written for. Other passages '
                                 'were never judged; they are assumed non-relevant.',
            'shared_ids': 'Corpus rows and query IDs are identical in every pair of this import; query i is the same '
                          'parallel question in each language. Paired comparisons across query languages are valid.',
            'mteb_reference': {'commit': MTEB_COMMIT, 'task': 'BelebeleRetrieval', 'subset': pair,
                               'task_file': f'https://github.com/embeddings-benchmark/mteb/blob/{MTEB_COMMIT}/{MTEB_TASK_FILE}',
                               'main_score': 'ndcg_at_10', 'ignore_identical_ids': False},
            'parity_note': 'Same corpus order, texts, empty titles and qrels as MTEB. MTEB numbers queries by '
                           'the question-file order; `mteb_id` keeps that number. Scores do not depend on IDs.',
            'license': {'declared': 'CC-BY-SA-4.0',
                        'evidence': ['https://github.com/facebookresearch/belebele/blob/main/LICENSE_CC-BY-SA4.0',
                                     f'https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md'],
                        'caveat': 'Passages come from FLORES-200 (CC BY-SA 4.0); keep attribution and share-alike. '
                                  'Repository code license cannot relicense data.'},
            'upstream_identity': 'Data files are byte-identical (same Git blob hashes) to facebook/belebele '
                                 'revision 7899cdfa4e1e0d733fd77c848e2c273cb1d32be2, checked 2026-11-12.',
            'input_sha256': before, 'downloads': provenance or [], 'code_sha256': sha256(Path(__file__)),
            'files': {name: {'sha256': sha256(target / name), 'bytes': (target / name).stat().st_size}
                      for name in ('corpus.jsonl.gz', 'queries.jsonl', 'qrels.jsonl')}}
        with (target / 'manifest.json').open('x', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False); f.write('\n')
        pairs[pair] = {'corpus_count': counts[0], 'queries': counts[1], 'qrels': counts[2]}
    if before != {name: sha256(raw / Path(name).name) for name in FILES}:
        raise ValueError('Raw inputs changed during conversion')
    summary = {'schema_version': 1, 'status': 'complete', 'source': SOURCE, 'revision': REVISION, 'pairs': pairs}
    with (out / 'manifest.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2); f.write('\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw', type=Path, required=True, help='New download folder, or verified existing inputs with --convert-only')
    p.add_argument('--out', type=Path, required=True, help='New canonical output folder (one subfolder per pair)')
    p.add_argument('--convert-only', action='store_true', help='Read already downloaded files; no networking')
    a = p.parse_args()
    try:
        if a.out.exists() or a.out.is_symlink(): raise ValueError('Canonical output directory must be new')
        if a.convert_only:
            provenance = json.loads((a.raw / 'download-manifest.json').read_text())['files']
        else: provenance = download(a.raw)
        result = convert(a.raw, a.out, provenance)
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        print('Belebele import failed: ' + str(error), file=sys.stderr); return 1
    print(json.dumps(result))
    return 0


if __name__ == '__main__': raise SystemExit(main())
