#!/usr/bin/env python3
"""A5 step 6: machine translations of the accepted Russian questions into English and Slovak.

The translator never sees the documentation fragments: it gets only the question and its type, so it cannot pull
answer terms from the page. Slovak without diacritics is derived mechanically (NFD, combining marks dropped), as in
dataset/import_belebele_extra.py (decisions/2026-11-19-slovak-nodiac.md). Translations are machine-made and are
labelled so; nobody native has checked them.

Usage:
  python3 -I a5_translate.py RUN_DIR translate [--model gpt-6.2-sol] [--limit-batches N]   # -> translations.jsonl
  python3 -I a5_translate.py RUN_DIR build                                                   # -> questions-ml.jsonl
Inputs in RUN_DIR: accepted-qids.json, pool-20261122/pool.jsonl. Resumable; API errors are never written as results.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
import threading
import time
import unicodedata

sys.path.insert(0, str(Path(__file__).parent))
import a5_api as api  # noqa: E402

BATCH = 10
CAP_USD = 0.50
LOCK = threading.Lock()

PROMPT = """You translate user questions for a multilingual retrieval benchmark. Each question was typed by a
Russian-speaking Linux user into a search box or a chat assistant. Rewrite each one as a native speaker of the target
language would naturally type the SAME question. Translate into English ("en") and Slovak ("sk").

Rules:
- Keep the meaning, the level of detail and the register (informal stays informal, lowercase stays lowercase).
  Do not add facts, explanations, program names or terms that the Russian question does not contain, and drop none.
- Copy verbatim, character for character: commands, options and flags, file names and paths, code, key combinations,
  program and package names, version numbers, and any pasted error/log text (it is usually English already).
- Type "vague" means the user deliberately describes the problem in their own words without the proper technical
  term. Keep it that way: never replace a description with the technical term it hints at.
- UI elements quoted in «» are labels of a Russian-language desktop: write the label a user of that language would
  see if you are sure of it, otherwise translate it plainly. Use the quotes normal for the language.
- Slovak: natural, correct Slovak with diacritics. Not Czech.
- If something in a question is untranslatable or ambiguous, still translate it and add a short "note".

Return JSON only: {"items": [{"qid": "...", "en": "...", "sk": "...", "note": null}]}
with exactly one item per input question, in the same order.

Questions:
%(questions)s"""

# Identifiers that must survive translation unchanged: Latin tokens containing digits or code punctuation,
# `code`, and runs of Latin words with code characters. Plain Latin words (program names) are checked too.
TOKEN = re.compile(r'`[^`]+`|[A-Za-z0-9_./~:+-]*[A-Za-z0-9][A-Za-z0-9_./~:=+-]*')


def tokens(text):
    out = set()
    for t in TOKEN.findall(text):
        t = t.strip('`').rstrip('.:,-')
        if len(t) >= 2 and re.search(r'[A-Za-z]', t):
            out.add(t)
    return out


def strip_diacritics(value):
    decomposed = unicodedata.normalize('NFD', value)
    return unicodedata.normalize('NFC', ''.join(c for c in decomposed if unicodedata.category(c) != 'Mn'))


def questions(run):
    acc = set(json.loads((run / 'accepted-qids.json').read_text()))
    rows = [json.loads(l) for l in (run / 'pool-20261122/pool.jsonl').open(encoding='utf-8')]
    rows = sorted((r for r in rows if r['qid'] in acc), key=lambda r: r['qid'])
    if len(rows) != len(acc):
        raise SystemExit(f'{len(acc) - len(rows)} accepted questions missing from the pool')
    return rows


def cmd_translate(run, model, limit):
    for v in ('ALL_PROXY', 'all_proxy'):
        os.environ.pop(v, None)
    key = os.environ.get('APILSIN_KEY') or (Path.home() / '.config/apilsin/key.txt').read_text().strip()
    rows = questions(run)
    batches = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    out = run / 'translations.jsonl'
    done = {json.loads(l)['key'] for l in out.open()} if out.exists() else set()
    spent = sum(json.loads(l)['cost_usd'] for l in out.open()) if out.exists() else 0.0
    todo = [(f'{b[0]["qid"]}-{b[-1]["qid"]}', b) for b in batches]
    todo = [t for t in todo if t[0] not in done][:limit]
    logf = (run / 'translate.log').open('a', encoding='utf-8')

    def log(msg):
        line = time.strftime('%H:%M:%S ') + msg
        with LOCK:
            print(line, flush=True); logf.write(line + '\n'); logf.flush()

    log(f'translate {model}: {len(todo)} batches to do, {len(done)} done, spent ${spent:.4f}')

    def one(t):
        nonlocal spent
        k, batch = t
        with LOCK:
            if spent > CAP_USD:
                log(f'{k} skipped: cap ${CAP_USD} reached'); return
        text = '\n'.join(json.dumps({'qid': r['qid'], 'type': r['type'], 'ru': r['question']}, ensure_ascii=False)
                         for r in batch)
        prompt = PROMPT % {'questions': text}
        for attempt in range(4):
            res = api.with_retries(key, model, prompt, k, log)
            if res is None:
                return
            parsed, raw, usage, served, sec = res
            c = api.cost(model, usage)
            with LOCK:
                spent += c
            items = parsed.get('items') if isinstance(parsed, dict) else None
            ok = (isinstance(items, list) and [i.get('qid') for i in items] == [r['qid'] for r in batch]
                  and all(isinstance(i.get(f), str) and i[f].strip() for i in items for f in ('en', 'sk')))
            if ok:
                row = {'key': k, 'model': model, 'served_model': served, 'seconds': round(sec, 1),
                       'usage': usage, 'cost_usd': c, 'items': items}
                with LOCK:
                    with out.open('a', encoding='utf-8') as f:
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                log(f'{k} ok ${c:.4f}')
                return
            log(f'{k} malformed answer (attempt {attempt + 1}), retry')
        log(f'{k} SKIPPED: malformed after retries (not recorded)')

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, todo))
    log(f'done, spent ${spent:.4f}')


def cmd_build(run):
    rows = {r['qid']: r for r in questions(run)}
    got, model = {}, set()
    for line in (run / 'translations.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        model.add(row['served_model'] or row['model'])
        for i in row['items']:
            got[i['qid']] = i
    missing = sorted(set(rows) - set(got))
    if missing:
        raise SystemExit(f'{len(missing)} questions not translated yet: {missing[:5]}')
    origin = 'machine_translation:' + ','.join(sorted(model))
    problems, out = [], run / 'questions-ml.jsonl'
    with out.open('w', encoding='utf-8') as f:
        for qid, r in rows.items():
            t = got[qid]
            for lang in ('en', 'sk'):
                lost = sorted(tok for tok in tokens(r['question']) if tok not in t[lang])
                if lost:
                    problems.append({'qid': qid, 'lang': lang, 'lost_tokens': lost, 'ru': r['question'], lang: t[lang]})
            f.write(json.dumps({'qid': qid, 'type': r['type'], 'source_chunk': r['source_chunk'],
                                'ru': r['question'], 'en': t['en'], 'sk': t['sk'], 'sk_nodiac': strip_diacritics(t['sk']),
                                'note': t.get('note'), 'origin': {'ru': 'llm_draft:gpt-6.2-sol+user_sample_review',
                                                                  'en': origin, 'sk': origin, 'sk_nodiac': 'strip_diacritics(sk)'}},
                               ensure_ascii=False) + '\n')
    (run / 'translation-check.json').write_text(json.dumps(problems, ensure_ascii=False, indent=1) + '\n')
    cost = sum(json.loads(l)['cost_usd'] for l in (run / 'translations.jsonl').open())
    print(f'{len(rows)} questions -> {out.name}; identifier check: {len(problems)} flagged -> translation-check.json; '
          f'cost ${cost:.4f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('cmd', choices=['translate', 'build'])
    ap.add_argument('--model', default='gpt-6.2-sol')
    ap.add_argument('--limit-batches', type=int)
    a = ap.parse_args()
    cmd_translate(a.run, a.model, a.limit_batches) if a.cmd == 'translate' else cmd_build(a.run)


if __name__ == '__main__':
    main()
