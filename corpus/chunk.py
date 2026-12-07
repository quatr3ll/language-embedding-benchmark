#!/usr/bin/env python3
"""Шаг 2: документы -> чанки заданного размера в токенах.

Режет по заголовкам markdown, внутри раздела набирает абзацы и блоки кода до лимита.
Каждый чанк начинается со строки «Заголовок страницы > Раздел > Подраздел», чтобы сохранить контекст.
Токены считаются токенизатором Gemma 3 (он общий у embeddinggemma, harrier и granite-311m).

Запуск: venv/bin/python chunk.py [размер=400]   -> ~/rag-corpus/chunks/chunks-<размер>.jsonl
"""
import json, os, re, sys
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 400
BASE = Path(os.environ.get("RAG_CORPUS_DIR", "data/rag-corpus"))
tok = Tokenizer.from_file(str(Path(__file__).parent / "gemma3-tokenizer.json"))
tok.no_truncation(); tok.no_padding()

def ntok(texts):
    return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)] if texts else []

HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
# Ограда блока кода, в том числе внутри определения (":   ```" у ArchWiki) и цитаты ("> ```"). Без этого открытие
# не замечалось, а закрытие — да, и строки кода вида "# pacman -U ..." становились заголовками (исправлено 2026-11-20).
FENCE = re.compile(r"^[\s:>]*(```|~~~)")
# Короткий вводный абзац, который нельзя оставлять последним в чанке: "> `uplinkCapacity`: number", "Run:".
LEAD = re.compile(r"^>?\s*`[^`\n]+`\s*:\s*[\w\[\]|. -]*$|:\s*$")

def is_lead(block, n):
    return n <= SIZE // 8 and "\n" not in block.strip() and bool(LEAD.search(block.strip()))

def sections(md):
    """-> [(путь заголовков, текст раздела)], заголовки внутри блоков кода не учитываются."""
    out, path, buf, fence = [], [], [], False
    for line in md.split("\n"):
        if FENCE.match(line):
            fence = not fence
        m = None if fence else HEAD.match(line)
        if m:
            if any(l.strip() for l in buf):
                out.append((list(path), "\n".join(buf).strip()))
            buf = []
            level = len(m.group(1))
            path = [p for p in path if p[0] < level] + [(level, m.group(2))]
        else:
            buf.append(line)
    if any(l.strip() for l in buf):
        out.append((list(path), "\n".join(buf).strip()))
    return out

def blocks(text):
    """Абзацы по пустым строкам; блок кода остаётся одним куском."""
    out, buf, fence = [], [], False
    for line in text.split("\n"):
        if FENCE.match(line):
            fence = not fence
        if not line.strip() and not fence:
            if buf: out.append("\n".join(buf)); buf = []
        else:
            buf.append(line)
    if buf: out.append("\n".join(buf))
    return out

def split_big(block, limit):
    """Блок больше лимита: режем по строкам, слишком длинную строку — по токенам."""
    parts, cur, cur_n = [], [], 0
    lines = block.split("\n")
    for line, n in zip(lines, ntok(lines)):
        if n > limit:
            if cur: parts.append("\n".join(cur)); cur, cur_n = [], 0
            ids = tok.encode(line, add_special_tokens=False).ids
            parts += [tok.decode(ids[i:i + limit]) for i in range(0, len(ids), limit)]
        elif cur_n + n + 1 > limit and cur:
            parts.append("\n".join(cur)); cur, cur_n = [line], n
        else:
            cur.append(line); cur_n += n + 1
    if cur: parts.append("\n".join(cur))
    return parts

def chunk_doc(doc):
    res = []
    for path, body in sections(doc["text"]):
        heads = [doc["title"]] + [h for _, h in path if h != doc["title"]]
        header = " > ".join(heads)
        limit = max(SIZE - ntok([header])[0] - 2, SIZE // 2)
        bl = blocks(body)
        pieces = []
        for b, n in zip(bl, ntok(bl)):
            pieces += split_big(b, limit) if n > limit else [b]
        cur, ncur, cur_n = [], [], 0
        packed = []
        for p, n in zip(pieces, ntok(pieces)):
            if cur and cur_n + n + 2 > limit:
                carry = []                       # вводный абзац уходит в следующий чанк вместе с тем, что он вводит
                if len(cur) > 1 and is_lead(cur[-1], ncur[-1]) and ncur[-1] + n + 4 <= limit:
                    carry = [(cur.pop(), ncur.pop())]
                packed.append("\n\n".join(cur))
                cur, ncur = [c for c, _ in carry], [k for _, k in carry]
                cur_n = sum(k + 2 for k in ncur)
            cur.append(p); ncur.append(n); cur_n += n + 2
        if cur: packed.append("\n\n".join(cur))
        for text in packed:
            res.append({"header": header, "section": " > ".join(heads[1:]), "body": text})
    # склеить соседние разделы, пока один из них мелкий, а вместе они влезают в лимит
    merged = []
    for c, n in zip(res, ntok([c["header"] + "\n\n" + c["body"] for c in res])):
        c["n"] = n
        prev = merged[-1] if merged else None
        if prev and min(prev["n"], n) < SIZE // 3 and prev["n"] + n + 8 <= SIZE:
            sub = c["section"].split(" > ")[-1] if c["section"] and c["section"] != prev["last_section"] else ""
            prev["body"] += "\n\n" + (f"## {sub}\n\n" if sub else "") + c["body"]
            prev["n"] += n + 8; prev["last_section"] = c["section"]
        else:
            c["last_section"] = c["section"]
            merged.append(c)
    return merged

out_path = BASE / "chunks" / f"chunks-{SIZE}.jsonl"
stats, sizes = Counter(), []
with open(out_path, "w") as out:
    for src in sorted((BASE / "docs").glob("*.jsonl")):
        for line in open(src):
            doc = json.loads(line)
            chunks = chunk_doc(doc)
            texts = [c["header"] + "\n\n" + c["body"] for c in chunks]
            for i, (c, text, n) in enumerate(zip(chunks, texts, ntok(texts))):
                out.write(json.dumps({"id": f"{doc['id']}#{i}", "doc_id": doc["id"], "source": doc["source"],
                                      "distro": doc["distro"], "lang": doc["lang"], "title": doc["title"],
                                      "section": c["section"], "url": doc["url"], "date": doc["date"],
                                      "tokens": n, "text": text}, ensure_ascii=False) + "\n")
                stats[f"{doc['source']}/{doc['lang']}"] += 1; sizes.append(n)
sizes.sort()
print(f"размер {SIZE}: {len(sizes)} чанков -> {out_path}")
for k, v in sorted(stats.items()): print(f"  {k}: {v}")
q = lambda p: sizes[int(len(sizes) * p)]
print(f"  токенов в чанке: медиана {q(.5)}, 10% {q(.1)}, 90% {q(.9)}, максимум {sizes[-1]}; больше лимита: {sum(s > SIZE for s in sizes)}")
