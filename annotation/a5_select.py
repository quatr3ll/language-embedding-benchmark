#!/usr/bin/env python3
"""A5 step 1: pick fragments for question drafting from the approved corpus subset (offline, deterministic).

Rules (decisions/2026-11-12-corpus-licenses.md, 2026-11-20-a4-annotation-design.md):
- only English chunks of the approved subset; one chunk per document;
- ~1/4 of fragments from Ubuntu Desktop sources, the rest spread by sqrt(source size), at least 2 per source;
- drop junk: short, mostly code/table/links, starts mid-sentence, ends with a lead-in line;
- two question types per fragment, assigned from global quotas.
Usage: python3 -I a5_select.py CHUNKS_JSONL OUT_JSON [N_FRAGMENTS=100] [SEED=20261120]
"""
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

APPROVED = ["docker", "python-3.14", "python-3.15", "llama-cpp", "opencode", "gitea", "prometheus", "prometheus-docs",
            "hyprland", "uptime-kuma", "nginx-proxy-manager", "archwiki", "grafana", "xray", "systemd-news", "acme-sh",
            "fish", "gnome-help", "ubuntu-docs", "ubuntu-desktop", "tldr"]
UBUNTU = {"gnome-help": 12, "ubuntu-desktop": 6, "tldr": 5, "ubuntu-docs": 2}       # 25 of 100
WEIGHT = {"archwiki": 1.5, "python-3.14": .5, "python-3.15": .5}      # Linux user benchmark: less Python, more ArchWiki
UBUNTU_MAN = Path(os.environ.get("RAG_CORPUS_DIR", "data/rag-corpus")) / "raw/man-ubuntu"                 # tldr: only commands with a man page on Ubuntu
NOT_TARGET = re.compile(r"previous-versions|/CONTRIBUTING|screenshots|introduction/media|/dbus/|"
                        r"archwiki/en/(General_guidelines|Arch_IRC_channels|Code_of_conduct|ArchWiki|Arch_terminology)")
QUOTA = {"howto": .30, "error": .20, "option": .15, "concept": .15, "vague": .20}


def body(text):
    return text.split("\n\n", 1)[1] if "\n\n" in text else ""


UBUNTU_CMDS = {p.name.split(".")[0] for p in UBUNTU_MAN.glob("*.txt")}


def junk(c):
    """Return a reason string if the chunk is unsuitable as a question target, else ''."""
    d = c["doc_id"]
    if c["source"].startswith("python") and ("/whatsnew/changelog" in d or "/whatsnew/2." in d):
        return "old release notes"
    if c["source"] == "python-3.15" and not d.endswith("/whatsnew/3.15"):
        return "python-3.15 outside what's new in 3.15"
    if NOT_TARGET.search(d):
        return "meta/reference page"
    if c["source"] == "tldr" and d.rsplit("/", 1)[-1] not in UBUNTU_CMDS:
        return "tldr command not on Ubuntu"
    if c["tokens"] < 180:
        return "short"
    b = body(c["text"]).strip()
    prose, other, fence = [], 0, False
    for line in b.split("\n"):
        s = line.strip()
        if re.match(r"^[\s:>]*(```|~~~)", line):
            fence = not fence; other += 1; continue
        if fence or s.startswith("|") or re.fullmatch(r"[-*]?\s*\[[^\]]*\]\([^)]*\)\s*", s or "x"):
            other += 1; continue
        if s:
            prose.append(s)
    if len(prose) < other or sum(len(re.findall(r"[A-Za-z]", s)) for s in prose) < 400:
        return "mostly code/table/links"
    if re.match(r"[a-z]", b):
        return "starts mid-sentence"
    last = [l for l in b.split("\n") if l.strip()][-1].strip()
    if last.endswith(":"):
        return "ends with lead-in"
    return ""


def main():
    src, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 20261120)
    by_src, reasons, sizes = defaultdict(list), Counter(), Counter()
    for line in open(src):
        c = json.loads(line)
        if c["source"] not in APPROVED or c["lang"] != "en":
            continue
        sizes[c["source"]] += 1
        r = junk(c)
        if r:
            reasons[r] += 1; continue
        by_src[c["source"]].append(c)
    # quotas: Ubuntu fixed (scaled), the rest by sqrt(size), min 2
    k = n / 100
    want = {s: round(q * k) for s, q in UBUNTU.items()}
    rest = [s for s in APPROVED if s not in UBUNTU and by_src[s]]
    left = n - sum(want.values())
    w = {s: math.sqrt(sizes[s]) * WEIGHT.get(s, 1) for s in rest}
    for s in rest:
        want[s] = max(2, round(left * w[s] / sum(w.values())))
    while sum(want.values()) > n:                       # trim the largest to hit n exactly
        want[max(rest, key=lambda s: want[s])] -= 1
    avail = {s: len({c["doc_id"] for c in by_src[s]}) for s in want}   # one chunk per document
    want = {s: min(m, avail[s]) for s, m in want.items()}
    while sum(want.values()) < n:
        want[max((s for s in rest if want[s] < avail[s]), key=lambda s: w[s] / want[s])] += 1
    picked = []
    for s, m in want.items():
        pool = by_src[s][:]
        rng.shuffle(pool)
        docs = set()
        for c in pool:
            if c["doc_id"] in docs:
                continue
            docs.add(c["doc_id"]); picked.append(c)
            if len(docs) == m:
                break
        if len(docs) < m:
            print(f"warning: {s}: only {len(docs)} of {m}", file=sys.stderr)
    # types: global quotas over 2 slots per fragment; greedy so no fragment gets the same type twice
    left = Counter({t: round(q * 2 * len(picked)) for t, q in QUOTA.items()})
    left["howto"] += 2 * len(picked) - sum(left.values())
    order = list(range(len(picked))); rng.shuffle(order)       # random order, else the first sources get only howto
    pairs = {}
    for i in order:
        pair = []
        for _ in range(2):
            opts = [t for t in left if left[t] > 0 and t not in pair]
            top = max(left[t] for t in opts)
            pair.append(rng.choice([t for t in opts if left[t] == top])); left[pair[-1]] -= 1
        pairs[i] = pair
    slots = [t for i in range(len(picked)) for t in pairs[i]]
    rows = [{"id": c["id"], "doc_id": c["doc_id"], "source": c["source"], "title": c["title"], "section": c["section"],
             "url": c["url"], "tokens": c["tokens"], "types": slots[2 * i:2 * i + 2], "text": c["text"]}
            for i, c in enumerate(picked)]
    json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
    print("dropped as junk:", dict(reasons))
    print("per source:", dict(Counter(r["source"] for r in rows)))
    print("types:", dict(Counter(t for r in rows for t in r["types"])))


if __name__ == "__main__":
    main()
