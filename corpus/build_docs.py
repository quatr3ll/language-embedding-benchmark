#!/usr/bin/env python3
"""Шаг 1: исходники из ~/rag-corpus/raw -> единый формат ~/rag-corpus/docs/<источник>.jsonl.

Одна строка = один документ:
  id, source, distro, lang, title, url, date (ГГГГ-ММ-ДД последнего изменения), license, text (markdown)

Запуск: venv/bin/python build_docs.py [archwiki hyprland docker]   (без аргументов — все)
"""
import json, os, re, subprocess, sys
from collections import Counter
from datetime import datetime
from pathlib import Path

_CORPUS = Path(os.environ.get("RAG_CORPUS_DIR", "data/rag-corpus"))
RAW = _CORPUS / "raw"
OUT = _CORPUS / "docs"
OUT.mkdir(parents=True, exist_ok=True)


def clean_md(text):
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def write(name, docs):
    n = chars = 0
    with open(OUT / f"{name}.jsonl", "w") as f:
        for d in docs:
            if len(d["text"]) < 200:      # заглушки и пустые страницы
                continue
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1; chars += len(d["text"])
    print(f"{name}: {n} документов, {chars/1e6:.1f} млн символов")


# ---------- Arch Wiki (пакет arch-wiki-docs, HTML) ----------
SKIP_NS = ("Category:", "Special:", "ArchWiki:", "Help:", "Talk:", "User:", "File:", "Template:", "ArchWiki talk:")

LANG_SUFFIX = re.compile(r"\s\(([^()]*[^\x00-\x7f][^()]*|Deutsch|Dansk|Esperanto|Suomi|Hrvatski|Magyar|Bahasa Indonesia|Italiano|Nederlands|Polski|Svenska|Bosanski)\)$")

def archwiki():
    from bs4 import BeautifulSoup
    from markdownify import markdownify
    root = RAW / "archwiki/usr/share/doc/arch-wiki/html"
    for lang in ("en", "ru"):
        for path in sorted((root / lang).glob("*.html")):
            html = path.read_text(errors="replace")
            soup = BeautifulSoup(html, "lxml")
            title = (soup.title.string or "").removesuffix(" - ArchWiki").strip()
            if not title or title.startswith(SKIP_NS):
                continue
            m = LANG_SUFFIX.search(title)
            if m and (lang == "en" or m.group(1) != "Русский"):   # в папке en лежат и переводы на прочие языки
                continue
            if m:
                title = title[:m.start()].strip()
            body = soup.select_one("div.mw-parser-output")
            if body is None:
                continue
            for sel in (".archwiki-template-meta-related-articles", ".mw-editsection", "#toc", ".toc", ".noprint",
                        ".catlinks", "style", "script", ".mw-empty-elt", ".vector-toc"):
                for el in body.select(sel):
                    el.decompose()
            md = markdownify(str(body), heading_style="ATX", bullets="-", strip=["a", "img"])
            m = re.search(r'Retrieved from "<a[^>]*href="([^"]+)"', html)
            url = re.sub(r"&amp;oldid=\d+", "", m.group(1)).replace("index.php?title=", "title/") if m else ""
            m = re.search(r"last edited on (\d+ \w+ \d{4})", html)
            date = datetime.strptime(m.group(1), "%d %B %Y").date().isoformat() if m else ""
            yield {"id": f"archwiki/{lang}/{path.stem}", "source": "archwiki", "distro": "arch", "lang": lang,
                   "title": title, "url": url, "date": date, "license": "GFDL-1.3-or-later", "text": clean_md(md)}


# ---------- общее для репозиториев с markdown (Hugo) ----------
def git_dates(repo, sub):
    """Дата последнего коммита для каждого файла (один проход по истории)."""
    out = subprocess.run(["git", "-C", str(repo), "log", "--format=@%cI", "--name-only", "--", sub],
                         capture_output=True, text=True).stdout
    dates, cur = {}, ""
    for line in out.splitlines():
        if line.startswith("@"):
            cur = line[1:11]
        elif line and line not in dates:
            dates[line] = cur
    return dates

FM = re.compile(r"\A(---|\+\+\+)\n(.*?)\n\1\n", re.S)

def hugo_page(raw):
    """Отделяет шапку (front matter), достаёт заголовок, убирает шорткоды Hugo."""
    title = ""
    m = FM.match(raw)
    if m:
        t = re.search(r"^title\s*[:=]\s*(.+)$", m.group(2), re.M)
        if t:
            title = t.group(1).strip().strip("\"'")
        raw = raw[m.end():]
    raw = re.sub(r"\{\{[<%]\s*/?\s*[^>%]*?[>%]\}\}", "", raw)          # {{< callout >}} ... {{< /callout >}}
    raw = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    return title, raw

def detect_license(repo):
    for f in list(repo.glob("LICENSE*")) + list(repo.glob("COPYING*")):
        head = f.read_text(errors="replace")[:1500]
        for key, spdx in (("Apache License", "Apache-2.0"), ("MIT License", "MIT"), ("AFFERO", "AGPL-3.0"),
                          ("Attribution-ShareAlike 4.0", "CC-BY-SA-4.0"), ("BSD 3-Clause", "BSD-3-Clause"),
                          ("GNU GENERAL PUBLIC LICENSE", "GPL"), ("Mozilla Public", "MPL-2.0")):
            if key.lower() in head.lower():
                return spdx
    return "не определена (см. репозиторий)"

def md_repo(name, repo, sub, distro, base_url="", license=None, skip=(), lang="en", lang_dirs=None, exts=(".md", ".mdx")):
    """Репозиторий с документацией в markdown/mdx. lang_dirs: {'ru': 'ru'} — подпапки переводов, которые берём;
    остальные подпапки-языки перечисляются в skip."""
    repo = RAW / repo
    license = license or detect_license(repo)
    dates = git_dates(repo, sub or ".")
    root = repo / sub if sub else repo
    for path in sorted(p for p in root.rglob("*") if p.suffix in exts and ".git" not in p.parts):
        rel = path.relative_to(repo).as_posix()
        inner = path.relative_to(root).as_posix()
        if any(inner.startswith(s) for s in skip):
            continue
        doc_lang = lang
        for code, d in (lang_dirs or {}).items():
            if inner.startswith(d + "/"):
                doc_lang = code
        title, md = hugo_page(path.read_text(errors="replace"))
        md = re.sub(r"^import .*? from .*?$", "", md, flags=re.M)                   # импорты MDX
        md = re.sub(r"^\(([\w-]+)\)=\s*$", "", md, flags=re.M)                      # метки MyST
        md = re.sub(r"```\{(\w+)\}", "```", md)                                     # директивы MyST -> обычный блок
        md = re.sub(r"\{(?:term|manpage|ref|doc|kbd)\}`([^`<]+?)(?:\s*<[^>]*>)?`", r"\1", md)
        md = re.sub(r"</?[A-Z][A-Za-z]*(?:\s[^>]*)?/?>", "", md)                    # компоненты JSX
        slug = re.sub(r"\.(md|mdx)$", "", inner).removesuffix("_index").removesuffix("/index").rstrip("/")
        if slug == "index":
            slug = ""
        if not title:
            h = re.search(r"^#\s+(.+)$", md, re.M)
            title = h.group(1).strip() if h else slug.split("/")[-1].replace("-", " ")
        yield {"id": f"{name}/{slug or 'index'}", "source": name, "distro": distro, "lang": doc_lang, "title": title,
               "url": f"{base_url}/{slug}" if base_url else "", "date": dates.get(rel, ""),
               "license": license, "text": clean_md(md)}


# ---------- текст с подчёркнутыми заголовками (документация Python, rst у fish) ----------
UNDER = {"*": 1, "=": 2, "-": 3, "^": 4, '"': 5, "~": 5, "#": 1}

def underline_to_md(text):
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if lines[i].strip() and len(nxt) >= 3 and nxt[0] in UNDER and set(nxt) == {nxt[0]} and len(nxt) >= len(lines[i].rstrip()) - 1 \
                and not lines[i].startswith((" ", "*", "=", "-")):
            out.append("#" * UNDER[nxt[0]] + " " + lines[i].strip()); i += 2
        elif len(lines[i]) >= 3 and lines[i][0] in UNDER and set(lines[i]) == {lines[i][0]} and lines[i][0] in "*=#":
            i += 1                                                  # верхняя линия заголовка
        else:
            out.append(lines[i]); i += 1
    return "\n".join(out)

def text_tree(name, root, distro, license, base_url, date, ext=".txt", skip=(), url_ext=".html"):
    root = RAW / root
    dates = git_dates(root.parents[len(root.relative_to(RAW).parts) - 2], root.relative_to(RAW).parts[-1]) if date == "git" else {}
    for path in sorted(root.rglob(f"*{ext}")):
        inner = path.relative_to(root).as_posix()
        if any(s in inner for s in skip):
            continue
        md = underline_to_md(path.read_text(errors="replace"))
        md = re.sub(r"^\.\. (?:_[^:]*:|highlight::|default-domain::|program::|module::).*$", "", md, flags=re.M)
        h = re.search(r"^#\s+(.+)$", md, re.M)
        slug = inner.removesuffix(ext)
        d = date if date != "git" else next((v for k, v in dates.items() if k.endswith(inner)), "")
        yield {"id": f"{name}/{slug}", "source": name, "distro": distro, "lang": "en",
               "title": h.group(1).strip() if h else slug, "url": f"{base_url}/{slug}{url_ext}", "date": d,
               "license": license, "text": clean_md(md)}


# ---------- systemd NEWS: один документ на выпуск ----------
def systemd_news():
    text = (RAW / "systemd-news/NEWS").read_text(errors="replace")
    parts = re.split(r"^CHANGES WITH (\S+)(?: in spe)?:\s*$", text, flags=re.M)
    for ver, body in zip(parts[1::2], parts[2::2]):
        body = "\n".join(l[8:] if l.startswith("        ") else l for l in body.split("\n"))
        body = re.sub(r"^(\S[^\n]{3,80}):\s*$", r"## \1", body, flags=re.M)
        m = re.search(r"(?:—|--|–)\s*[^,\n]+,\s*(\d{4})[-/](\d{2})[-/](\d{2})", body)
        yield {"id": f"systemd-news/{ver}", "source": "systemd-news", "distro": "any", "lang": "en",
               "title": f"systemd {ver} release notes (NEWS)", "url": "https://github.com/systemd/systemd/blob/main/NEWS",
               "date": "-".join(m.groups()) if m else "", "license": "LGPL-2.1-or-later", "text": clean_md(body)}


# ---------- man-страницы (отрисованные в текст заранее, см. render_man.sh) ----------
def man_pages(name, distro):
    root = RAW / name
    if not root.exists():
        return
    for path in sorted(root.glob("*.txt")):
        text = path.read_text(errors="replace")
        text = re.sub(r"^([A-ZА-Я][A-ZА-Я0-9 ,/&()-]{2,60})$", r"## \1", text, flags=re.M)          # NAME, OPTIONS ...
        ind = [len(l) - len(l.lstrip(" ")) for l in text.split("\n") if l.startswith(" ") and l.strip()]
        k = min(ind) if ind else 0                                   # у Arch отступ 7 пробелов, у Ubuntu 5
        text = "\n".join(l[k:] if l.startswith(" " * k) else l for l in text.split("\n"))
        page, sec = path.stem.rsplit(".", 1)
        yield {"id": f"{name}/{path.stem}", "source": name, "distro": distro, "lang": "en",
               "title": f"{page}({sec}) man page", "url": f"man:{page}({sec})", "date": "",
               "license": "разные (лицензия пакета)", "text": clean_md(text)}


# ---------- Mallard XML (GNOME Help, ubuntu-docs) ----------
import xml.etree.ElementTree as ET

# Условные блоки (if:test) раскрываются так, как их показывает Ubuntu Desktop: GNOME, не Classic, не телефон.
UBUNTU_TOKENS = {"platform:ubuntu", "platform:gnome", "target:desktop", "action:install"}
MAL_SKIP = {"info", "comment", "media", "links", "include", "figure", "thumb", "rules"}
MAL_CODE = {"code", "cmd", "sys", "file", "input", "output", "screen"}
MAL_WS = re.compile(r"\s+")

def local(el):
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""

def if_true(test):
    tok = lambda t: (t.lstrip("!") in UBUNTU_TOKENS) != t.startswith("!")
    return any(all(tok(t) for t in alt.split()) for alt in test.split(","))

def mal_visible(el):
    test = next((v for k, v in el.attrib.items() if k.endswith("}test") or k == "test" and local(el) in ("if", "when")), None)
    return test is None or if_true(test)

def mal_children(el):
    """Дочерние элементы с раскрытыми if:choose / if:if."""
    for ch in el:
        name = local(ch)
        if name == "choose":
            pick = next((w for w in ch if local(w) == "when" and if_true(w.get("test", ""))), None)
            pick = pick if pick is not None else next((w for w in ch if local(w) == "else"), None)
            if pick is not None:
                yield from mal_children(pick)
        elif name == "if":
            if if_true(ch.get("test", "")):
                yield from mal_children(ch)
        elif mal_visible(ch):
            yield ch

def mal_inline(el):
    name = local(el)
    if name in MAL_SKIP:
        return ""
    if name == "guiseq":
        return " ▸ ".join(mal_inline(c) for c in mal_children(el) if local(c) == "gui") or (el.text or "")
    if name == "keyseq":
        return "+".join(mal_inline(c) for c in mal_children(el) if local(c) == "key") or (el.text or "")
    s = (el.text or "") + "".join(mal_inline(c) + (c.tail or "") for c in mal_children(el))
    if name in MAL_CODE and s.strip():
        return f"`{s.strip()}`"
    return s

def msgid(el):
    """Ключ сообщения, как его пишет itstool: содержимое элемента с разметкой, пробелы схлопнуты."""
    def ser(e):
        attrs = "".join(f' {k.rsplit("}", 1)[-1]}="{v}"' for k, v in e.attrib.items())
        inner = (e.text or "") + "".join(ser(c) + (c.tail or "") for c in e)
        return f"<{local(e)}{attrs}/>" if not inner else f"<{local(e)}{attrs}>{inner}</{local(e)}>"
    inner = (el.text or "") + "".join(ser(c) + (c.tail or "") for c in el)
    return MAL_WS.sub(" ", inner).strip()

MAL_NS = ('xmlns="http://projectmallard.org/1.0/" xmlns:if="http://projectmallard.org/if/1.0/" '
          'xmlns:ui="http://projectmallard.org/ui/1.0/" xmlns:its="http://www.w3.org/2005/11/its"')

def mal_text(el, tr, stat):
    """Текст элемента; при словаре перевода tr — переведённый текст (stat считает попадания)."""
    if tr is not None:
        key = msgid(el)
        if key:
            stat["all"] += 1
            if tr.get(key):
                try:
                    el = ET.fromstring(f"<{local(el)} {MAL_NS}>{tr[key]}</{local(el)}>"); stat["hit"] += 1
                except ET.ParseError:
                    pass
    s = mal_inline(el)
    return s.strip("\n") if local(el) in ("screen", "code") else MAL_WS.sub(" ", s).strip()

def mal_blocks(el, depth, tr, stat):
    out = []
    for ch in mal_children(el):
        name = local(ch)
        if name in MAL_SKIP or name in ("desc", "subtitle", "title") and local(el) in ("figure", "info"):
            continue
        if name == "title":
            out.append("#" * depth + " " + mal_text(ch, tr, stat))
        elif name == "section":
            out += mal_blocks(ch, depth + 1, tr, stat)
        elif name in ("screen", "code"):
            out.append("```\n" + mal_text(ch, tr, stat) + "\n```")
        elif name in ("list", "steps", "terms"):
            for i, item in enumerate(c for c in mal_children(ch) if local(c) == "item"):
                mark = f"{i + 1}. " if name == "steps" else "- "
                parts = []
                for sub in mal_children(item):
                    if local(sub) == "title":
                        parts.append("**" + mal_text(sub, tr, stat) + "**")
                    else:
                        parts += mal_blocks_one(sub, depth, tr, stat)
                if parts:
                    out.append(mark + "\n  ".join(parts))
        elif name == "table":
            for tr_el in ch.iter():
                if local(tr_el) == "tr":
                    cells = [" ".join(mal_blocks(td, depth, tr, stat)) for td in tr_el if local(td) in ("td", "th")]
                    out.append("| " + " | ".join(cells) + " |")
        elif name in ("note", "example", "div", "synopsis", "item", "td", "th", "when", "else", "listing", "quote"):
            out += mal_blocks(ch, depth, tr, stat)
        else:
            t = mal_text(ch, tr, stat)
            if t:
                out.append(t)
    return out

def mal_blocks_one(el, depth, tr, stat):
    """Один элемент внутри пункта списка: абзац — как текст, блок — через mal_blocks."""
    wrap = ET.Element("wrap"); wrap.append(el)
    return mal_blocks(wrap, depth, tr, stat)

def read_po(path):
    """Минимальный разбор .po: msgid -> msgstr (без fuzzy и пустых)."""
    tr, cur, key, fuzzy = {}, {}, None, False
    def flush():
        if "msgid" in cur and cur.get("msgstr") and not fuzzy:
            tr[MAL_WS.sub(" ", cur["msgid"]).strip()] = cur["msgstr"]
    for line in path.read_text(errors="replace").split("\n") + [""]:
        if not line.strip():
            flush(); cur, key, fuzzy = {}, None, False
        elif line.startswith("#,") and "fuzzy" in line:
            fuzzy = True
        elif line.startswith(("msgid ", "msgstr ")):
            key, rest = line.split(" ", 1); cur[key] = json.loads(rest)
        elif line.startswith('"') and key:
            cur[key] += json.loads(line)
    return tr

def mallard(name, pages, lang, base_url, license, tr=None, stat=None):
    stat = stat if stat is not None else Counter()
    for path in pages:
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as e:
            print(f"  {name}: пропуск {path.name}: {e}", file=sys.stderr); continue
        if root.get("style", "").startswith("hidden"):
            continue
        dates = [r.get("date", "")[:10] for r in root.iter() if local(r) == "revision" and r.get("date")]
        page = Counter()
        lines = mal_blocks(root, 1, tr, page)
        stat.update(page)
        if tr is not None and page["hit"] < page["all"]:     # перевод неполный: страница вышла бы смешанной
            stat["skipped_pages"] += 1; continue
        title = lines[0][2:] if lines and lines[0].startswith("# ") else path.stem
        yield {"id": f"{name}/{lang}/{path.stem}", "source": name, "distro": "ubuntu", "lang": lang, "title": title,
               "url": f"{base_url}/{path.stem}.html" + (f".{lang}" if lang != "en" else ""), "date": max(dates, default=""),
               "license": license, "text": clean_md("\n\n".join(lines))}

GNOME_HELP = RAW / "gnome-user-docs/gnome-user-docs-50.0/gnome-help"
UBUNTU_HELP = RAW / "ubuntu-docs/ubuntu-docs-26.04.1/ubuntu-help"
UBUNTU_FORKED = {"about-this-guide", "get-involved", "index", "more-help"}   # навигация, переписанная из gnome-help

def gnome_help():
    for lang, d in (("en", "C"), ("ru", "ru")):
        yield from mallard("gnome-help", sorted((GNOME_HELP / d).glob("*.page")), lang,
                           "https://help.ubuntu.com/stable/ubuntu-help", "CC-BY-SA-3.0")

def ubuntu_docs():
    pages = sorted(p for p in (UBUNTU_HELP / "C").glob("*.page") if p.stem not in UBUNTU_FORKED)
    yield from mallard("ubuntu-docs", pages, "en", "https://help.ubuntu.com/stable/ubuntu-help", "CC-BY-SA-3.0")
    stat = Counter()   # русские страницы — из ru.po по исходным абзацам (itstool не используется)
    yield from mallard("ubuntu-docs", pages, "ru", "https://help.ubuntu.com/stable/ubuntu-help", "CC-BY-SA-3.0",
                       tr=read_po(UBUNTU_HELP / "ru/ru.po"), stat=stat)
    print(f"  ubuntu-docs/ru: переведено {stat['hit']} из {stat['all']} фрагментов; "
          f"страниц с неполным переводом пропущено: {stat['skipped_pages']}", file=sys.stderr)


# ---------- Документация Ubuntu Desktop (MyST) ----------
def ubuntu_desktop():
    for d in md_repo("ubuntu-desktop", "ubuntu-desktop-docs", "docs", "ubuntu", "https://documentation.ubuntu.com/desktop/en/latest",
                     license="CC-BY-SA-4.0", skip=("reuse/", "_templates/", "_static/", ".sphinx/")):
        t = re.sub(r"^:[\w-]+:.*$\n?", "", d["text"], flags=re.M)                      # опции директив (:copy:, :user:)
        t = re.sub(r"^```[^\n`]+\n```\n?", "", t, flags=re.M)                          # пустые блоки от {tags}
        t = re.sub(r"^ *:{3,}\{?[\w-]*\}?.*$", "", t, flags=re.M)                      # ограды MyST :::{note}
        d["text"] = clean_md(t)
        yield d


# ---------- tldr-pages: страницы common и linux, en и ru ----------
def tldr():
    repo = RAW / "tldr"
    rev, date = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H %cs"],
                               capture_output=True, text=True, check=True).stdout.split()
    for lang, d in (("en", "pages"), ("ru", "pages.ru")):
        for plat in ("common", "linux"):
            for path in sorted((repo / d / plat).glob("*.md")):
                md = path.read_text(errors="replace")
                h = re.search(r"^#\s+(.+)$", md, re.M)
                yield {"id": f"tldr/{lang}/{plat}/{path.stem}", "source": "tldr", "distro": "any", "lang": lang,
                       "title": h.group(1).strip() if h else path.stem,
                       "url": f"https://github.com/tldr-pages/tldr/blob/{rev[:10]}/{d}/{plat}/{path.name}", "date": date,
                       "license": "CC-BY-4.0", "text": clean_md(md)}


LANGS = ("bg", "cs", "de", "el", "es", "fr", "ja", "ko", "pl", "pt", "sk", "zh", "tr", "th", "it", "nb", "pt-br",
         "zh-cn", "zh-tw", "ar", "bs", "da", "uk", "vi", "id", "hi", "fa", "nl", "sv", "fi", "hu", "ro", "he", "br")

SOURCES = {
    "archwiki": archwiki,
    "hyprland": lambda: md_repo("hyprland", "hyprland-wiki", "content", "any", "https://wiki.hypr.land", skip=("version-selector",)),
    "docker": lambda: md_repo("docker", "docker-docs", "content", "any", "https://docs.docker.com", skip=("includes/", "bot-detection")),
    "cachyos": lambda: md_repo("cachyos", "cachyos-wiki", "src/content/docs", "arch", "https://wiki.cachyos.org",
                               skip=tuple(l + "/" for l in LANGS), lang_dirs={"ru": "ru"}),
    "llama-cpp": lambda: md_repo("llama-cpp", "llama-cpp", "", "any", "https://github.com/ggml-org/llama.cpp/blob/master",
                                 skip=("tools/ui/", "tools/server/webui", "CODE_OF_CONDUCT", "SECURITY", "AUTHORS", "examples/", "CLAUDE", "AGENTS")),
    "opencode": lambda: md_repo("opencode", "opencode", "services/site/src/docs/v1/content", "any", "https://opencode.ai/docs",
                                skip=tuple(l + "/" for l in LANGS), lang_dirs={"ru": "ru"}),
    "qdrant": lambda: md_repo("qdrant", "qdrant", "qdrant-landing/content/documentation", "any", "https://qdrant.tech/documentation",
                              skip=("headless/",)),
    "npm": lambda: md_repo("nginx-proxy-manager", "npm", "docs/src", "any", "https://nginxproxymanager.com"),
    "adguard": lambda: md_repo("adguard-home", "adguard-wiki", "", "any", "https://github.com/AdguardTeam/AdGuardHome/wiki", skip=("_Sidebar", "_Footer")),
    "gitea": lambda: md_repo("gitea", "gitea-docs", "docs", "any", "https://docs.gitea.com"),
    "prometheus": lambda: md_repo("prometheus", "prometheus", "docs", "any", "https://prometheus.io/docs/prometheus/latest"),
    "prometheus-docs": lambda: md_repo("prometheus-docs", "prometheus-docs", "docs", "any", "https://prometheus.io/docs"),
    "grafana": lambda: md_repo("grafana", "grafana", "docs/sources", "any", "https://grafana.com/docs/grafana/latest", skip=("shared/",)),
    "uptime-kuma": lambda: md_repo("uptime-kuma", "uptime-kuma-wiki", "", "any", "https://github.com/louislam/uptime-kuma/wiki", skip=("_Sidebar", "_Footer")),
    "3x-ui": lambda: md_repo("3x-ui", "3x-ui-wiki", "", "any", "https://github.com/MHSanaei/3x-ui/wiki", skip=("_Sidebar", "_Footer")),
    "xray": lambda: md_repo("xray", "xray-docs", "docs", "any", "https://xtls.github.io", lang="zh",
                            skip=("about/", "config/", "development/", "document/", "tools/", "index"), lang_dirs={"ru": "ru", "en": "en"}),
    "acme-sh": lambda: md_repo("acme-sh", "acme-wiki", "", "any", "https://github.com/acmesh-official/acme.sh/wiki", license="GPL-3.0-or-later", skip=("_Sidebar", "_Footer")),   # объявлена в Home.md вики
    "ubuntu-server": lambda: md_repo("ubuntu-server", "ubuntu-server", "docs", "ubuntu", "https://documentation.ubuntu.com/server",
                                     license="не найдена (проверено 2026-11-12)", skip=("_dev/", "contributing/")),
    "python": lambda: (d for v in ("3.14", "3.15") for d in text_tree(f"python-{v}", f"python-docs/python-{v}-docs-text", "any", "PSF-2.0",
                       f"https://docs.python.org/{v}", "", skip=("c-api/", "extending/", "copyright", "license", "improve-page", "contents", "bugs", "about")) if v == "3.14" or "/whatsnew/" in d["id"]),   # от 3.15 только «что нового»
    "fish": lambda: text_tree("fish", "fish/doc_src", "any", "GPL-2.0", "https://fishshell.com/docs/current", "git", ext=".rst", skip=("license",)),
    "systemd-news": systemd_news,
    "man-arch": lambda: man_pages("man-arch", "arch"),
    "man-ubuntu": lambda: man_pages("man-ubuntu", "ubuntu"),
    "gnome-help": gnome_help,
    "ubuntu-docs": ubuntu_docs,
    "ubuntu-desktop": ubuntu_desktop,
    "tldr": tldr,
}

for name in (sys.argv[1:] or SOURCES):
    write(name, SOURCES[name]())
