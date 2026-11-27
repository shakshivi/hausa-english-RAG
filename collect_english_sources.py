"""
collect_english_sources.py
Downloads the English counterparts for the Hausa corpus:
  - WHARC English FAQ (the same 67 questions as the Hausa edition)
  - four WHO fact sheets: maternal mortality, infant and young child feeding,
    newborn mortality, family planning/contraception

Run from the project root (the folder that contains data/), on your own machine:
    pip install requests beautifulsoup4
    python collect_english_sources.py
    python src/build_corpus.py

It saves data/raw/<id>.txt for each page and MERGES its records into data/raw/sources_metadata.json
(existing Hausa records are kept).

IMPORTANT
- Check each publisher's reuse terms before redistributing the text (WHO pages link
  'Permissions and licensing' and 'Terms of use' in their footer). Keep data/raw out of public repositories.
- The page-structure rules below were tested on sample HTML, NOT on the live pages. After running, the
  build report states how many WHARC questions were found (expected 67). If it differs, send me
  data/raw/wharc_english_faq.txt (first 40 lines) and I will adjust the parser.
"""
import json
import re
import time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

OUT_DIR = Path("data/raw")
HEADERS = {"User-Agent": "COEN872-research-script/1.0 (academic project; contact: your-email)"}
DELAY_SECONDS = 2

SOURCES = [
    {"id": "wharc_english_faq", "kind": "wharc",
     "url": "https://www.wharconline.org/frequently-asked-questions-on-pregnancy-antenatal-and-postnatal-care/",
     "publisher": "Women's Health and Action Research Centre (WHARC)",
     "note": "English edition of the 67-question FAQ; parallel to wharc_hausa_faq. Check reuse terms."},
    {"id": "who_maternal_mortality", "kind": "who",
     "url": "https://www.who.int/news-room/fact-sheets/detail/maternal-mortality",
     "publisher": "World Health Organization", "note": "WHO fact sheet. Check WHO permissions and licensing."},
    {"id": "who_infant_young_child_feeding", "kind": "who",
     "url": "https://www.who.int/news-room/fact-sheets/detail/infant-and-young-child-feeding",
     "publisher": "World Health Organization", "note": "WHO fact sheet. Check WHO permissions and licensing."},
    {"id": "who_newborn_mortality", "kind": "who",
     "url": "https://www.who.int/news-room/fact-sheets/detail/newborn-mortality",
     "publisher": "World Health Organization", "note": "WHO fact sheet. Check WHO permissions and licensing."},
    {"id": "who_family_planning", "kind": "who",
     "url": "https://www.who.int/news-room/fact-sheets/detail/family-planning-contraception",
     "publisher": "World Health Organization", "note": "WHO fact sheet. Check WHO permissions and licensing."},
]

BLOCKS = ["h1", "h2", "h3", "p", "li"]
SKIP_PARENTS = ["nav", "header", "footer", "form", "aside"]
WHO_STOP = {"references", "related", "related links"}
WHARC_STOP = {"post navigation", "leave a reply"}
DATE_RE = re.compile(r"^\d{1,2}\s+[A-Z][a-z]+\s+\d{4}$")


def text_of(el) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()


def own_parts(el):
    """Text of an element's own inline content (ignores nested blocks/lists) and how much of it is bold."""
    parts, bold = [], 0
    for ch in el.children:
        name = getattr(ch, "name", None)
        if name in BLOCKS or name in ("ul", "ol"):
            continue
        t = re.sub(r"\s+", " ", ch.get_text(" ", strip=True) if name else str(ch)).strip()
        if not t:
            continue
        parts.append(t)
        if name in ("strong", "b"):
            bold += len(t)
        elif name:
            bold += sum(len(text_of(b)) for b in ch.find_all(["strong", "b"]) if not b.find_parent(["strong", "b"]))
    text = " ".join(parts)
    return text, (bold / len(text) if text else 0.0)


def bold_ratio(el) -> float:
    total = len(text_of(el))
    bold = sum(len(text_of(b)) for b in el.find_all(["strong", "b"]) if not b.find_parent(["strong", "b"]))
    return bold / total if total else 0.0


def leaf_blocks(root):
    """Yield (element, text, bold_ratio) for headings, paragraphs and list items.
    A list item that wraps other blocks contributes its own inline text first (for example a bold question)."""
    for el in root.find_all(BLOCKS):
        if el.find_parent(SKIP_PARENTS):
            continue
        if el.find(BLOCKS) is None:
            t = text_of(el)
            if t:
                yield el, t, bold_ratio(el)
        else:
            t, ratio = own_parts(el)
            if t:
                yield el, t, ratio


def li_number(el):
    """Number shown by an <ol> list item, or None if it is not in an ordered list."""
    parent = el.parent
    if el.name != "li" or parent is None or parent.name != "ol":
        return None
    try:
        start = int(parent.get("start", 1))
    except ValueError:
        start = 1
    return start + [c for c in parent.find_all("li", recursive=False)].index(el)


def extract_who(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    if h1 is None:
        raise ValueError("no <h1> found; page layout may have changed")
    lines = ["# " + text_of(h1)]
    for s in h1.find_all_next(string=True, limit=60):
        if DATE_RE.match(s.strip()):
            lines.append("Published: " + s.strip())
            break
    # leaf blocks after the title
    after = [el for el in h1.find_all_next(BLOCKS)
             if not el.find_parent(SKIP_PARENTS) and not el.find(BLOCKS) and text_of(el)]
    for el in after:
        t = text_of(el)
        if t.casefold().strip(":") in WHO_STOP:
            break
        if el.name in ("h2", "h3"):
            lines.append("## " + t)
        elif el.name == "li":
            lines.append("- " + t)
        else:
            lines.append(t)
    return "\n".join(lines)


def extract_wharc(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    root = (soup.select_one("div.entry-content") or soup.find("article") or soup.find("main") or soup.body)
    lines = []
    for el, t, ratio in leaf_blocks(root):
        if t.casefold() in WHARC_STOP:
            break
        n = li_number(el)
        if el.name in ("h1", "h2", "h3"):
            lines.append("## " + t)
        elif ratio >= 0.9:
            lines.append(("%d. " % n if n else "") + "**" + t + "**")
        elif el.name == "li":
            lines.append(("%d. " % n if n else "- ") + t)
        else:
            lines.append(t)
    return "\n".join(lines)


def fetch(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=40)
    resp.raise_for_status()
    return resp.text


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "sources_metadata.json"
    merged = {}
    if meta_path.exists():
        merged = {r["id"]: r for r in json.loads(meta_path.read_text(encoding="utf-8"))}
    for src in SOURCES:
        rec = {k: src[k] for k in ("id", "url", "publisher", "note")}
        rec.update(language="en", accessed=date.today().isoformat(), status="ok")
        try:
            html = fetch(src["url"])
            text = extract_who(html) if src["kind"] == "who" else extract_wharc(html)
            (OUT_DIR / f"{src['id']}.txt").write_text(text, encoding="utf-8")
            rec["characters"] = len(text)
        except Exception as exc:
            rec["status"] = f"failed: {exc}"
        merged[rec["id"]] = rec
        print(rec["id"], rec["status"], rec.get("characters", ""))
        time.sleep(DELAY_SECONDS)
    meta_path.write_text(json.dumps(list(merged.values()), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
