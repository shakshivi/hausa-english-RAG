"""
build_corpus.py  -  COEN872 Hausa-English maternal-health RAG project

Turns the raw page text saved by collect_hausa_sources.py into a clean, chunked corpus.

Run from the project root (the folder that contains data/):
    python src/build_corpus.py

Reads   : data/raw/*.txt  and  data/raw/sources_metadata.json
Writes  : data/processed/chunks.jsonl        one chunk per line (use this for indexing)
          data/processed/chunks.csv          same data, for Excel / review
          data/processed/review_queue.csv    chunks flagged for human review
          data/processed/corpus_report.md    counts, parsing checks, known gaps

Design choices
- The original wording and spelling are NEVER edited (only whitespace/Unicode form is normalised).
- Chunks follow the structure of each source: one chunk per Q&A pair (WHARC), one chunk per
  section or paragraph group (Hesperian). Target size <= MAX_CHARS characters.
- Chunks that look unreliable are flagged (review_flag=True) and left OUT of the default index
  (include_in_index=False) until a person checks them. Flip the column after review.
- Source ids decide the parser: wharc_* (WHARC FAQ, Hausa or English), hesperian_* (Hesperian pages),
  who_* (WHO fact sheets saved by collect_english_sources.py). Anything else is chunked by paragraph.
- When both WHARC editions are present with the same number of Q&As, matching Q&As share a pair_id.
"""
import csv
import json
import re
import statistics
import unicodedata
from datetime import datetime
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
MAX_CHARS = 900     # target maximum characters per chunk
MIN_CHARS = 150     # smaller trailing pieces are merged into the previous chunk
WHARC_EXPECTED_QA = 67  # number of Q&As the WHARC page says it contains

# Hausa month abbreviations as used on ha.hesperian.org ("10 Yun 2024"). Only the ones seen are mapped.
HA_MONTHS = {"jan": 1, "fab": 2, "mar": 3, "afr": 4, "mayu": 5, "yun": 6, "yul": 7,
             "agu": 8, "sat": 9, "okt": 10, "nuw": 11, "dis": 12}

# ---------------------------------------------------------------------------------------------
# Reviewer notes. These are a preliminary read of the WHARC Hausa text, cross-checked against the
# Hesperian chapter where possible. They are NOT clinical sign-off: a health professional or a
# fluent Hausa reader should confirm or overturn each one. Edit freely.
# ---------------------------------------------------------------------------------------------
REVIEW_RULES = [
    # (source_id, regex, action, reason)   action: "exclude" = keep out of the index, "note" = keep in, but tag
    ("wharc_hausa_faq", r"sittin \(60\).*?\(1sec\)", "exclude",
     "Newborn breathing-rate danger sign reads 60 breaths per second. The English edition gives 'respiratory "
     "rate of 60 or more' and the Hesperian chapter says per minute. Unit slip in the Hausa text."),
    ("wharc_hausa_faq", r"sama da kashi talatin da biyar da digo biyar", "exclude",
     "Newborn fever threshold reads above 35.5. The English edition gives 37.5 or above for fever and 35.5 or "
     "below for hypothermia, and Hesperian agrees. Likely a typing error."),
    ("wharc_hausa_faq", r"sati hudu \(4\) sati \(8\) ishirin da takwas", "exclude",
     "Antenatal visit schedule is garbled. The English edition gives monthly to week 28, twice monthly to "
     "week 36, then weekly."),
    ("wharc_hausa_faq", r"KAR A BADA NONO FARKO", "exclude",
     "Question wording looks like a mistranslation of 'Should colostrum be discarded?' (English edition). The "
     "answer (first milk is the baby's first meal) matches the English edition and Hesperian."),
    ("wharc_hausa_faq", r"SHAN MAMA \(NONO\) MATAR SA", "exclude",
     "Claim appears in both editions (English: suckling could trigger oxytocin release and preterm labour), so "
     "it is the publisher's own statement. Verify with a health professional or exclude."),
    ("wharc_hausa_faq", r"KARAMIN WANDO", "exclude",
     "English edition asks about 'mother care pants' (postpartum underwear); the Hausa 'karamin wando' loses "
     "that meaning. Low clinical value."),
    ("wharc_hausa_faq", r"YAWAN JININDA MAI CIKI", "exclude",
     "English edition names the measure: PCV of 32% and above. The Hausa answer omits the name."),
    ("wharc_english_faq", r"Husbands can suckle", "exclude",
     "Claim that suckling a pregnant woman's breast could trigger labour and preterm delivery; present in both "
     "WHARC editions. Verify with a health professional or exclude."),
    ("wharc_english_faq", r"complementary foods \(infant formula\)", "exclude",
     "Treats infant formula as a complementary food. WHO's infant feeding fact sheet describes complementary "
     "feeding as food introduced from 6 months alongside breastfeeding. Correct before use."),
    ("wharc_english_faq", r"minimum of four \(4\) visits", "note",
     "Older minimum than WHO's recommendation of at least eight antenatal contacts. Keep as dated guidance; "
     "answers should cite the source and say that guidance differs."),
    ("wharc_english_faq", r"About once each month from 4th week", "note",
     "Monthly / twice-monthly / weekly schedule is the older model; WHO now recommends at least eight contacts."),
]

TOPIC_KEYWORDS = {  # crude keyword hints for building a balanced evaluation set; not labels
    "antenatal": ["awu", "juna biyu", "goyon ciki", "renon ciki", "mace mai ciki", "masu juna biyu"],
    "labour_birth": ["nakuda", "naƙuda", "haihuwa", "haihu"],
    "postnatal": ["bayan haihuwa", "jego", "mejego"],
    "newborn": ["jariri", "jarirai"],
    "breastfeeding": ["mama", "nono", "shayar"],
    "danger_signs": ["alamomi masu hatsari", "tsoritarwa", "gaggawa", "hatsari"],
    "family_planning": ["tazarar haihuwa", "tazarsar"],
    "nutrition": ["abinci", "sinadarai"],
    "hiv": ["kanjamau", "ƙanjamau"],
}


# ------------------------------------------------------------------ helpers
def clean(s: str) -> str:
    s = unicodedata.normalize("NFC", s.replace("\r", "").replace("\u00a0", " "))
    return re.sub(r"[ \t]+", " ", s).strip()


def norm(s: str) -> str:
    return re.sub(r"[\s.,:;!?]+$", "", clean(s)).casefold()


def topics_for(text: str):
    low = text.casefold()
    return [t for t, kws in TOPIC_KEYWORDS.items() if any(k in low for k in kws)]


def parse_updated(raw):
    if not raw:
        return None
    m = re.match(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", raw.strip())
    if not m:
        return None
    mon = HA_MONTHS.get(m.group(2).lower())
    return f"{m.group(3)}-{mon:02d}-{int(m.group(1)):02d}" if mon else None


def split_long(line: str, limit: int):
    if len(line) <= limit:
        return [line]
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", line):
        if cur and len(cur) + len(sent) + 1 > limit:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_lines(lines, limit=MAX_CHARS):
    """Group consecutive lines into chunks of at most `limit` characters."""
    pieces = []
    for ln in lines:
        pieces.extend(split_long(ln, limit))
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > limit:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}".strip() if cur else p
    if cur:
        chunks.append(cur)
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHARS:
        chunks[-2] = chunks[-2] + "\n" + chunks[-1]
        chunks.pop()
    return chunks


# ------------------------------------------------------------------ Hesperian parser
BOILER = {"←", "→", "Baya", "|", "Gaba", "This page was updated:", ">"}
NUM = re.compile(r"^\d+(\.\d+)*$")


def parse_hesperian(text: str):
    lines = [clean(l) for l in text.split("\n")]
    m = re.search(r"This page was updated:\s*\n\s*([^\n]+)", text.replace("\r", ""))
    updated = clean(m.group(1)) if m else None

    try:
        i_lit = lines.index("Littattafai da sauran kayayyakin ilmi")
    except ValueError:
        i_lit = 0
    crumbs = [l for l in lines[:i_lit] if l and l != ">"]
    title = crumbs[-1] if crumbs else "Hesperian"

    start = 0
    if "Donate" in lines:
        start = lines.index("Donate") + 1
        if "Magunguna" in lines[start:]:
            start = lines.index("Magunguna", start) + 1
    body = [l for l in lines[start:] if l and l not in BOILER and l != updated]

    toc, intro, rest = [], body, []
    if "Kanun bayannai" in body:
        k = body.index("Kanun bayannai")
        intro = body[:k]
        i = k + 1
        while i < len(body) and NUM.match(body[i]):
            if i + 1 < len(body) and not NUM.match(body[i + 1]):
                toc.append((body[i], body[i].count(".") + 1, body[i + 1]))
                i += 2
            else:
                i += 1
        rest = body[i:]

    sections = [{"heading": title, "path": title, "lines": intro}]
    stack, ptr = [], 0
    for line in rest:
        hit = next((ptr + o for o in range(4)
                    if ptr + o < len(toc) and norm(line) == norm(toc[ptr + o][2])), None)
        if hit is not None:
            _, lvl, head = toc[hit]
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, head))
            sections.append({"heading": head,
                             "path": " > ".join([title] + [h for _, h in stack]), "lines": []})
            ptr = hit + 1
        else:
            sections[-1]["lines"].append(line)
    unmatched = [t[2] for t in toc[ptr:]]
    return {"title": title, "updated": updated, "sections": sections, "unmatched": unmatched}


# ------------------------------------------------------------------ WHARC parser
def question_text(line: str) -> str:
    return re.sub(r"^\s*\d+\s*[sS]?\s*[.\-)]*\s*", "", line).strip()


def is_question(line: str) -> bool:
    letters = [c for c in question_text(line) if c.isalpha()]
    return len(letters) >= 10 and sum(c.isupper() for c in letters) / len(letters) >= 0.85


def sentence_case(q: str) -> str:
    q = q.lower()
    return q[:1].upper() + q[1:]


def parse_wharc(text: str):
    lines = [clean(l) for l in text.split("\n")]
    start = next((i + 1 for i, l in enumerate(lines) if l.startswith("Amsoshin")), 0)
    qas, cur = [], None
    for l in lines[start:]:
        if not l:
            continue
        if is_question(l):
            cur = {"question_raw": l, "question": sentence_case(question_text(l)), "answer_lines": []}
            qas.append(cur)
        elif cur is not None:
            cur["answer_lines"].append(l)
    return qas


def parse_en_date(raw):
    try:
        return datetime.strptime(raw.strip(), "%d %B %Y").date().isoformat()
    except (ValueError, AttributeError):
        return None


WHARC_EN_STOP = {"post navigation", "leave a reply", "recent posts", "previous post", "next post", "search"}


def _bold_inner(line: str) -> str:
    return re.sub(r"^\*\*(.*?)\*\*\??$", lambda m: m.group(1) + ("?" if line.rstrip().endswith("?") else ""),
                  line.strip())


def parse_wharc_en(text: str):
    """English WHARC FAQ. Questions are numbered 1..N (typed or added by the collector) and/or bold."""
    lines = [clean(l) for l in text.split("\n") if clean(l)]
    def core(l):
        return l[2:] if l.startswith("**") else l

    numbered = sum(1 for l in lines if re.match(r"^\d{1,2}\s*[.)]\s*\S", core(l)))
    use_numbers = numbered >= 20
    qas, cur, expected, pending = [], None, 1, False
    for l in lines:
        if l.casefold() in WHARC_EN_STOP:
            break
        q = None
        if use_numbers:
            m = re.match(r"^(\d{1,2})\s*[.)]\s*(.*)$", core(l))
            if m and int(m.group(1)) == expected:
                rest = m.group(2).strip()
                if rest:
                    q = rest
                else:
                    pending = True
                    continue
            elif pending:
                q, pending = l, False
        else:  # fallback: bold-only line that reads like a question
            inner = _bold_inner(l)
            if l.startswith("**") and (inner.endswith("?") or (len(inner) <= 100 and not inner.endswith("."))):
                q = inner
        if q is not None:
            q = re.sub(r"\*\*", "", q).strip()
            cur = {"question_raw": q, "question": q, "answer_lines": []}
            qas.append(cur)
            expected += 1
        elif cur is not None:
            cur["answer_lines"].append(re.sub(r"\*\*", "", l[2:] if l.startswith("- ") else l).strip())
    return qas


def parse_who(text: str):
    """WHO fact sheet saved by collect_english_sources.py ('# title', 'Published: date', '## heading')."""
    lines = [clean(l) for l in text.split("\n") if clean(l)]
    title = next((l[2:].strip() for l in lines if l.startswith("# ")), "WHO fact sheet")
    published = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("Published:")), "")
    sections = [{"heading": "Introduction", "path": title, "lines": []}]
    for l in lines:
        if l.startswith("# ") or l.startswith("Published:") or l.casefold().startswith("reading time") or l == published:
            continue
        if l.startswith("## "):
            h = l[3:].strip()
            sections.append({"heading": h, "path": f"{title} > {h}", "lines": []})
        else:
            sections[-1]["lines"].append(l[2:].strip() if l.startswith("- ") else l)
    return title, published, sections


# ------------------------------------------------------------------ build
def review(source_id, text):
    flat = re.sub(r"\s+", " ", text)
    hits = [(action, why) for sid, pat, action, why in REVIEW_RULES
            if sid == source_id and re.search(pat, flat, flags=re.S | re.I)]
    if not hits:
        return False, "", ""
    action = "exclude" if any(a == "exclude" for a, _ in hits) else "note"
    return True, action, " | ".join(why for _, why in hits)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {m["id"]: m for m in json.loads((RAW / "sources_metadata.json").read_text(encoding="utf-8"))}
    chunks, notes = [], {}

    for sid, m in meta.items():
        f = RAW / f"{sid}.txt"
        if not f.exists() or m.get("status") != "ok":
            notes[sid] = "skipped (file missing or fetch failed)"
            continue
        text = f.read_text(encoding="utf-8")
        base = {"source_id": sid, "publisher": m["publisher"], "url": m["url"],
                "accessed": m["accessed"], "language": m.get("language", "ha")}
        seq = 0

        def add(**kw):
            nonlocal seq
            seq += 1
            row = dict(base)
            row.update(kw)
            row.setdefault("qa_index", "")
            row["pair_id"] = ""
            row["chunk_id"] = f"{sid}-{seq:03d}"
            row["char_count"] = len(row["text"])
            row["topics_hint"] = ";".join(topics_for(row["text"]))
            flag, action, why = review(sid, row["text"] + " " + row.get("question_raw", ""))
            row["review_flag"], row["review_action"], row["review_reason"] = flag, action, why
            row["include_in_index"] = not (flag and action == "exclude")
            chunks.append(row)

        if sid.startswith("wharc"):
            is_en = base["language"] == "en"
            qas = parse_wharc_en(text) if is_en else parse_wharc(text)
            notes[sid] = f"{len(qas)} Q&A pairs detected (the Hausa page states {WHARC_EXPECTED_QA})"
            for qi, qa in enumerate(qas, start=1):
                ans = qa["answer_lines"]
                if not ans:
                    continue
                for p in chunk_lines(ans, limit=MAX_CHARS * 3 // 2):
                    body = f"{qa['question']}\n{p}"
                    add(text=body, text_for_embedding=body, question=qa["question"],
                        question_raw=qa["question_raw"], answer=p, heading=qa["question"],
                        heading_path=qa["question"], doc_updated="", doc_updated_iso="",
                        text_quality="edited_source" if is_en else "noisy_orthography", qa_index=qi)
        elif sid.startswith("who_"):
            title, published, secs = parse_who(text)
            notes[sid] = f"{len([x for x in secs if x['lines']])} sections; published: {published or 'unknown'}"
            for sec in secs:
                for piece in chunk_lines(sec["lines"]):
                    add(text=piece, text_for_embedding=f"{sec['path']}\n{piece}", question="", question_raw="",
                        answer="", heading=sec["heading"], heading_path=sec["path"], doc_updated=published,
                        doc_updated_iso=parse_en_date(published) or "", text_quality="edited_source")
        elif sid.startswith("hesperian"):
            doc = parse_hesperian(text)
            notes[sid] = (f"{len([s for s in doc['sections'] if s['lines']])} sections; "
                          f"unmatched TOC headings: {doc['unmatched'] or 'none'}")
            for sec in doc["sections"]:
                for piece in chunk_lines(sec["lines"]):
                    add(text=piece, text_for_embedding=f"{sec['path']}\n{piece}", question="",
                        question_raw="", answer="", heading=sec["heading"], heading_path=sec["path"],
                        doc_updated=doc["updated"] or "", doc_updated_iso=parse_updated(doc["updated"]) or "",
                        text_quality="edited_source")
        else:  # generic source: paragraph chunks
            paras = [clean(l) for l in text.split("\n") if clean(l)]
            notes[sid] = f"generic paragraph chunking, {len(paras)} lines"
            for piece in chunk_lines(paras):
                add(text=piece, text_for_embedding=piece, question="", question_raw="", answer="",
                    heading=sid, heading_path=sid, doc_updated="", doc_updated_iso="",
                    text_quality="unchecked")

    # pair matching WHARC Q&As across languages when the counts agree
    by_lang = {}
    for c in chunks:
        if c["source_id"].startswith("wharc") and c["qa_index"] != "":
            by_lang.setdefault(c["language"], []).append(c)
    pairing = "no pairing (need both WHARC editions)"
    if len(by_lang) == 2:
        counts = {lang: len({c["qa_index"] for c in cs}) for lang, cs in by_lang.items()}
        if len(set(counts.values())) == 1:
            for cs in by_lang.values():
                for c in cs:
                    c["pair_id"] = f"wharc-qa-{c['qa_index']:02d}"
            pairing = f"{list(counts.values())[0]} Hausa-English Q&A pairs matched by order"
        else:
            pairing = f"NOT paired: Q&A counts differ {counts}. Check the parse before pairing."
    notes["_pairing"] = pairing

    fields = ["chunk_id", "source_id", "publisher", "url", "accessed", "language", "doc_updated",
              "doc_updated_iso", "heading", "heading_path", "qa_index", "pair_id", "question", "question_raw",
              "answer", "text", "text_for_embedding", "char_count", "topics_hint", "text_quality",
              "review_flag", "review_action", "review_reason", "include_in_index"]
    with (OUT / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps({k: c[k] for k in fields}, ensure_ascii=False) + "\n")
    for name, rows in (("chunks.csv", chunks), ("review_queue.csv", [c for c in chunks if c["review_flag"]])):
        with (OUT / name).open("w", encoding="utf-8-sig", newline="") as fh:  # utf-8-sig so Excel shows Hausa letters
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows([{k: r[k] for k in fields} for r in rows])

    write_report(chunks, notes, meta)
    print(f"{len(chunks)} chunks written to {OUT}/ "
          f"({sum(c['include_in_index'] for c in chunks)} included, {sum(c['review_flag'] for c in chunks)} flagged)")


def write_report(chunks, notes, meta):
    lines = ["# Corpus build report", "",
             f"Total chunks: **{len(chunks)}**  |  in default index: **{sum(c['include_in_index'] for c in chunks)}**"
             f"  |  flagged for review: **{sum(c['review_flag'] for c in chunks)}**", "",
             f"Hausa-English pairing: {notes.get('_pairing', 'n/a')}", "",
             "## Per source", "",
             "| source | language | chunks | flagged | min / median / max chars | parsing note |",
             "|---|---|---|---|---|---|"]
    for sid in meta:
        cs = [c for c in chunks if c["source_id"] == sid]
        if cs:
            n = [c["char_count"] for c in cs]
            stats = f"{min(n)} / {int(statistics.median(n))} / {max(n)}"
            lines.append(f"| {sid} | {cs[0]['language']} | {len(cs)} | {sum(c['review_flag'] for c in cs)} | {stats} | {notes.get(sid, '')} |")
        else:
            lines.append(f"| {sid} | - | 0 | 0 | - | {notes.get(sid, '')} |")
    flagged = [c for c in chunks if c["review_flag"]]
    lines += ["", "## Flagged chunks (action 'exclude' = left out of the default index until reviewed; 'note' = kept in)", ""]
    for c in flagged:
        lines.append(f"- `{c['chunk_id']}` [{c['review_action']}] {c['heading'][:90]}  \n  Reason: {c['review_reason']}")
    lines += ["", "## Known limits of this corpus", "",
              f"- Size: {len(chunks)} chunks in total ({sum(c['include_in_index'] for c in chunks)} in the default index). "
              "That is small, and thin for stable retrieval results; add sources before relying on retrieval metrics.",
              "- Language: check the per-source table. A bilingual system needs both Hausa and English sources.",
              "- Conflicting guidance: the WHARC FAQ gives an older antenatal visit schedule than WHO's recommendation of at "
              "least eight contacts. Answers should cite their source and say when sources differ.",
              "- Coverage: Hesperian covers newborn care and breastfeeding only; pregnancy and labour rest on the WHARC FAQ.",
              "- WHARC text has non-standard spelling and typos, which were left as written.",
              "- Flags are a preliminary read, not clinical sign-off. Have a fluent Hausa reader and a health professional review them.",
              "- Publisher text: check reuse terms before sharing the processed files."]
    (OUT / "corpus_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
