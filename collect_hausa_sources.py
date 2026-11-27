"""
collect_hausa_sources.py
Downloads the Hausa maternal-health source pages for the COEN872 project and saves
each one as plain text plus a metadata record (URL, access date, language, licence note).

Run on your own machine (not in Claude's sandbox, whose network blocks these sites):
    pip install requests beautifulsoup4
    python collect_hausa_sources.py

Output (relative paths):
    data/raw/<source_id>.txt        extracted page text
    data/raw/<source_id>.pdf        PDFs, if a download succeeds
    data/raw/sources_metadata.json  one record per source

IMPORTANT
- Check each publisher's reuse terms before redistributing the text. Keep data/raw out of
  any public repository; commit this script and the URL list instead.
- The CSS selectors below were NOT tested against the live pages. If a page saves as
  empty or noisy text, open it in a browser, inspect the main content element, and
  adjust CONTENT_SELECTORS.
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
DELAY_SECONDS = 2  # be polite to small servers

HES = "https://ha.hesperian.org/hhg/New_Where_There_Is_No_Doctor:"

SOURCES = [
    {
        "id": "wharc_hausa_faq",
        "url": "https://www.wharconline.org/hausa-edition-tambayoyin-da-ake-yawan-yi-akan-yadda-ake-renon-ciki-zuwa-haihuwa/",
        "publisher": "Women's Health and Action Research Centre (WHARC)",
        "note": "67 numbered Q&As on pregnancy, antenatal, labour, newborn care. Check reuse terms.",
        "pdf": "https://www.wharconline.org/hausa-edition-tambayoyin-da-ake-yawan-yi-akan-yadda-ake-renon-ciki-zuwa-haihuwa/images/Downloadables/TAMBAYOYIN%20DA%20AKE.pdf",
    },
    {"id": "hesperian_ch27_overview", "url": HES + "Kashi_na_27:_Jarirai_Sabuwar_Haihuwa_dakuma_Shayar_da_Mama",
     "publisher": "Hesperian Health Guides", "note": "Chapter 27 overview. Check Hesperian reuse terms."},
    {"id": "hesperian_ch27_nan_da_saoi_kanan", "url": HES + "Nan_da_Sa%27o%27i_Kanan",
     "publisher": "Hesperian Health Guides", "note": "Chapter 27 section."},
    {"id": "hesperian_ch27_binkice_watanni_2", "url": HES + "A_rika_Yawan_Binkicen_Jaririn_a_Watanni_2_na_Farko",
     "publisher": "Hesperian Health Guides", "note": "Chapter 27 section."},
    {"id": "hesperian_ch27_matsalolin_lafiya", "url": HES + "Matsalolin_Lafiya_na_Jarirai_Sabuwar_Haihuwa",
     "publisher": "Hesperian Health Guides", "note": "Chapter 27 section."},
    {"id": "hesperian_ch27_shayar_da_nono", "url": HES + "Shayar_da_nono",
     "publisher": "Hesperian Health Guides", "note": "Chapter 27 section (breastfeeding)."},
]

# Tried in order; the first one that returns text wins, else the whole <body> is used.
CONTENT_SELECTORS = ["#mw-content-text", "div.entry-content", "article", "main"]


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form", "noscript"]):
        tag.decompose()
    node = None
    for sel in CONTENT_SELECTORS:
        node = soup.select_one(sel)
        if node and node.get_text(strip=True):
            break
        node = None
    node = node or soup.body or soup
    text = node.get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text)


def fetch(url: str) -> requests.Response:
    resp = requests.get(url, headers=HEADERS, timeout=40)
    resp.raise_for_status()
    return resp


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for src in SOURCES:
        rec = {k: src[k] for k in ("id", "url", "publisher", "note")}
        rec.update(language="ha", accessed=date.today().isoformat(), status="ok")
        try:
            text = extract_text(fetch(src["url"]).text)
            (OUT_DIR / f"{src['id']}.txt").write_text(text, encoding="utf-8")
            rec["characters"] = len(text)
        except Exception as exc:  # keep going; record the failure
            rec["status"] = f"failed: {exc}"
        if src.get("pdf"):
            try:
                (OUT_DIR / f"{src['id']}.pdf").write_bytes(fetch(src["pdf"]).content)
                rec["pdf_status"] = "ok"
            except Exception as exc:
                rec["pdf_status"] = f"failed: {exc}"
        records.append(rec)
        print(rec["id"], rec["status"], rec.get("characters", ""))
        time.sleep(DELAY_SECONDS)
    (OUT_DIR / "sources_metadata.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
