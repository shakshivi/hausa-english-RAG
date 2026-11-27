"""
app.py - Clean, minimal light-mode Gradio prototype for the Hausa-English Maternal Health RAG
(COEN872 Case Study 9). Mint (#27C57E) and obsidian (#141518) accents on a light card layout.

Notes on this version
- Chatbot always uses the "messages" format ({"role": ..., "content": ...}). Newer Gradio
  removed the `type` argument, so we no longer try to detect it as a feature flag.
- `respond` is a generator: the user's message and the retrieved passages appear immediately,
  then the model's answer replaces the "searching" placeholder when generation finishes.
- Layout is mobile-first: columns stack, inputs are 16px (no iOS zoom), tap targets are 44px+.
"""
import argparse
import html
import inspect
import json
import re

import gradio as gr

from embed_index import CHUNKS, INDEX_DIR, Embedder
from model_bakeoff import MODELS, PROMPT, generate, load_model
from retrieve_eval import load_index, search

# Frozen parameters from dev validation (hidden from end-user UI for safety & consistency)
FROZEN_K = 3
FROZEN_MIN_SCORE = 0.60

DEFAULT_QUESTIONS = [
    ("Wadanne alamomi ne ke nuna cewa mace mai ciki tana cikin hatsari?", "Hausa (ha)"),
    ("Mene ne exclusive breastfeeding, kuma har na tsawon wane lokaci ya kamata a yi?", "Hausa (ha)"),
    ("Why do many newborns die in the first week of life?", "English (en)"),
]

CHAT_PLACEHOLDER = (
    "**Sannu! Welcome.**\n\n"
    "Ask about pregnancy, childbirth, breastfeeding or newborn care, in Hausa or English. "
    "Every answer is drawn from verified health materials, and the passages used appear beside it.\n\n"
    "*Yi tambaya game da ciki, haihuwa, shayarwa, ko kula da jariri.*"
)

# The app is light-mode only. Gradio follows the OS theme by default, which turns the
# page half-dark on phones in dark mode, so we strip the dark class on load.
FORCE_LIGHT_JS = """
() => {
    document.body.classList.remove('dark');
    document.documentElement.classList.remove('dark');
}
"""

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    color-scheme: light;
    --bg-page: #F3F4F6;
    --bg-card: #FFFFFF;
    --bg-subtle: #F8F9FA;
    --bg-mint-soft: #F4FBF7;
    --bg-mint-tint: #EFFBF4;
    --border-soft: #EAECEF;
    --border-mint: #CBEFDB;
    --ink-primary: #141518;
    --ink-secondary: #4B5563;
    --ink-muted: #6B7280;
    --accent-mint: #27C57E;
    --accent-mint-dark: #0F7A48;
    --amber-bg: #FFFBEB;
    --amber-border: #FDE68A;
    --amber-ink: #92400E;
    --ring: 0 0 0 3px rgba(39, 197, 126, 0.35);
}

html, body, .gradio-container {
    background-color: var(--bg-page) !important;
    font-family: 'Inter', 'Noto Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    color: var(--ink-primary) !important;
    -webkit-text-size-adjust: 100%;
}

.gradio-container {
    max-width: 1280px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 18px !important;
    padding-bottom: calc(18px + env(safe-area-inset-bottom, 0px)) !important;
    box-sizing: border-box !important;
}

/* Keyboard focus is always visible */
button:focus-visible,
textarea:focus-visible,
a:focus-visible,
summary:focus-visible {
    outline: none !important;
    box-shadow: var(--ring) !important;
}

/* ---------- Header ---------- */
.top-header {
    background: var(--bg-card);
    border-radius: 22px;
    padding: 14px 20px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03);
    border: 1px solid var(--border-soft);
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
    flex: 1 1 280px;
}

.brand-badge {
    width: 42px;
    height: 42px;
    min-width: 42px;
    border-radius: 50%;
    background: #E8F9F0;
    border: 2px solid var(--accent-mint);
    display: flex;
    align-items: center;
    justify-content: center;
}

.brand-badge svg {
    width: 20px;
    height: 20px;
    fill: var(--accent-mint-dark);
}

.brand-title {
    font-size: 16px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--ink-primary);
    margin: 0;
    line-height: 1.25;
}

.brand-sub {
    font-size: 12px;
    color: var(--ink-muted);
    margin: 2px 0 0 0;
    line-height: 1.4;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--ink-primary);
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 999px;
    white-space: nowrap;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent-mint);
    box-shadow: 0 0 0 3px rgba(39, 197, 126, 0.25);
}

/* ---------- Safety note ---------- */
.safety-note {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    background: var(--amber-bg);
    border: 1px solid var(--amber-border);
    color: var(--amber-ink);
    border-radius: 16px;
    padding: 10px 14px;
    margin-bottom: 16px;
    font-size: 12.5px;
    line-height: 1.5;
}

.safety-note svg {
    flex: 0 0 auto;
    width: 18px;
    height: 18px;
    margin-top: 1px;
    fill: currentColor;
}

.safety-note p {
    margin: 0;
}

.safety-note p + p {
    margin-top: 2px;
    opacity: 0.88;
}

/* ---------- Layout ---------- */
.main-row {
    flex-wrap: wrap !important;
    gap: 16px !important;
}

.card-panel {
    background: var(--bg-card) !important;
    border-radius: 22px !important;
    padding: 20px !important;
    border: 1px solid var(--border-soft) !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.03) !important;
}

.panel-title {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 4px 10px;
    font-size: 17px;
    font-weight: 700;
    color: var(--ink-primary);
    margin-bottom: 12px;
    letter-spacing: -0.01em;
}

.panel-title small {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink-muted);
    letter-spacing: 0;
}

/* ---------- Controls ---------- */
.controls-row {
    align-items: center !important;
    flex-wrap: wrap !important;
    margin-bottom: 8px !important;
    gap: 8px !important;
}

/* Reply language as a segmented pill control */
.lang-radio .wrap {
    gap: 6px !important;
    flex-wrap: wrap !important;
}

.lang-radio label {
    display: inline-flex !important;
    align-items: center;
    min-height: 40px;
    padding: 4px 16px !important;
    border-radius: 999px !important;
    border: 1px solid var(--border-soft) !important;
    background: var(--bg-subtle) !important;
    color: var(--ink-secondary) !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    cursor: pointer;
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}

.lang-radio label input {
    position: absolute;
    opacity: 0;
    width: 0;
    height: 0;
    pointer-events: none;
}

.lang-radio label span {
    color: inherit !important;
}

.lang-radio label:hover {
    border-color: var(--accent-mint) !important;
}

.lang-radio label.selected,
.lang-radio label:has(input:checked) {
    background: var(--ink-primary) !important;
    border-color: var(--ink-primary) !important;
    color: #FFFFFF !important;
}

.lang-radio label:has(input:focus-visible) {
    box-shadow: var(--ring);
}

/* ---------- Question input ---------- */
.input-row {
    align-items: stretch !important;
    gap: 8px !important;
}

.input-box textarea {
    background: var(--bg-subtle) !important;
    border: 1px solid #E2E5E9 !important;
    border-radius: 14px !important;
    color: var(--ink-primary) !important;
    font-size: 14px !important;
    line-height: 1.5 !important;
}

.input-box textarea:focus {
    border-color: var(--accent-mint) !important;
    background: #FFFFFF !important;
}

button.send-btn {
    background: var(--ink-primary) !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    border: none !important;
    padding: 10px 10px !important;
    min-height: 40px !important;
    transition: background-color 0.15s ease, color 0.15s ease !important;
}

button.send-btn:hover {
    background: var(--accent-mint) !important;
    color: var(--ink-primary) !important;
}

button.clear-btn {
    background: #F3F4F6 !important;
    color: #374151 !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 999px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    min-height: 40px !important;
    flex: 0 0 auto !important;
}

button.clear-btn:hover {
    background: #E5E7EB !important;
}

/* ---------- Sample questions ---------- */
.quick-q-label {
    font-size: 13px;
    font-weight: 600;
    color: var(--ink-secondary);
    margin: 10px 0 8px 0;
}

.quick-grid {
    display: grid !important;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)) !important;
    gap: 8px !important;
}

.quick-grid > * {
    min-width: 0 !important;
}

button.quick-q-btn {
    background: var(--bg-mint-soft) !important;
    color: var(--ink-primary) !important;
    border: 1px solid var(--border-mint) !important;
    border-radius: 14px !important;
    text-align: left !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    line-height: 1.4 !important;
    padding: 10px 14px !important;
    min-height: 48px !important;
    height: 100% !important;
    width: 100% !important;
    white-space: normal !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
    box-shadow: none !important;
}

button.quick-q-btn:hover {
    background: #E4F7EC !important;
    border-color: var(--accent-mint) !important;
}

/* ---------- Chat ---------- */
.chat-box {
    border: 1px solid #EEF1F4 !important;
    border-radius: 16px !important;
    background: var(--bg-subtle) !important;
    margin-top: 12px !important;
    padding: 4px !important;
    height: 380px !important;
    height: clamp(300px, 50dvh, 520px) !important;
}

.chat-box .message {
    font-size: 14px;
    line-height: 1.55;
}

.chat-box .message.bot {
    background: var(--bg-mint-tint) !important;
    border: 1px solid #D5F3E3 !important;
    border-radius: 16px !important;
    color: var(--ink-primary) !important;
}

.chat-box .message.user {
    background: var(--ink-primary) !important;
    border: 1px solid var(--ink-primary) !important;
    border-radius: 16px !important;
}

.chat-box .message.user,
.chat-box .message.user * {
    color: #FFFFFF !important;
}

/* ---------- Source passages ---------- */
.sources-summary {
    font-size: 12px;
    color: var(--ink-muted);
    margin: -4px 0 12px 0;
}

.source-card {
    background: #F5FBF8;
    border: 1px solid #D5F3E3;
    border-radius: 14px;
    margin-bottom: 10px;
    overflow: hidden;
}

.source-card > summary {
    position: relative;
    list-style: none;
    cursor: pointer;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 8px;
    min-height: 44px;
    padding: 11px 38px 11px 14px;
}

.source-card > summary::-webkit-details-marker {
    display: none;
}

.source-card > summary::after {
    content: "";
    position: absolute;
    right: 16px;
    top: 17px;
    width: 7px;
    height: 7px;
    border-right: 2px solid var(--ink-muted);
    border-bottom: 2px solid var(--ink-muted);
    transform: rotate(45deg);
    transition: transform 0.15s ease;
}

.source-card[open] > summary::after {
    top: 20px;
    transform: rotate(-135deg);
}

.source-id {
    flex: 1 1 auto;
    min-width: 0;
    font-weight: 700;
    font-size: 12.5px;
    color: var(--ink-primary);
    word-break: break-word;
}

.lang-chip {
    font-size: 10.5px;
    font-weight: 600;
    padding: 1px 8px;
    border-radius: 999px;
    background: #FFFFFF;
    border: 1px solid var(--border-mint);
    color: var(--ink-secondary);
    white-space: nowrap;
}

.sim-badge {
    background: #DDF5E8;
    color: var(--accent-mint-dark);
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
}

.sim-badge.low {
    background: #FEF3C7;
    color: var(--amber-ink);
}

.sim-meter {
    flex: 0 0 100%;
    height: 4px;
    border-radius: 999px;
    background: #DDEFE5;
    overflow: hidden;
}

.sim-meter > span {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: var(--accent-mint);
}

.sim-meter.low > span {
    background: #E0A526;
}

.source-body {
    padding: 0 14px 12px 14px;
}

.source-meta {
    font-size: 11.5px;
    color: var(--ink-secondary);
    margin-bottom: 8px;
    line-height: 1.45;
}

.source-meta span + span::before {
    content: "/";
    margin: 0 6px;
    opacity: 0.45;
}

.source-text {
    font-size: 12.5px;
    line-height: 1.5;
    color: #1F2937;
    background: #FFFFFF;
    padding: 9px 11px;
    border-radius: 10px;
    border: 1px solid #E6F4EC;
    overflow-wrap: anywhere;
}

.source-link {
    display: inline-block;
    margin-top: 8px;
    font-size: 12px;
    color: var(--accent-mint-dark);
    font-weight: 600;
    text-decoration: none;
}

.source-link:hover {
    text-decoration: underline;
}

.empty-sources {
    background: var(--bg-subtle);
    border: 1px dashed #D1D5DB;
    border-radius: 14px;
    padding: 22px 16px;
    text-align: center;
    color: var(--ink-muted);
    font-size: 13px;
    line-height: 1.5;
}

/* ---------- Tablet: stack the two panels ---------- */
@media (max-width: 900px) {
    .main-row > * {
        flex: 1 1 100% !important;
        min-width: 0 !important;
        width: 100% !important;
    }
}

/* ---------- Phone ---------- */
@media (max-width: 640px) {
    .gradio-container {
        padding: 10px !important;
        padding-bottom: calc(10px + env(safe-area-inset-bottom, 0px)) !important;
    }

    .top-header {
        border-radius: 18px;
        padding: 12px 14px;
    }

    .brand-badge {
        width: 36px;
        height: 36px;
        min-width: 36px;
    }

    .brand-badge svg {
        width: 18px;
        height: 18px;
    }

    .brand-title {
        font-size: 15px;
    }

    .brand-sub {
        font-size: 11px;
    }

    .status-pill {
        width: 100%;
        justify-content: center;
        font-size: 11.5px;
    }

    .safety-note {
        font-size: 12px;
        padding: 9px 12px;
        margin-bottom: 12px;
    }

    .card-panel {
        border-radius: 18px !important;
        padding: 14px !important;
    }

    .panel-title {
        font-size: 15.5px;
        margin-bottom: 10px;
    }

    /* Radio takes a full row, Clear sits underneath on the right */
    .controls-row > * {
        flex: 1 1 100% !important;
        min-width: 0 !important;
    }

    .controls-row > button.clear-btn {
        flex: 0 0 auto !important;
        margin-left: auto;
    }

    .lang-radio label {
        flex: 1 1 auto;
        justify-content: center;
    }

    /* Input stacks above a full-width send button; 16px stops iOS zooming on focus */
    .input-row {
        flex-wrap: wrap !important;
    }

    .input-row > * {
        flex: 1 1 100% !important;
        min-width: 0 !important;
    }

    .input-box textarea {
        font-size: 16px !important;
    }

    button.send-btn {
        width: 100% !important;
    }

    .quick-grid {
        grid-template-columns: 1fr !important;
    }

    .chat-box {
        height: 320px !important;
        height: clamp(280px, 46dvh, 420px) !important;
    }

    .chat-box .message {
        max-width: 94% !important;
    }

    .source-text {
        font-size: 13px;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition: none !important;
        animation: none !important;
    }
}
"""

ICON_HEART = (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 '
    "2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 "
    '3.78-3.4 6.86-8.55 11.54L12 21.35z"/></svg>'
)
ICON_INFO = (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 '
    '10-4.48 10-10S17.52 2 12 2zm1 15h-2v-6h2v6zm0-8h-2V7h2v2z"/></svg>'
)


def _accepted_kwargs(callable_, **kwargs) -> dict:
    """Drop keyword arguments the installed Gradio version does not support."""
    params = inspect.signature(callable_).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _noop():
    """'Leave this output unchanged' across Gradio versions."""
    return gr.skip() if hasattr(gr, "skip") else gr.update()


def _normalize_history(history) -> list:
    """Return history as a clean list of {'role', 'content'} dicts (messages format)."""
    out = []
    for item in history or []:
        if isinstance(item, dict) and "role" in item and "content" in item:
            out.append({"role": item["role"], "content": item["content"]})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            # Legacy [user, bot] pairs
            if item[0] is not None:
                out.append({"role": "user", "content": str(item[0])})
            if item[1] is not None:
                out.append({"role": "assistant", "content": str(item[1])})
    return out


def _append_turn(history: list, user_msg: str, bot_msg: str) -> list:
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": bot_msg})
    return history


def load_chunks_map():
    return {
        r["chunk_id"]: r
        for r in (json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip())
    }


def detect_query_language(text: str) -> str:
    low = text.lower()
    hausa_markers = {
        "wane", "wadanne", "mene", "minene", "yaya", "shin", "jariri", "jaririna",
        "ciki", "nono", "zazzabi", "numfashi", "asibiti", "mace", "uwa", "haihuwa",
        "kuma", "saboda", "ya kamata", "zan iya", "ina da",
    }
    en_markers = {
        "what", "when", "why", "how", "should", "baby", "newborn", "pregnant",
        "pregnancy", "breastfeeding", "fever", "bleeding", "clinic", "hospital",
    }
    words = set(re.findall(r"[a-zA-Z']+", low))
    has_ha = bool(words & hausa_markers) or any(phrase in low for phrase in ("ya kamata", "zan iya", "ina da"))
    has_en = bool(words & en_markers)
    if has_ha and has_en:
        return "mixed"
    if has_ha:
        return "ha"
    return "en"


def render_sources_html(passage_ids, scores, chunks, abstained=False):
    if not passage_ids:
        return (
            '<div class="empty-sources">'
            'Passages used for each answer appear here.<br>'
            'Ask a question, or tap a sample question, to see them.'
            '</div>'
        )

    banner = ""
    if abstained:
        banner = (
            '<div style="background:#FEF3C7;border:1px solid #FDE68A;color:#92400E;'
            'padding:8px 12px;border-radius:12px;font-size:12px;margin-bottom:10px;">'
            '<strong>Abstained:</strong> Retrieved passages did not meet confidence/coverage criteria.'
            '</div>'
        )

    n = len(passage_ids)
    top = max(scores) if scores else 0.0
    summary = (
        f'<div class="sources-summary">{n} passage{"s" if n != 1 else ""} retrieved, '
        f'top similarity {top:.2f}</div>'
    )

    cards = [banner, summary]
    for i, (cid, sc) in enumerate(zip(passage_ids, scores), start=1):
        ch = chunks.get(cid)
        if ch is None:
            continue
        lang_tag = "Hausa" if ch.get("language") == "ha" else "English"
        source = html.escape(str(ch.get("source_id", "unknown")))
        publisher = html.escape(str(ch.get("publisher", "")))
        heading = html.escape(str(ch.get("heading_path") or ch.get("heading") or ""))
        updated = html.escape(str(ch.get("doc_updated", "")))
        url = str(ch.get("url", "")).strip()
        snippet = html.escape(ch["text"][:420] + ("..." if len(ch["text"]) > 420 else ""))
        meta_parts = [p for p in [source, publisher, heading, f"Updated {updated}" if updated else ""] if p]
        meta = "".join(f"<span>{p}</span>" for p in meta_parts)
        safe_url = html.escape(url) if url.startswith(("http://", "https://")) else ""
        link_html = (
            f'<a class="source-link" href="{safe_url}" target="_blank" rel="noopener noreferrer">'
            'View original source ↗</a>'
            if safe_url else ""
        )
        level = "" if sc >= FROZEN_MIN_SCORE else " low"
        pct = max(0.0, min(100.0, sc * 100))
        open_attr = " open" if i == 1 else ""
        cards.append(
            f'<details class="source-card"{open_attr}>'
            f'  <summary>'
            f'    <span class="source-id">[{i}] {html.escape(cid)}</span>'
            f'    <span class="lang-chip">{lang_tag}</span>'
            f'    <span class="sim-badge{level}">Sim {sc:.3f}</span>'
            f'    <span class="sim-meter{level}"><span style="width:{pct:.0f}%"></span></span>'
            f'  </summary>'
            f'  <div class="source-body">'
            f'    <div class="source-meta">{meta}</div>'
            f'    <div class="source-text">{snippet}</div>'
            f'    {link_html}'
            f'  </div>'
            f'</details>'
        )
    return "\n".join(cards)


def build_demo(model_key: str, retriever_key: str):
    chunks = load_chunks_map()
    vectors, ids, index = load_index(INDEX_DIR / retriever_key)
    embedder = Embedder(retriever_key, index_dir=INDEX_DIR / retriever_key)
    tok, model = load_model(model_key)

    def respond(question: str, lang_choice: str, history: list):
        """Generator: yields (question_box, chat_history, sources_html) as work progresses."""
        q = (question or "").strip()
        history = _normalize_history(history)
        if not q:
            yield _noop(), history, _noop()
            return

        q_vec = embedder.encode_queries([q])
        scores, idx = search(vectors, index, q_vec, FROZEN_K)
        top_scores = [float(s) for s in scores[0]]
        passage_ids = [ids[i] for i in idx[0] if 0 <= i < len(ids)]

        if lang_choice == "English (en)":
            is_en = True
        elif lang_choice == "Hausa (ha)":
            is_en = False
        else:
            is_en = detect_query_language(q) == "en"

        lang_rule = "Write the answer in English." if is_en else "Write the answer in Hausa."

        if not top_scores or top_scores[0] < FROZEN_MIN_SCORE:
            sim_val = top_scores[0] if top_scores else 0.0
            reply = (
                "I cannot find a reliable answer to this question in the verified health materials "
                f"(top similarity {sim_val:.3f} < {FROZEN_MIN_SCORE:.2f}). "
                "Please consult a qualified health worker or visit a health facility."
                if is_en
                else "Ban sami amsa mai tabbas ga wannan tambaya a cikin bayanan lafiya da ke akwai ba "
                f"(maki {sim_val:.3f} < {FROZEN_MIN_SCORE:.2f}). "
                "Da fatan za a tuntuɓi ma'aikacin lafiya ko a je cibiyar lafiya mafi kusa."
            )
            _append_turn(history, q, reply)
            yield "", history, render_sources_html(passage_ids, top_scores, chunks, abstained=True)
            return

        # Show the question and the retrieved passages right away; generation can take a while.
        pending = (
            "Reading the verified sources…"
            if is_en
            else "Ina duba bayanan lafiya da ke akwai…"
        )
        pending_history = _append_turn(list(history), q, pending)
        yield "", pending_history, render_sources_html(passage_ids, top_scores, chunks)

        numbered_passages = "\n".join(
            f"[{i}] {chunks[cid]['text'][:1200]}" for i, cid in enumerate(passage_ids, start=1) if cid in chunks
        )
        prompt = PROMPT.format(language_rule=lang_rule, passages=numbered_passages, question=q)
        raw_answer = generate(tok, model, prompt, max_new_tokens=300)

        if "NOT_COVERED" in raw_answer.upper():
            reply = (
                "I cannot find a direct answer to this question in the available health sources. "
                "Please consult a qualified health worker."
                if is_en
                else "Bayanan da ke cikin wannan tsari ba su amsa wannan tambaya kai tsaye ba. "
                "Da fatan za a tuntuɓi ma'aikacin lafiya."
            )
            _append_turn(history, q, reply)
            yield "", history, render_sources_html(passage_ids, top_scores, chunks, abstained=True)
            return

        _append_turn(history, q, raw_answer)
        yield "", history, render_sources_html(passage_ids, top_scores, chunks, abstained=False)

    def make_sample_handler(idx: int):
        # A real generator function (not a lambda) so Gradio streams its yields.
        def handler(lang, hist):
            yield from respond(DEFAULT_QUESTIONS[idx][0], lang, hist)

        return handler

    def clear_chat():
        return "", [], render_sources_html([], [], chunks)

    # Newer Gradio moved css/js from gr.Blocks(...) to launch(...); support both.
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {"title": "Maternal Health Bilingual Assistant"}
    launch_kwargs = {}
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    else:
        launch_kwargs["css"] = CUSTOM_CSS
    if "js" in blocks_params:
        blocks_kwargs["js"] = FORCE_LIGHT_JS
    elif "js" in inspect.signature(gr.Blocks.launch).parameters:
        launch_kwargs["js"] = FORCE_LIGHT_JS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            '<div class="top-header">'
            '  <div class="brand-wrap">'
            f'    <div class="brand-badge">{ICON_HEART}</div>'
            '    <div>'
            '      <div class="brand-title">Maternal &amp; Newborn Health Assistant</div>'
            '      <div class="brand-sub">Grounded Hausa–English health information from WHARC, Hesperian and WHO</div>'
            '    </div>'
            '  </div>'
            f'  <div class="status-pill"><span class="status-dot"></span>bge-m3 + {html.escape(model_key)} (4-bit)</div>'
            '</div>'
            '<div class="safety-note" role="note">'
            f'  {ICON_INFO}'
            '  <div>'
            '    <p>General health information from verified sources. It does not replace a health worker. '
            'If someone is unwell, go to the nearest health facility.</p>'
            '    <p>Bayani ne kawai, ba ya maye gurbin ma\'aikacin lafiya. '
            'Idan akwai rashin lafiya, a je cibiyar lafiya mafi kusa.</p>'
            '  </div>'
            '</div>'
        )

        with gr.Row(equal_height=False, elem_classes=["main-row"]):
            # Left / main pane: reply language -> question -> sample questions -> chat
            with gr.Column(scale=7, min_width=320, elem_classes=["card-panel"]):
                gr.HTML('<div class="panel-title">Health Assistant <small>Ask in Hausa or English</small></div>')

                with gr.Row(elem_classes=["controls-row"]):
                    lang_radio = gr.Radio(
                        choices=["Auto", "Hausa (ha)", "English (en)"],
                        value="Auto",
                        label="Reply Language",
                        scale=4,
                        elem_classes=["lang-radio"],
                    )
                    clear_btn = gr.Button("Clear chat", elem_classes=["clear-btn"], scale=1)

                with gr.Row(elem_classes=["input-row"]):
                    question_input = gr.Textbox(
                        placeholder="Ask a maternal or newborn health question in Hausa or English...",
                        show_label=False,
                        lines=2,
                        max_lines=5,
                        scale=5,
                        elem_classes=["input-box"],
                    )
                    send_btn = gr.Button("Ask assistant", elem_classes=["send-btn"], scale=1)

                gr.HTML('<div class="quick-q-label">Try a sample question</div>')
                with gr.Row(elem_classes=["quick-grid"]):
                    q1_btn = gr.Button(DEFAULT_QUESTIONS[0][0], elem_classes=["quick-q-btn"])
                    q2_btn = gr.Button(DEFAULT_QUESTIONS[1][0], elem_classes=["quick-q-btn"])
                    q3_btn = gr.Button(DEFAULT_QUESTIONS[2][0], elem_classes=["quick-q-btn"])

                # Messages format is the only format in current Gradio; older versions need type="messages".
                chatbot = gr.Chatbot(
                    **_accepted_kwargs(
                        gr.Chatbot.__init__,
                        value=[],
                        type="messages",
                        height=380,
                        show_label=False,
                        placeholder=CHAT_PLACEHOLDER,
                        elem_classes=["chat-box"],
                    )
                )

            # Right pane: retrieved source passages
            with gr.Column(scale=4, min_width=300, elem_classes=["card-panel"]):
                gr.HTML('<div class="panel-title">Source passages <small>Citations for the answer</small></div>')
                sources_panel = gr.HTML(value=render_sources_html([], [], chunks))

        # Wire interactions. The pending message acts as the progress indicator,
        # so Gradio's own overlay is hidden.
        outputs = [question_input, chatbot, sources_panel]
        send_btn.click(
            fn=respond,
            inputs=[question_input, lang_radio, chatbot],
            outputs=outputs,
            show_progress="hidden",
        )
        question_input.submit(
            fn=respond,
            inputs=[question_input, lang_radio, chatbot],
            outputs=outputs,
            show_progress="hidden",
        )
        clear_btn.click(fn=clear_chat, inputs=[], outputs=outputs)

        # Sample questions respect the current language setting
        for btn, idx in ((q1_btn, 0), (q2_btn, 1), (q3_btn, 2)):
            btn.click(
                fn=make_sample_handler(idx),
                inputs=[lang_radio, chatbot],
                outputs=outputs,
                show_progress="hidden",
            )

    demo._launch_kwargs = launch_kwargs
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="natlas-8b", choices=list(MODELS))
    ap.add_argument("--retriever", default="bge-m3")
    ap.add_argument("--share", action="store_true", help="Create public Gradio share link (useful in Colab)")
    args = ap.parse_args()

    demo = build_demo(args.model, args.retriever)
    launch_kwargs = getattr(demo, "_launch_kwargs", {})
    demo.launch(share=args.share, **launch_kwargs)


if __name__ == "__main__":
    main()
