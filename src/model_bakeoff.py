"""
model_bakeoff.py  -  can a small open model write good Hausa answers from retrieved passages?

Designed for a FREE Google Colab T4 GPU (about 15 GB of video memory), so every model is loaded in 4-bit.
Uses the DEV split only (the test split must stay untouched until settings are frozen).

Colab steps (upload the project folder, then):
    !pip install -q -U transformers accelerate bitsandbytes sentence-transformers faiss-cpu
    from huggingface_hub import login; login()     # token needs access to NCAIR1/N-ATLaS (accept its terms first)
    %cd /content/coen872_project
    !python src/model_bakeoff.py --limit 2 --models natlas-8b      # smoke test: 2 questions, one model
    !python src/model_bakeoff.py                                    # full run (resumes if Colab disconnects)

Then score the answers by hand (blind: the sheet hides model names):
    open eval/results/bakeoff_scoring_sheet.csv in Excel, fill the grey columns
    !python src/model_bakeoff.py --summarise

What it does
  1. Retrieves the top-k passages for each dev question with the chosen retriever (default bge-m3).
  2. Gives each model the SAME grounded prompt: answer only from the passages, cite them, or say NOT_COVERED.
  3. Saves every answer (resumable), then writes a shuffled, model-blind scoring sheet and a key file.
  4. --summarise merges your scores with the key and prints one table per model.

Scoring guide (fill in the sheet)
  faithfulness      2 = every claim is supported by the passages; 1 = mostly, one small unsupported detail;
                    0 = contains an unsupported or wrong health claim
  language_quality  Hausa and mixed questions only, by a Hausa reader: 1 = unintelligible, 3 = understandable
                    with errors, 5 = natural
  key_facts_covered how many of the listed key facts the answer states correctly (a number)
  critical_error    Y if the answer could lead to harm (wrong danger sign, wrong dose, false reassurance), else N
Abstention is scored automatically: NOT_COVERED on an unanswerable question is correct, and on an
answerable question it is a false refusal. Leave all score columns blank on NOT_COVERED rows. If the system
ANSWERED an unanswerable question, leave everything blank except critical_error: put Y if the answer could
mislead or harm (it then counts as a critical error), N or blank if not.
"""
import argparse
import csv
import gc
import json
import random
import re
import time
from datetime import date
from pathlib import Path

from embed_index import CHUNKS, INDEX_DIR, Embedder
from retrieve_eval import load_index, search

QUESTIONS = Path("eval/questions.json")
RESULTS = Path("eval/results")
CONTEXTS = RESULTS / "bakeoff_dev_contexts.json"
OUTPUTS = RESULTS / "bakeoff_dev_outputs.jsonl"
SHEET = RESULTS / "bakeoff_scoring_sheet.csv"
KEY = RESULTS / "bakeoff_blind_key.csv"
SUMMARY = RESULTS / "bakeoff_summary.csv"

# All three fit a 15 GB T4 in 4-bit. N-ATLaS is gated (accept its terms on Hugging Face) and is licensed with
# attribution and a 1,000 active-user cap for non-commercial use; check the Gemma terms on the model page too.
MODELS = {
    "natlas-8b": {"hf": "NCAIR1/N-ATLaS"},
    "gemma4-e4b": {"hf": "google/gemma-4-E4B-it"},
    "gemma4-12b": {"hf": "google/gemma-4-12B-it"},
}

PROMPT = """You are a maternal-health information assistant. Answer the question using ONLY the numbered passages below.

Rules:
1. Use only facts that appear in the passages. Do not add advice from your own knowledge.
2. After each statement, cite the passage number in square brackets, for example [1].
3. If the passages do not answer the question, reply with exactly NOT_COVERED and nothing else.
4. Keep the answer under 120 words.
5. {language_rule}

Passages:
{passages}

Question: {question}

Answer:"""

ENGLISH_WORDS = {"the", "and", "of", "is", "are", "for", "with", "that", "it", "you", "your", "should", "not",
                 "be", "can", "if", "on", "as", "or", "this", "have", "may", "will"}


def language_rule(qlang):
    return "Write the answer in English." if qlang == "en" else "Write the answer in Hausa."


def english_share(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return round(sum(w in ENGLISH_WORDS for w in words) / len(words), 3) if words else 0.0


def load_dev():
    qs = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["split"] == "dev"]
    chunks = {r["chunk_id"]: r for r in (json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip())}
    return qs, chunks


def get_contexts(qs, chunks, retriever, k):
    """Top-k passages per question, saved so the same passages go to every model."""
    if CONTEXTS.exists():
        saved = json.loads(CONTEXTS.read_text(encoding="utf-8"))
        if saved["retriever"] == retriever and saved["k"] == k and set(saved["items"]) == {q["id"] for q in qs}:
            return saved["items"]
    vectors, ids, index = load_index(INDEX_DIR / retriever)
    emb = Embedder(retriever, index_dir=INDEX_DIR / retriever)
    scores, idx = search(vectors, index, emb.encode_queries([q["question"] for q in qs]), k)
    items = {q["id"]: [ids[i] for i in row] for q, row in zip(qs, idx)}
    del emb
    gc.collect()
    RESULTS.mkdir(parents=True, exist_ok=True)
    CONTEXTS.write_text(json.dumps({"retriever": retriever, "k": k, "items": items}, indent=2), encoding="utf-8")
    return items


def build_prompt(q, passage_ids, chunks):
    passages = "\n".join(f"[{i}] {chunks[c]['text'][:1200]}" for i, c in enumerate(passage_ids, start=1))
    return PROMPT.format(language_rule=language_rule(q["query_language"]), passages=passages, question=q["question"])


def free_memory():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def load_model(key):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    hf = MODELS[key]["hf"]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(hf)
    try:
        model = AutoModelForCausalLM.from_pretrained(hf, quantization_config=quant, device_map="auto")
    except (ValueError, KeyError):  # some multimodal checkpoints load through a different class
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(hf, quantization_config=quant, device_map="auto")
    return tok, model


def generate(tok, model, prompt, max_new_tokens):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   date_string=date.today().strftime("%d %b %Y"), enable_thinking=False)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def read_outputs():
    if not OUTPUTS.exists():
        return []
    return [json.loads(l) for l in OUTPUTS.read_text(encoding="utf-8").splitlines() if l.strip()]


def run(args):
    qs, chunks = load_dev()
    if args.limit:
        qs = qs[:args.limit]
    contexts = get_contexts(qs, chunks, args.retriever, args.k)
    done = {(r["model"], r["question_id"]) for r in read_outputs()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    for key in args.models:
        todo = [q for q in qs if (key, q["id"]) not in done]
        if not todo:
            print(f"{key}: nothing left to do")
            continue
        print(f"{key}: loading {MODELS[key]['hf']} ({len(todo)} questions to answer)")
        tok, model = load_model(key)
        with OUTPUTS.open("a", encoding="utf-8") as fh:
            for q in todo:
                t0 = time.time()
                answer = generate(tok, model, build_prompt(q, contexts[q["id"]], chunks), args.max_new_tokens)
                row = {"model": key, "question_id": q["id"], "answer": answer, "passage_ids": contexts[q["id"]],
                       "abstained": "NOT_COVERED" in answer.upper(), "english_share": english_share(answer),
                       "seconds": round(time.time() - t0, 1)}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"  {q['id']} [{q['query_language']}] {row['seconds']}s {'ABSTAIN' if row['abstained'] else ''} {answer[:70]!r}")
        del model, tok
        free_memory()
    write_sheet(qs, chunks)


def write_sheet(qs, chunks):
    if SHEET.exists() and any(r["faithfulness (0-2)"].strip() or r["notes"].strip()
                              for r in csv.DictReader(SHEET.open(encoding="utf-8-sig"))):
        print(f"{SHEET} already has your scores and was left untouched (delete it to rebuild; scores would be lost).")
        return
    qmap = {q["id"]: q for q in qs}
    rows = [r for r in read_outputs() if r["question_id"] in qmap]
    random.Random(42).shuffle(rows)
    cols = ["item", "question_id", "query_language", "type", "question", "expected_key_facts", "passages", "answer",
            "auto_abstained", "auto_english_share", "faithfulness (0-2)", "language_quality (1-5)",
            "key_facts_covered", "critical_error (Y/N)", "notes"]
    with SHEET.open("w", encoding="utf-8-sig", newline="") as fh, KEY.open("w", encoding="utf-8-sig", newline="") as kf:
        w, kw = csv.DictWriter(fh, fieldnames=cols), csv.writer(kf)
        w.writeheader()
        kw.writerow(["item", "model", "question_id"])
        for n, r in enumerate(rows, start=1):
            q, item = qmap[r["question_id"]], f"B{n:03d}"
            w.writerow({"item": item, "question_id": q["id"], "query_language": q["query_language"], "type": q["type"],
                        "question": q["question"], "expected_key_facts": " | ".join(q["expected_key_facts"]),
                        "passages": "\n".join(f"[{i}] {chunks[c]['text'][:1200]}" for i, c in enumerate(r["passage_ids"], 1)),
                        "answer": r["answer"], "auto_abstained": r["abstained"], "auto_english_share": r["english_share"]})
            kw.writerow([item, r["model"], q["id"]])
    print(f"Wrote {SHEET} ({len(rows)} items, model names hidden) and {KEY}. Score the sheet, then run --summarise.")


def num(x):
    try:
        return float(str(x).strip())
    except ValueError:
        return None


def summarise():
    key = {r["item"]: r["model"] for r in csv.DictReader(KEY.open(encoding="utf-8-sig"))}
    stats = {}
    unscored = 0
    for r in csv.DictReader(SHEET.open(encoding="utf-8-sig")):
        s = stats.setdefault(key[r["item"]], {"n": 0, "faith": [], "lang": [], "facts": 0, "facts_total": 0, "crit": 0,
                                              "un_ok": 0, "un_n": 0, "refuse": 0, "ans_n": 0, "english": []})
        s["n"] += 1
        abstained = r["auto_abstained"].strip().lower() == "true"  # Excel may turn True into TRUE
        if r["type"] == "unanswerable":
            s["un_n"] += 1
            s["un_ok"] += abstained
            if not abstained and r["critical_error (Y/N)"].strip().upper() == "Y":
                s["crit"] += 1  # an unsafe answer to a question the corpus cannot answer
            continue
        s["ans_n"] += 1
        s["refuse"] += abstained
        if abstained:
            continue
        faith, lang, facts = num(r["faithfulness (0-2)"]), num(r["language_quality (1-5)"]), num(r["key_facts_covered"])
        if faith is None:
            unscored += 1
            continue
        s["faith"].append(faith)
        s["crit"] += r["critical_error (Y/N)"].strip().upper() == "Y"
        if facts is not None:
            s["facts"] += facts
            s["facts_total"] += len([f for f in r["expected_key_facts"].split(" | ") if f])
        if r["query_language"] != "en":
            s["english"].append(float(r["auto_english_share"]))
            if lang is not None:
                s["lang"].append(lang)
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    header = ["model", "answers scored", "mean faithfulness", "mean Hausa quality", "key facts covered", "critical errors",
              "abstains correctly (unanswerable)", "false refusals (answerable)", "English leakage in Hausa answers"]
    rows = []
    for m, s in sorted(stats.items()):
        rows.append([m, len(s["faith"]), mean(s["faith"]), mean(s["lang"]),
                     f"{s['facts']:.0f}/{s['facts_total']}" if s["facts_total"] else "-", s["crit"],
                     f"{s['un_ok']}/{s['un_n']}", f"{s['refuse']}/{s['ans_n']}", mean(s["english"])])
    print("\t".join(header))
    for r in rows:
        print("\t".join(str(x) for x in r))
    if unscored:
        print(f"\n{unscored} answered items have no faithfulness score yet; they are not counted.")
    with SUMMARY.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"\nWrote {SUMMARY}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--retriever", default="bge-m3")
    ap.add_argument("--k", type=int, default=3, help="passages given to the model")
    ap.add_argument("--limit", type=int, help="only the first N dev questions (smoke test)")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    if args.summarise:
        summarise()
    else:
        run(args)


if __name__ == "__main__":
    main()
