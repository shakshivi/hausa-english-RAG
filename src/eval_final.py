"""
eval_final.py - Frozen Phase 3 & Phase 4 evaluation on the TEST split (COEN872 Case Study 9)

Run ONCE after freezing retriever (`bge-m3`), top-k (`k=3`), similarity threshold (`--min-score`),
and generator (`natlas-8b` or `gemma4-12b`):

    python src/retrieve_eval.py --split test --models bge-m3 --final
    python src/eval_final.py --model natlas-8b --retriever bge-m3 --k 3 --min-score 0.60

Outputs:
  - eval/results/test_generation_outputs.jsonl
  - eval/results/test_scoring_sheet.csv   (for human/Hausa-reader grading & report screenshots)
  - eval/results/test_auto_summary.csv    (abstention accuracy, false refusals, English leakage, latency)
"""
import argparse
import csv
import json
import time
from pathlib import Path

from embed_index import CHUNKS, INDEX_DIR, Embedder
from model_bakeoff import MODELS, build_prompt, english_share, free_memory, generate, load_model
from retrieve_eval import load_index, search

QUESTIONS = Path("eval/questions.json")
RESULTS = Path("eval/results")


def load_split(split: str):
    qs = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["split"] == split]
    chunks = {
        r["chunk_id"]: r
        for r in (json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    return qs, chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--model", default="natlas-8b", choices=list(MODELS))
    ap.add_argument("--retriever", default="bge-m3")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument(
        "--min-score",
        type=float,
        default=0.60,
        help="Dev-calibrated top-1 cosine similarity gate (dev min answerable=0.6157, max unanswerable=0.5973)",
    )
    ap.add_argument("--max-new-tokens", type=int, default=300)
    args = ap.parse_args()

    qs, chunks = load_split(args.split)
    vectors, ids, index = load_index(INDEX_DIR / args.retriever)
    emb = Embedder(args.retriever, index_dir=INDEX_DIR / args.retriever)
    scores, idx = search(vectors, index, emb.encode_queries([q["question"] for q in qs]), args.k)
    del emb
    free_memory()

    tok, model = load_model(args.model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_jsonl = RESULTS / f"{args.split}_generation_outputs.jsonl"
    out_csv = RESULTS / f"{args.split}_scoring_sheet.csv"
    out_sum = RESULTS / f"{args.split}_auto_summary.csv"

    rows = []
    with out_jsonl.open("w", encoding="utf-8") as jf:
        for q, sc, ix in zip(qs, scores, idx):
            top1 = float(sc[0])
            passage_ids = [ids[i] for i in ix]
            t0 = time.time()
            if top1 < args.min_score:
                raw_answer = "NOT_COVERED"
                abstained = True
                abstain_reason = f"similarity_gate ({top1:.4f} < {args.min_score})"
            else:
                raw_answer = generate(tok, model, build_prompt(q, passage_ids, chunks), args.max_new_tokens)
                abstained = "NOT_COVERED" in raw_answer.upper()
                abstain_reason = "model_not_covered" if abstained else ""
            elapsed = round(time.time() - t0, 2)

            formatted_passages = "\n".join(
                f"[{i}] ({chunks[c].get('source_id', 'unknown')} | {chunks[c].get('language', 'unknown')}) {chunks[c]['text'][:1000]}"
                for i, c in enumerate(passage_ids, 1)
            )

            rec = {
                "split": args.split,
                "model": args.model,
                "retriever": args.retriever,
                "question_id": q["id"],
                "query_language": q["query_language"],
                "type": q["type"],
                "question": q["question"],
                "expected_key_facts": " | ".join(q.get("expected_key_facts", [])),
                "top1_score": round(top1, 4),
                "passage_ids": passage_ids,
                "passages": formatted_passages,
                "answer": raw_answer,
                "auto_abstained": abstained,
                "abstain_reason": abstain_reason,
                "auto_english_share": 0.0 if abstained else english_share(raw_answer),
                "seconds": elapsed,
            }
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows.append(rec)
            print(f"{q['id']} [{q['query_language']}|{q['type']}] top1={top1:.3f} abstain={abstained} ({elapsed}s)")

    del model, tok
    free_memory()

    cols = [
        "question_id", "query_language", "type", "question", "expected_key_facts",
        "top1_score", "passages", "answer", "auto_abstained", "abstain_reason",
        "auto_english_share", "faithfulness (0-2)", "language_quality (1-5)",
        "key_facts_covered", "notes",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    ans_rows = [r for r in rows if r["type"] == "answerable"]
    una_rows = [r for r in rows if r["type"] == "unanswerable"]
    ha_ans = [r for r in ans_rows if r["query_language"] != "en" and not r["auto_abstained"]]

    summary = {
        "split": args.split,
        "model": args.model,
        "retriever": args.retriever,
        "k": args.k,
        "min_score": args.min_score,
        "total_questions": len(rows),
        "answerable_n": len(ans_rows),
        "false_refusals": sum(1 for r in ans_rows if r["auto_abstained"]),
        "unanswerable_n": len(una_rows),
        "unanswerable_abstained": sum(1 for r in una_rows if r["auto_abstained"]),
        "mean_english_share_ha_mixed": round(
            sum(r["auto_english_share"] for r in ha_ans) / len(ha_ans), 4
        ) if ha_ans else 0.0,
        "mean_latency_s": round(sum(r["seconds"] for r in rows) / len(rows), 2) if rows else 0.0,
    }
    with out_sum.open("w", encoding="utf-8-sig", newline="") as sf:
        w = csv.DictWriter(sf, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    print("\n=== Auto Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\nSaved:")
    print(f"  {out_jsonl}")
    print(f"  {out_csv}")
    print(f"  {out_sum}")


if __name__ == "__main__":
    main()
