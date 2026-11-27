"""
retrieve_eval.py  -  score retrieval alone (no generation) on the evaluation questions

Run from the project root, after src/embed_index.py:
    python src/retrieve_eval.py                          dev split, every model that has an index
    python src/retrieve_eval.py --models e5-base labse   chosen models only
    python src/retrieve_eval.py --split test --final     TEST split: run once, after settings are frozen

Reads   : eval/questions.json, data/processed/chunks.jsonl, data/index/<model>/
Writes  : eval/results/<split>_retrieval_summary.csv     one row per model x language group
          eval/results/<split>_retrieval_per_question.csv   rank of the first correct chunk, top-3 hits

Metrics (answerable questions only)
  recall@k   share of questions with a correct chunk in the top k
  MRR@10     mean of 1 / rank of the first correct chunk (0 if not in the top 10)
Two views of "correct":
  any-language   any chunk in gold_chunk_ids (a Hausa chunk or its English twin)
  same-language  only gold chunks in the query's language; the stricter test. Mixed Hausa-English queries
                 are left out of this view (their English words make English chunks fair matches), so its
                 ALL row covers Hausa and English queries only
Extra columns
  top1_same_lang   share of queries whose top result is in the query's language (language bias)
Unanswerable questions are not scored here. Their top-1 similarity is printed so you can see how far it
separates from answerable ones; the abstention threshold itself is set later, on dev only.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from embed_index import CHUNKS, INDEX_DIR, MODELS, Embedder

QUESTIONS = Path("eval/questions.json")
RESULTS = Path("eval/results")
KS = (1, 3, 5, 10)
GROUPS = ("ha", "en", "mixed", "ALL")


def first_rank(ranked_ids, gold):
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in gold:
            return rank
    return None


def search(vectors, index, queries, k):
    if index is not None:
        scores, idx = index.search(queries, k)
    else:  # numpy fallback when faiss is not installed
        sims = queries @ vectors.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        scores = np.take_along_axis(sims, idx, axis=1)
    return scores, idx


def load_index(model_dir):
    vectors = np.load(model_dir / "embeddings.npy")
    ids = json.loads((model_dir / "ids.json").read_text(encoding="utf-8"))
    index = None
    try:
        import faiss
        if (model_dir / "faiss.index").exists():
            index = faiss.read_index(str(model_dir / "faiss.index"))
    except ImportError:
        pass
    return vectors, ids, index


def score_model(key, questions, chunks):
    model_dir = INDEX_DIR / key
    vectors, ids, index = load_index(model_dir)
    embedder = Embedder(key, index_dir=model_dir)
    texts = [q["question"] for q in questions]
    scores, idx = search(vectors, index, embedder.encode_queries(texts), max(KS))
    per_q = []
    for q, sc, ix in zip(questions, scores, idx):
        ranked = [ids[i] for i in ix]
        qlang = "ha" if q["query_language"] in ("ha", "mixed") else "en"
        row = {"model": key, "id": q["id"], "type": q["type"], "query_language": q["query_language"],
               "question": q["question"], "top1_score": round(float(sc[0]), 4),
               "top1_same_lang": chunks[ranked[0]]["language"] == qlang,
               "top3": " | ".join(f"{c} ({s:.2f})" for c, s in zip(ranked[:3], sc[:3]))}
        if q["type"] == "answerable":
            row["rank_any"] = first_rank(ranked, set(q["gold_chunk_ids"]))
            row["rank_same"] = first_rank(ranked, set(q["gold_same_language_ids"]))
        per_q.append(row)
    return per_q


def aggregate(per_q, group, rank_key):
    rows = [r for r in per_q if r["type"] == "answerable" and (group == "ALL" or r["query_language"] == group)]
    if rank_key == "rank_same":  # mixed queries contain English words, so English chunks are fair matches
        if group == "mixed":
            return None
        rows = [r for r in rows if r["query_language"] != "mixed"]
    if not rows:
        return None
    out = {"n": len(rows)}
    for k in KS:
        out[f"R@{k}"] = sum(1 for r in rows if r[rank_key] is not None and r[rank_key] <= k) / len(rows)
    out["MRR@10"] = sum(1 / r[rank_key] for r in rows if r[rank_key] is not None) / len(rows)
    out["top1_same_lang"] = sum(r["top1_same_lang"] for r in rows) / len(rows)
    return out


def print_table(title, summary, rank_key):
    print(f"\n{title}")
    print(f"{'model':<12}{'group':<7}{'n':>3}  " + "  ".join(f"{'R@' + str(k):>5}" for k in KS) + f"  {'MRR':>5}  {'top1 same-lang':>14}")
    for model, groups in summary.items():
        for g in GROUPS:
            a = groups[rank_key].get(g)
            if a:
                print(f"{model:<12}{g:<7}{a['n']:>3}  " + "  ".join(f"{a['R@' + str(k)]:>5.2f}" for k in KS)
                      + f"  {a['MRR@10']:>5.2f}  {a['top1_same_lang']:>14.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--final", action="store_true", help="required for the test split")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("The test split is for the final report only. Freeze your settings, then add --final.")

    questions = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["split"] == args.split]
    chunks = {r["chunk_id"]: r for r in (json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip())}
    available = [p.name for p in sorted(INDEX_DIR.iterdir()) if (p / "embeddings.npy").exists()] if INDEX_DIR.exists() else []
    models = args.models or available
    if not models:
        raise SystemExit("No indexes found. Run: python src/embed_index.py")
    print(f"Split: {args.split} | {len(questions)} questions "
          f"({sum(q['type'] == 'answerable' for q in questions)} answerable) | models: {', '.join(models)}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary, all_rows = {}, []
    for key in models:
        per_q = score_model(key, questions, chunks)
        all_rows += per_q
        summary[key] = {rk: {g: aggregate(per_q, g, rk) for g in GROUPS} for rk in ("rank_any", "rank_same")}
        ans = [r["top1_score"] for r in per_q if r["type"] == "answerable"]
        una = [r["top1_score"] for r in per_q if r["type"] == "unanswerable"]
        if una:
            print(f"{key}: mean top-1 similarity, answerable {np.mean(ans):.3f} vs unanswerable {np.mean(una):.3f}")

    print_table("Any-language gold (a Hausa chunk or its English twin counts)", summary, "rank_any")
    print_table("Same-language gold (only chunks in the query's language count)", summary, "rank_same")

    with (RESULTS / f"{args.split}_retrieval_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "gold_view", "group", "n"] + [f"R@{k}" for k in KS] + ["MRR@10", "top1_same_lang"])
        for model, groups in summary.items():
            for view, rk in (("any-language", "rank_any"), ("same-language", "rank_same")):
                for g in GROUPS:
                    a = groups[rk].get(g)
                    if a:
                        w.writerow([model, view, g, a["n"]] + [round(a[f"R@{k}"], 3) for k in KS]
                                   + [round(a["MRR@10"], 3), round(a["top1_same_lang"], 3)])
    cols = ["model", "id", "type", "query_language", "question", "rank_any", "rank_same", "top1_score", "top1_same_lang", "top3"]
    with (RESULTS / f"{args.split}_retrieval_per_question.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    # quick error analysis: the questions each model misses (not in the top 5)
    for key in models:
        misses = [r for r in all_rows if r["model"] == key and r["type"] == "answerable"
                  and (r["rank_any"] is None or r["rank_any"] > 5)]
        if misses:
            print(f"\n{key}: {len(misses)} answerable questions with no correct chunk in the top 5")
            for r in misses[:8]:
                print(f"  {r['id']} [{r['query_language']}] {r['question'][:60]} -> {r['top3'].split(' | ')[0]}")
    print(f"\nWrote {RESULTS}/{args.split}_retrieval_summary.csv and {args.split}_retrieval_per_question.csv")


if __name__ == "__main__":
    main()
