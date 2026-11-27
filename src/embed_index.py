"""
embed_index.py  -  build one embedding index per model for the Hausa-English maternal-health corpus

Run from the project root (the folder containing data/):
    pip install numpy scikit-learn faiss-cpu sentence-transformers
    python src/embed_index.py                          all models in MODELS
    python src/embed_index.py --model e5-base labse    chosen models only

Reads   : data/processed/chunks.jsonl   (only rows with include_in_index = true are indexed)
Writes  : data/index/<model>/embeddings.npy   normalised float32 vectors, one row per chunk
          data/index/<model>/ids.json         chunk ids in row order
          data/index/<model>/faiss.index      inner-product index (cosine, since vectors are normalised)
          data/index/<model>/meta.json        model name, size, truncation report, date
          data/index/<model>/tfidf.pkl        (tfidf-char baseline only)

Notes
- tfidf-char is a lexical baseline (character n-grams). It cannot match across languages, so it sets the
  floor that the multilingual models must beat.
- E5 models need 'query: ' and 'passage: ' prefixes; the Embedder adds them for you.
- The script reports how many chunks are longer than the model's maximum input length (they get cut off).
- Colab: choose a T4 GPU runtime. Nothing here is random, so repeated runs give the same vectors.
"""
import argparse
import json
import pickle
from datetime import date
from pathlib import Path

import numpy as np

CHUNKS = Path("data/processed/chunks.jsonl")
INDEX_DIR = Path("data/index")

MODELS = {
    "tfidf-char": {"kind": "tfidf"},
    "e5-base": {"kind": "st", "hf": "intfloat/multilingual-e5-base", "q": "query: ", "p": "passage: ", "max_len": 512},
    "e5-large": {"kind": "st", "hf": "intfloat/multilingual-e5-large", "q": "query: ", "p": "passage: ", "max_len": 512},
    # LaBSE's default input limit is 256 tokens; 512 is the most its BERT encoder supports
    "labse": {"kind": "st", "hf": "sentence-transformers/LaBSE", "q": "", "p": "", "max_len": 512},
    "bge-m3": {"kind": "st", "hf": "BAAI/bge-m3", "q": "", "p": "", "max_len": 1024},
}
DEFAULT_MODELS = ["tfidf-char", "e5-base", "labse", "bge-m3"]


class Embedder:
    """One interface for the TF-IDF baseline and sentence-transformers models."""

    def __init__(self, key, index_dir=None):
        if key not in MODELS:
            raise SystemExit(f"Unknown model '{key}'. Choose from: {', '.join(MODELS)}")
        self.key, self.cfg, self.vec, self.model = key, MODELS[key], None, None
        if self.cfg["kind"] == "st":
            from sentence_transformers import SentenceTransformer
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = SentenceTransformer(self.cfg["hf"], device=device)
            self.model.max_seq_length = self.cfg["max_len"]
        elif index_dir is not None:
            with open(Path(index_dir) / "tfidf.pkl", "rb") as fh:
                self.vec = pickle.load(fh)

    def fit_passages(self, texts):
        """Embed the corpus (fits the vocabulary first for TF-IDF)."""
        if self.cfg["kind"] == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                       sublinear_tf=True, max_features=30000)
            return self.vec.fit_transform(texts).toarray().astype("float32")
        return self._st([self.cfg["p"] + t for t in texts])

    def encode_queries(self, texts):
        if self.cfg["kind"] == "tfidf":
            return self.vec.transform(texts).toarray().astype("float32")
        return self._st([self.cfg["q"] + t for t in texts])

    def _st(self, texts):
        out = self.model.encode(texts, batch_size=16, normalize_embeddings=True,
                                show_progress_bar=len(texts) > 50, convert_to_numpy=True)
        return out.astype("float32")

    def count_truncated(self, texts):
        """Number of passages longer than the model's input limit (None for the baseline)."""
        if self.cfg["kind"] != "st":
            return None
        tok = self.model.tokenizer
        lens = [len(tok(self.cfg["p"] + t, add_special_tokens=True)["input_ids"]) for t in texts]
        return int(sum(n > self.cfg["max_len"] for n in lens)), int(max(lens))


def load_chunks(include_excluded=False):
    rows = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows if include_excluded else [r for r in rows if r["include_in_index"]]


def build_one(key, rows):
    out = INDEX_DIR / key
    out.mkdir(parents=True, exist_ok=True)
    texts = [r["text_for_embedding"] for r in rows]
    emb = Embedder(key)
    trunc = emb.count_truncated(texts)
    vectors = emb.fit_passages(texts)
    np.save(out / "embeddings.npy", vectors)
    (out / "ids.json").write_text(json.dumps([r["chunk_id"] for r in rows]), encoding="utf-8")
    if key == "tfidf-char":
        with open(out / "tfidf.pkl", "wb") as fh:
            pickle.dump(emb.vec, fh)
    faiss_note = "faiss not installed (searches will use numpy)"
    try:
        import faiss
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(out / "faiss.index"))
        faiss_note = "faiss.index written"
    except ImportError:
        pass
    meta = {"model": MODELS[key].get("hf", "tfidf char 3-5 grams"), "chunks": len(rows), "dim": int(vectors.shape[1]),
            "built": date.today().isoformat(),
            "truncated_chunks": None if trunc is None else trunc[0],
            "longest_chunk_tokens": None if trunc is None else trunc[1], "max_len": MODELS[key].get("max_len")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    msg = f"{key}: {len(rows)} chunks, {vectors.shape[1]} dims, {faiss_note}"
    if trunc is not None:
        msg += f"; {trunc[0]} chunks exceed {MODELS[key]['max_len']} tokens (longest {trunc[1]})"
    print(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=DEFAULT_MODELS, help=f"any of: {', '.join(MODELS)}")
    ap.add_argument("--include-excluded", action="store_true", help="also index chunks flagged 'exclude' (not recommended)")
    args = ap.parse_args()
    rows = load_chunks(args.include_excluded)
    print(f"Indexing {len(rows)} chunks")
    for key in args.model:
        build_one(key, rows)


if __name__ == "__main__":
    main()
