# Hausa-English maternal-health corpus (COEN872, Case Study 9)

## What is here
- `collect_english_sources.py`  downloads the English WHARC FAQ and four WHO fact sheets (run once, on your PC)
- `src/build_corpus.py`  re-runnable script that builds the corpus from `data/raw/`
- `data/processed/chunks.jsonl`  the corpus, one chunk per line (use this for indexing)
- `data/processed/chunks.csv`  the same data for Excel
- `data/processed/review_queue.csv`  chunks flagged for human review
- `data/processed/corpus_report.md`  counts, parsing checks and known gaps

## Steps (from the project root, the folder containing `data/`)
1. Copy `collect_english_sources.py` and `src/build_corpus.py` into your project (they sit next to your existing `data/raw/`)
2. `python collect_english_sources.py`   (needs `requests` and `beautifulsoup4`; it merges into `data/raw/sources_metadata.json` and keeps the Hausa records)
3. `python src/build_corpus.py`
4. Open `data/processed/corpus_report.md` and check:
   - `wharc_english_faq` shows **67** Q&A pairs, and the pairing line says 67 pairs matched
   - each WHO source shows several sections and a published date
   If a count is wrong, send me the first 40 lines of the matching `.txt` file in `data/raw/`

## Key columns
- `text_for_embedding`: the text to embed (section chunks carry their section path as context)
- `pair_id`: the same Hausa and English WHARC question share an id (for example `wharc-qa-39`)
- `review_action`: `exclude` = left out of the index until a person checks it; `note` = kept in, but tagged
- `include_in_index`: the final switch. Check flagged chunks, then set True or delete the row
- `topics_hint`: crude keyword hints for balancing the evaluation set. They are not labels

## Cautions
- Original wording and spelling are never edited (only whitespace and Unicode form are normalised)
- Flags are a preliminary read, not clinical sign-off
- Check each publisher's reuse terms before sharing the processed files; keep them out of public repositories
- Do not mix up the two collectors' outputs: both write to `data/raw/` and both merge into `sources_metadata.json`


# Retrieval step

Files (copy into your project, next to data/ and eval/)
- src/embed_index.py     builds one index per embedding model into data/index/<model>/
- src/retrieve_eval.py   scores recall@k and MRR by query language
- requirements.txt       install with: pip install -r requirements.txt

Run from the project root
1. python src/embed_index.py                      all models (tfidf-char, e5-base, labse, bge-m3)
   python src/embed_index.py --model tfidf-char e5-base     or pick some
2. python src/retrieve_eval.py                    dev split, every model that has an index
3. Open eval/results/dev_retrieval_per_question.csv and read the misses before changing anything

Test split: python src/retrieve_eval.py --split test --final   (once, after settings are frozen)

Google Colab (T4 GPU): upload the project folder, then
    !pip install -r requirements.txt
    %cd /content/coen872_project
    !python src/embed_index.py
The first run downloads each model (a few hundred MB to about 2 GB).

Reading the results
- With 14 answerable dev questions, one question is about 7 points. Treat gaps under roughly 15 points as noise.
- Compare each model with tfidf-char. A multilingual model that cannot beat it on Hausa queries is not helping.
- Check the truncation line printed by embed_index.py. Chunks longer than the model limit are cut off.
