# Evaluation set (44 starter questions)

Files
- `build_eval_set.py`   source of truth for the questions; edit the lists inside, then re-run
- `questions.json`      the set (use this in the evaluation scripts)
- `questions_review.csv`  for reviewers; has columns for wording_ok, answer_correct, comments

Run from the project root: `python eval/build_eval_set.py` (build) or `python eval/build_eval_set.py --check` (validate after hand edits).

Rules
1. A Hausa reader checks every Hausa and mixed question (`needs_native_review`). The wording was written by Claude.
2. A health professional checks `expected_key_facts` on the 5 `safety_critical` questions.
3. Look at `dev` results freely. Run `test` only after settings are frozen, and report it once.
4. Do not add questions after seeing retrieval results.
5. Set `status` to `reviewed` for a question once both checks are done.
