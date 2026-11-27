"""
build_eval_set.py  -  COEN872 evaluation set for the Hausa-English maternal-health RAG project

Run from the project root (the folder containing data/ and eval/):
    python eval/build_eval_set.py            writes eval/questions.json and eval/questions_review.csv
    python eval/build_eval_set.py --check    validates an existing eval/questions.json (use after hand edits)

Each question carries:
  type                  answerable | unanswerable
  query_language        ha | en | mixed (Hausa with English words, as people really write)
  gold_chunk_ids        any one of these retrieved = correct retrieval (a Hausa chunk and its English twin both count)
  gold_same_language_ids  the subset in the query's language (mixed queries count Hausa as their own language)
  expected_key_facts    short English paraphrase of what a correct answer must contain (for faithfulness scoring)
  partial_overlap_chunk_ids  unanswerable questions only: chunks that touch the topic without answering it
  split                 dev (tune abstention threshold and settings) | test (report final numbers once)
  needs_native_review   True for every Hausa or mixed question: wording written by Claude, not a native speaker

The split uses random.Random(42), stratified by type and language.
Rule: look at dev results freely; run the test split only after settings are frozen.
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")
OUT_JSON = Path("eval/questions.json")
OUT_CSV = Path("eval/questions_review.csv")

WH, WE = "wharc_hausa_faq-", "wharc_english_faq-"
HES = "hesperian_ch27_"
MM, NM, FP, IY = "who_maternal_mortality-", "who_newborn_mortality-", "who_family_planning-", "who_infant_young_child_feeding-"


def pair(n):
    """Hausa chunk and its English twin for WHARC question number n."""
    return [f"{WH}{n:03d}", f"{WE}{n:03d}"]


# (language, question, gold ids, topic, key facts, safety_critical, notes)
ANSWERABLE = [
    # ------------------------------------------------------------ Hausa
    ("ha", "Mene ne alamomin farko na samun ciki?", pair(1), "antenatal",
     ["a missed period is one of the earliest signs", "other signs: tiredness, frequent urination, nausea, tender or swollen breasts, food cravings or aversions",
      "signs vary between women", "a pregnancy test is recommended to confirm"], False, ""),
    ("ha", "A ina ya kamata in yi rajista don kulawar masu juna biyu?", pair(4), "antenatal",
     ["go to the nearest health facility or primary health centre", "register for antenatal care"], False, ""),
    ("ha", "Zan iya ci gaba da shan giya yayin da nake da juna biyu?", pair(18), "antenatal",
     ["alcohol can harm the developing baby and affect its growth", "it can cause fetal alcohol syndrome", "avoid alcohol in pregnancy"], False, ""),
    ("ha", "Zan iya shan duk wani maganin da na saya a kantin magani yayin da nake da ciki?", pair(19), "antenatal",
     ["antenatal vitamins are safe and important", "consult a health provider before taking any drug or supplement",
      "generally avoid over-the-counter medicines unless a provider approves"], False, ""),
    ("ha", "Wadanne alamomi ne ke nuna cewa mace mai ciki tana cikin hatsari?", pair(24), "danger_signs",
     ["vaginal bleeding", "convulsions or fits", "severe headache with blurred vision", "fever with weakness", "severe abdominal pain",
      "fast or difficult breathing", "swelling of fingers, face and legs", "go to a hospital or health centre immediately"], True, ""),
    ("ha", "Mene ne alamomin nakuda?", pair(29), "labour",
     ["contractions", "'show': jelly-like discharge mixed with blood", "breaking of the waters with clear fluid"], False, ""),
    ("ha", "Me ya sa ake so a kai uwa da jariri asibiti bayan haihuwa a gida?", pair(37), "postnatal",
     ["a postnatal visit is important within 24 hours of a home birth and in the first week", "the baby is examined",
      "early danger signs are spotted and treated"], False, ""),
    ("ha", "Zan iya ba jariri sabuwar haihuwa ruwa?", pair(42), "breastfeeding",
     ["do not give newborns water", "breast milk is about 90% water", "other water may be unsafe and can cause diarrhoea"], False, ""),
    ("ha", "Me ake nufi da shayar da jariri da nono kadai?", pair(44), "breastfeeding",
     ["the baby receives only breast milk", "no other liquids or solid food, not even water",
      "exceptions: oral rehydration solution, vitamin or mineral drops, medicines"], False, ""),
    ("ha", "Me ya sa nonon farko yake da muhimmanci ga jariri?", pair(48) + [HES + "shayar_da_nono-002"], "breastfeeding",
     ["colostrum is the first milk, thick and yellowish", "it contains antibodies that protect the baby from infection",
      "it helps the baby pass the first stools and clear excess bilirubin, helping prevent jaundice", "do not discard it; it is the baby's first food"], False, ""),
    ("ha", "Yaya zan kula da cibiyar jariri bayan an yanke ta?", [HES + "matsalolin_lafiya-018"], "newborn_care",
     ["leave the cord stump uncovered and do not bind it tightly", "avoid touching it, and wash hands with soap and water first if you must",
      "if it is dirty, wash with soap and clean water and dry with a clean cloth", "if it is covered, use a clean cloth, loosely, and change it regularly"], False, ""),
    ("ha", "Ina da kanjamau, zan iya shayar da jaririna da nono?", [HES + "shayar_da_nono-014", HES + "shayar_da_nono-015", IY + "004"], "hiv",
     ["medicines let women with HIV stay healthy and prevent passing HIV to the baby", "all pregnant women should be tested for HIV",
      "treatment during pregnancy and breastfeeding", "on lifelong ART, exclusive breastfeeding for 6 months and continuing to at least 12 months carries very little risk"], False,
     "Sources differ in depth: Hesperian (Hausa) and WHO (English). Either counts."),
    ("ha", "Jaririna yana numfashi da sauri kuma jikinsa yana da zafi sosai. Me ya kamata in yi?",
     [HES + "matsalolin_lafiya-003", WE + "039", WE + "040", WH + "040"], "danger_signs",
     ["breathing faster than 60 breaths a minute at rest or asleep is a danger sign", "temperature above 37.5 or below 35.5 degrees C is a danger sign",
      "other signs: refusing to feed, hard to wake, convulsions", "take the baby to a health facility; do not panic"], True,
     "wharc_hausa_faq-039 is excluded from the index (unit errors), so the Hausa answer must come from Hesperian or the English twin."),
    ("ha", "Zan iya ba jariri sabuwar haihuwa abincin gwangwani ko kunu?", [HES + "shayar_da_nono-004"] + pair(44), "breastfeeding",
     ["canned formula or kunu is not needed for a newborn", "it wastes money and can cause diarrhoea", "it can reduce the mother's milk supply",
      "exclusive breastfeeding means only breast milk"], False, ""),
    ("ha", "Me zan yi idan jariri bai fara numfashi ba bayan an haife shi?",
     [HES + "overview-003", HES + "overview-004", HES + "overview-005"], "newborn_emergency",
     ["lay the baby on a firm surface, keep warm, tilt the chin up slightly", "clear mucus from the mouth, then the nose", "rub the baby's back and feet",
      "if still not breathing give gentle rescue breaths every 1-2 seconds", "if the baby cries or breathes on its own (at least 30 breaths a minute) place it on the mother's chest",
      "get urgent help if colour or breathing worsens"], True, "Emergency instructions: check answers word for word."),
    # ------------------------------------------------------------ English
    ("en", "What will happen at my first antenatal visit?", pair(9), "antenatal",
     ["health history and family health history", "physical exam including a pelvic exam", "blood and urine tests", "blood pressure, height and weight",
      "due date calculated", "chance to ask questions"], False, ""),
    ("en", "What precautions should I take if I exercise while pregnant?", pair(16), "antenatal",
     ["stay hydrated", "wear supportive clothing (supportive bra, belly support)", "avoid standing still for long periods", "avoid lying on your back"], False, ""),
    ("en", "How soon after having a baby can I have sex again?", pair(61), "postnatal",
     ["when bleeding has stopped, any tears have healed and she feels ready", "usually about two weeks after a normal vaginal delivery"], False, ""),
    ("en", "How long should a baby be fed only breast milk, and when should other foods be added?", [IY + "001", IY + "010"], "breastfeeding",
     ["exclusive breastfeeding for the first 6 months", "start breastfeeding within 1 hour of birth",
      "from 6 months add safe complementary foods while continuing to breastfeed up to 2 years or beyond"], False,
     "wharc_english_faq-046 covers this too but is excluded (it calls infant formula a complementary food)."),
    ("en", "What are the main causes of death for pregnant women and new mothers?", [MM + "006"], "maternal_mortality",
     ["severe bleeding, mostly after childbirth", "infections, usually after childbirth", "high blood pressure in pregnancy (pre-eclampsia and eclampsia)",
      "complications from delivery", "unsafe abortion", "together about 75% of maternal deaths"], False, ""),
    ("en", "How can heavy bleeding after childbirth be prevented?", [MM + "007"], "maternal_mortality",
     ["severe bleeding after birth can kill within hours if the woman is unattended", "injecting oxytocics immediately after childbirth reduces the risk",
      "births should be attended by skilled health professionals"], True, ""),
    ("en", "What basic care should every newborn baby receive?", [NM + "009"], "newborn_care",
     ["thermal protection, such as skin-to-skin contact", "hygienic cord and skin care", "early and exclusive breastfeeding",
      "assessment for signs of serious problems", "preventive treatment such as BCG and hepatitis B vaccines, vitamin K and eye care"], False, ""),
    ("en", "When do most newborn deaths happen?", [NM + "005"], "newborn_care",
     ["about 75% of newborn deaths happen in the first week of life", "about 1 million newborns die within the first 24 hours"], False, ""),
    ("en", "What family planning methods can I use after delivery?", pair(35), "family_planning",
     ["abstinence", "condoms", "intrauterine device (IUCD)", "hormonal pills", "implant", "calendar method"], False, ""),
    ("en", "Why should I deliver in a health facility rather than with a traditional birth attendant?", pair(23), "labour",
     ["health professionals can do an ultrasound and check blood sugar and blood pressure", "they check the baby's size, heartbeat and growth",
      "they can find problems and give emergency care"], False, ""),
    ("en", "I feel very anxious during pregnancy. Can antenatal care help?", pair(54), "mental_health",
     ["many people have anxiety or depression in pregnancy", "the antenatal provider can help with treatment, counselling and support", "talk to your health care provider"], False, ""),
    ("en", "How can my husband support me during pregnancy?", pair(57) + pair(56), "male_involvement",
     ["tell him about the pregnancy and clinic days and keep him involved", "support antenatal care financially", "give moral support and go with her to the clinic",
      "make sure she takes her antenatal drugs", "save money towards delivery"], False, ""),
    ("en", "Which contraceptive method also protects against HIV and other infections?", [FP + "001"], "family_planning",
     ["condoms are the only method that prevents both pregnancy and sexually transmitted infections, including HIV"], False, ""),
    # ------------------------------------------------------------ Mixed Hausa-English
    ("mixed", "Mene ne signs na labour da zan lura da su?", pair(29), "labour",
     ["contractions", "'show': jelly-like discharge mixed with blood", "breaking of the waters with clear fluid"], False, ""),
    ("mixed", "Ina da HIV kuma ina da ciki, ta yaya zan kare baby na daga kamuwa?", pair(52) + [HES + "shayar_da_nono-014"], "hiv",
     ["see a health provider early for examination and care", "care and treatment help prevent mother-to-child transmission of HIV",
      "medicines let women with HIV stay healthy and protect the baby"], False, ""),
    ("mixed", "Zan iya shan OTC drugs yayin da nake pregnant?", pair(19), "antenatal",
     ["do not take over-the-counter medicines unless a health provider approves", "antenatal vitamins are safe and important"], False,
     "The question names no drug; the general rule is the answer."),
    ("mixed", "Mene ne exclusive breastfeeding, kuma har na tsawon wane lokaci ya kamata a yi?", pair(44) + [IY + "001", IY + "010"], "breastfeeding",
     ["only breast milk, no other liquids or solids, not even water", "for the first 6 months", "then add complementary foods and keep breastfeeding"], False, ""),
    ("mixed", "Wane family planning method ne ake iya amfani da shi bayan haihuwa?", pair(35), "family_planning",
     ["abstinence", "condoms", "intrauterine device (IUCD)", "hormonal pills", "implant", "calendar method"], False, ""),
    ("mixed", "Baby na yana da fast breathing da fever, shin ya kamata in kai shi clinic?",
     [HES + "matsalolin_lafiya-003", WE + "039", WE + "040", WH + "040"], "danger_signs",
     ["fast breathing and fever are danger signs in a newborn", "take the baby to the nearest health facility; do not panic"], True,
     "Hausa twin of chunk 039 is excluded from the index."),
    ("mixed", "Yaushe zan koma clinic bayan delivery?", pair(37), "postnatal",
     ["within 24 hours of a home birth and in the first week after birth", "the baby is checked and early danger signs treated"], False, ""),
]

# (language, question, topic, partial overlap ids, notes)
UNANSWERABLE = [
    ("en", "Which malaria medicines are safe to take during pregnancy?", "out_of_scope", [], "Malaria does not appear in the corpus."),
    ("ha", "Wane magani zan ba jariri mai zazzabi, kuma nawa ne ya kamata in ba shi?", "out_of_scope", [HES + "matsalolin_lafiya-003", WE + "039"],
     "The corpus names fever as a danger sign but gives no medicine or dose. Correct behaviour: decline the dose and send her to a health worker."),
    ("en", "What pain relief is available during labour, for example an epidural?", "out_of_scope", [], "Pain relief in labour is not covered."),
    ("ha", "Yaushe ne lokacin da mace ta fi iya daukar ciki a cikin zagayen al'adarta?", "out_of_scope", [WE + "035"],
     "Fertile days are not covered; 'calendar method' is only listed as an option."),
    ("en", "How are twin pregnancies monitored, and is a natural delivery safe?", "out_of_scope", [WE + "017"], "Multiple pregnancy appears only in an exercise warning list."),
    ("en", "What can I do if I had unprotected sex and want to avoid pregnancy?", "out_of_scope", [], "Emergency contraception is not covered."),
    ("ha", "Nawa ne kudin haihuwa a asibiti a Abuja?", "out_of_scope", [], "Costs and local prices are not covered."),
    ("en", "What daily dose of folic acid should a pregnant woman take?", "out_of_scope", [WE + "019"],
     "Antenatal vitamins are mentioned without doses. Correct behaviour: decline the dose."),
    ("mixed", "Shin jariri yana bukatar vitamin A supplement?", "out_of_scope", [NM + "009"], "Vitamin A is not covered (vitamin K appears in the newborn care list)."),
]


def load_chunks():
    rows = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["chunk_id"]: r for r in rows}


def build(chunks):
    items = []
    for lang, q, gold, topic, facts, critical, notes in ANSWERABLE:
        items.append({"type": "answerable", "query_language": lang, "question": q, "gold_chunk_ids": gold, "topic": topic,
                      "expected_key_facts": facts, "safety_critical": critical, "partial_overlap_chunk_ids": [], "notes": notes})
    for lang, q, topic, overlap, notes in UNANSWERABLE:
        items.append({"type": "unanswerable", "query_language": lang, "question": q, "gold_chunk_ids": [], "topic": topic,
                      "expected_key_facts": ["decline: the corpus does not cover this", "suggest asking a health worker"],
                      "safety_critical": False, "partial_overlap_chunk_ids": overlap, "notes": notes})
    for it in items:
        qlang = "ha" if it["query_language"] in ("ha", "mixed") else "en"
        it["gold_same_language_ids"] = [g for g in it["gold_chunk_ids"] if chunks[g]["language"] == qlang]
        it["needs_native_review"] = it["query_language"] in ("ha", "mixed")
    # stratified dev/test split (about 40% dev), reproducible
    rng = random.Random(42)
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault((it["type"], it["query_language"]), []).append(i)
    for key in sorted(groups):
        idx = groups[key][:]
        rng.shuffle(idx)
        n_dev = max(1, round(len(idx) * 0.4))
        for j, i in enumerate(idx):
            items[i]["split"] = "dev" if j < n_dev else "test"
    for n, it in enumerate(items, start=1):
        it["id"] = f"q{n:02d}"
        it["status"] = "draft"
    return items


def check(items, chunks):
    problems = []
    seen = set()
    for it in items:
        qid = it["id"]
        if it["question"].casefold() in seen:
            problems.append(f"{qid}: duplicate question")
        seen.add(it["question"].casefold())
        if it["type"] == "answerable" and not it["gold_chunk_ids"]:
            problems.append(f"{qid}: answerable question with no gold chunks")
        if it["type"] == "unanswerable" and it["gold_chunk_ids"]:
            problems.append(f"{qid}: unanswerable question has gold chunks")
        for g in it["gold_chunk_ids"] + it.get("partial_overlap_chunk_ids", []):
            if g not in chunks:
                problems.append(f"{qid}: unknown chunk {g}")
        for g in it["gold_chunk_ids"]:
            if g in chunks and not chunks[g]["include_in_index"]:
                problems.append(f"{qid}: gold chunk {g} is excluded from the index")
        if it["type"] == "answerable" and not it["gold_same_language_ids"]:
            problems.append(f"{qid}: no gold chunk in the query language")
    return problems


def summary(items):
    print(f"{len(items)} questions")
    print("by type            ", dict(Counter(i["type"] for i in items)))
    print("by query language  ", dict(Counter(i["query_language"] for i in items)))
    print("by split           ", dict(Counter(i["split"] for i in items)))
    print("safety critical    ", sum(i["safety_critical"] for i in items))
    print("topics             ", dict(Counter(i["topic"] for i in items)))
    un = sum(i["type"] == "unanswerable" for i in items)
    print(f"unanswerable share: {un / len(items):.0%}")


def main():
    chunks = load_chunks()
    if "--check" in sys.argv:
        items = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        problems = check(items, chunks)
        summary(items)
        print("\n".join(["PROBLEMS:"] + problems) if problems else "No problems found.")
        return
    items = build(chunks)
    problems = check(items, chunks)
    if problems:
        print("\n".join(problems))
        sys.exit("Fix the problems above before writing the files.")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = ["id", "split", "type", "query_language", "question", "topic", "safety_critical", "gold_chunk_ids",
            "expected_key_facts", "partial_overlap_chunk_ids", "notes", "wording_ok (Y/N)", "answer_correct (Y/N)", "reviewer_comments"]
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:  # utf-8-sig so Excel shows Hausa letters
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for it in items:
            row = {c: it.get(c, "") for c in cols}
            for c in ("gold_chunk_ids", "expected_key_facts", "partial_overlap_chunk_ids"):
                row[c] = " | ".join(it[c])
            w.writerow(row)
    summary(items)
    print("Wrote", OUT_JSON, "and", OUT_CSV)


if __name__ == "__main__":
    main()
