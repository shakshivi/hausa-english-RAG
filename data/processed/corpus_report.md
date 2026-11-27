# Corpus build report

Total chunks: **248**  |  in default index: **240**  |  flagged for review: **9**

Hausa-English pairing: 67 Hausa-English Q&A pairs matched by order

## Per source

| source | language | chunks | flagged | min / median / max chars | parsing note |
|---|---|---|---|---|---|
| wharc_hausa_faq | ha | 67 | 6 | 67 / 255 / 1130 | 67 Q&A pairs detected (the Hausa page states 67) |
| hesperian_ch27_overview | ha | 9 | 0 | 169 / 673 / 898 | 7 sections; unmatched TOC headings: none |
| hesperian_ch27_nan_da_saoi_kanan | ha | 17 | 0 | 278 / 454 / 845 | 13 sections; unmatched TOC headings: none |
| hesperian_ch27_binkice_watanni_2 | ha | 2 | 0 | 547 / 592 / 637 | 1 sections; unmatched TOC headings: none |
| hesperian_ch27_matsalolin_lafiya | ha | 19 | 0 | 96 / 317 / 879 | 17 sections; unmatched TOC headings: none |
| hesperian_ch27_shayar_da_nono | ha | 16 | 0 | 141 / 719 / 887 | 11 sections; unmatched TOC headings: none |
| wharc_english_faq | en | 67 | 3 | 70 / 261 / 1213 | 67 Q&A pairs detected (the Hausa page states 67) |
| who_maternal_mortality | en | 15 | 0 | 166 / 642 / 880 | 9 sections; published: 7 April 2025 |
| who_infant_young_child_feeding | en | 15 | 0 | 306 / 724 / 900 | 6 sections; published: 4 August 2026 |
| who_newborn_mortality | en | 12 | 0 | 211 / 776 / 881 | 6 sections; published: 14 March 2024 |
| who_family_planning | en | 9 | 0 | 167 / 591 / 788 | 7 sections; published: 3 July 2025 |

## Flagged chunks (action 'exclude' = left out of the default index until reviewed; 'note' = kept in)

- `wharc_hausa_faq-008` [exclude] Sau nawa ya kamata naje awu.?  
  Reason: Antenatal visit schedule is garbled. The English edition gives monthly to week 28, twice monthly to week 36, then weekly.
- `wharc_hausa_faq-039` [exclude] Wassu irin matsaloli ya kamata na kiyaye ma jariri na?  
  Reason: Newborn breathing-rate danger sign reads 60 breaths per second. The English edition gives 'respiratory rate of 60 or more' and the Hesperian chapter says per minute. Unit slip in the Hausa text. | Newborn fever threshold reads above 35.5. The English edition gives 37.5 or above for fever and 35.5 or below for hypothermia, and Hesperian agrees. Likely a typing error.
- `wharc_hausa_faq-049` [exclude] Shin ya kamata kar a bada nono farko ga jariri?  
  Reason: Question wording looks like a mistranslation of 'Should colostrum be discarded?' (English edition). The answer (first milk is the baby's first meal) matches the English edition and Hesperian.
- `wharc_hausa_faq-063` [exclude] Yaushe miji ya kamata ya daina shan mama (nono) matar sa mai ciki?  
  Reason: Claim appears in both editions (English: suckling could trigger oxytocin release and preterm labour), so it is the publisher's own statement. Verify with a health professional or exclude.
- `wharc_hausa_faq-064` [exclude] Mace zata iya saka karamin wando bayan haihuwa?  
  Reason: English edition asks about 'mother care pants' (postpartum underwear); the Hausa 'karamin wando' loses that meaning. Low clinical value.
- `wharc_hausa_faq-066` [exclude] Minene yawan jininda mai ciki ya zamto tana dashi?  
  Reason: English edition names the measure: PCV of 32% and above. The Hausa answer omits the name.
- `wharc_english_faq-022` [note] I am too busy with work to attend antenatal clinic, so what should I do?  
  Reason: Older minimum than WHO's recommendation of at least eight antenatal contacts. Keep as dated guidance; answers should cite the source and say that guidance differs.
- `wharc_english_faq-046` [exclude] How long should a mother breastfeed her baby?  
  Reason: Treats infant formula as a complementary food. WHO's infant feeding fact sheet describes complementary feeding as food introduced from 6 months alongside breastfeeding. Correct before use.
- `wharc_english_faq-063` [exclude] When should husband stop sucking pregnant woman’s breasts?  
  Reason: Claim that suckling a pregnant woman's breast could trigger labour and preterm delivery; present in both WHARC editions. Verify with a health professional or exclude.

## Known limits of this corpus

- Size: 248 chunks in total (240 in the default index). That is small, and thin for stable retrieval results; add sources before relying on retrieval metrics.
- Language: check the per-source table. A bilingual system needs both Hausa and English sources.
- Conflicting guidance: the WHARC FAQ gives an older antenatal visit schedule than WHO's recommendation of at least eight contacts. Answers should cite their source and say when sources differ.
- Coverage: Hesperian covers newborn care and breastfeeding only; pregnancy and labour rest on the WHARC FAQ.
- WHARC text has non-standard spelling and typos, which were left as written.
- Flags are a preliminary read, not clinical sign-off. Have a fluent Hausa reader and a health professional review them.
- Publisher text: check reuse terms before sharing the processed files.