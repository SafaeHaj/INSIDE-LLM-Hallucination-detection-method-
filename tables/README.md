# tables/

Results transcribed from the papers, used as reference points for our own runs. All INSIDE values are percentages; survey values are in [0, 1].

| File | Source | Content |
|---|---|---|
| inside_table1_main.csv | Chen et al., ICLR 2024, Table 1 | Main results, 3 LLMs x 4 QA datasets x 5 methods (AUCs, AUCr, PCC) |
| inside_table2_feature_clipping.csv | Table 2 | Effect of feature clipping (FC) |
| inside_table3_correctness_thresholds.csv | Table 3 | Sensitivity to the correctness threshold (LLaMA-7B, CoQA) |
| inside_table4_truthfulqa.csv | Table 4 (App. A) | TruthfulQA accuracy vs. number of prompts |
| inside_table5_sota_coqa.csv | Table 5 (App. B) | EigenScore vs. Semantic Entropy, SentSAR, SelfCheckGPT on CoQA |
| inside_table6_more_llms.csv | Table 6 (App. C) | LLaMA-2-7B and Falcon-7B (our primary reference) |
| inside_table7_exact_match.csv | Table 7 (App. E) | AUROC with exact match as correctness |
| inside_table8_clipping_threshold.csv | Table 8 (App. F) | Clipping thresholds: current sample, pre-computed, memory bank |
| xia2025_table3_aeslc_wmt.csv | Xia et al., Findings ACL 2025, Table 3 | Only numeric table in the survey that includes INSIDE |
| xia2025_setup.csv | Xia et al., Sec. 4 | Survey experimental setup; QA results are in figures only |
| kang2025_table2.csv | Kang et al., arXiv 2510.12040, Table 2 | LLaMA-3-8B results, INSIDE without feature clipping |

## Transcription notes

- Table 1, OPT-6.7B / TriviaQA / EigenScore PCC is printed as `0.485` in the paper; stored as 48.5.
- Table 1, OPT-6.7B / SQuAD / Perplexity AUCr = 69.3 looks inconsistent with AUCs = 58.4; kept as printed.
- Xia et al. report QA results (TruthfulQA, SciQ, TriviaQA, GSM8K, SimpleQA) only as curves in Figures 8-12. Values still need to be read from the figure legends.
- kang2025_table2.csv was extracted automatically from the arXiv HTML and should be checked against the PDF. GPT-4o-mini rows are omitted because INSIDE cannot run on a black-box model.
