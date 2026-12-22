# Which results to use

**For the slides, use only the folders in this table.** The numbers next to the paper's are in the main [README](../../README.md#results-with-llama-2-7b-december-2026).

| What | Where |
|---|---|
| Does EigenScore beat counting distinct answers? Does clipping help? | [report](baseline_comparison/20261222-150101/report.md), [figure](baseline_comparison/20261222-150101/comparison.png) (also as PDF) |
| When and why EigenScore fails | [report](failure_analysis/20261222-151121/report.md), [figures](failure_analysis/20261222-151121/coqa_llama2_feature_clipping/figures), [tables](failure_analysis/20261222-151121/coqa_llama2_feature_clipping/tables) |
| CoQA run without clipping (LLaMA-2-7B, 500 questions) | [metrics](kaggle_03/coqa_llama2_feature_clipping_fc_off/20261221-233314/metrics.csv) |
| Main claim on 4,000 CoQA questions (run 05, Kaggle account of Hajjout Safae): replicated | [README, section 05](../../README.md#05-main-claim-on-4000-coqa-questions-kaggle-account-of-hajjout-safae); run folder kept locally (not versioned) |
| Counting distinct answers on run 05 (4,000 questions): inconclusive, +0.1 (−0.5 to 0.8) | `baseline_comparison/20261222-181051/report.md`, kept locally (not versioned) |
| CoQA run with clipping (same questions) | [metrics](kaggle_03/coqa_llama2_feature_clipping_fc_on/20261222-003048/metrics.csv), [comparison](kaggle_03/coqa_llama2_feature_clipping_fc_on/20261222-003048/comparison_no_fc_vs_fc.csv) |

**Wording for the slides.** Both comparisons are *inconclusive*: no improvement was detected. This is not evidence that the methods are equal or that clipping has no effect. The equal-count AUROC and the meaning-or-wording results are exploratory.

**Do not use as evidence:**

- folders with `tiny-dev` in the name, and reports from `20261222` with a time before `144343`: TinyLlama debug runs;
- the other reports from `144343` on: earlier versions with the same numbers, some with wording that was corrected later.

**Not here:** the files of runs 01 (CoQA) and 02 (TriviaQA). Their results are in the main README.

**Colab.** The setup cell of notebooks 01-03 replaces this folder with a link to Google Drive and stops if it holds files. In the Colab copy, empty this folder first. Kaggle and local runs are not affected.
