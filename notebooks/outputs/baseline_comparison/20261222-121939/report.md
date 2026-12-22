# EigenScore against counting distinct answers

TinyLlama/TinyLlama-1.1B-Chat-v1.0 on coqa, K = 10 samples, 19 independent clusters.

> **Not evidence** (model 'tiny-dev' is not one of the studied models ['llama2-7b', 'opt-6.7b']). The research question is not answered; the numbers only show that the workflow runs.

Data checks:

- The run used code with uncommitted changes.
- 1 questions have at least one sampled answer cut at max_new_tokens.
- Texts and hidden states describe the same samples: consistent in 18 of 18 questions with repeated answers.
- FC run: The run used code with uncommitted changes.
- FC run: Feature clipping was on, and active for 7 of 20 questions.
- FC run: Texts and hidden states describe the same samples: consistent in 17 of 17 questions with repeated answers.
- Same question, reference answers, seed and greedy answer in both runs: 20 of 20 questions.
- Before clipping starts the samples must be identical: true for 13 of 13 questions.
- Clipping was active for 7 questions and changed the samples of 5.
- Correctness labels are identical for all 20 paired questions.

![Comparison](comparison.png)

| Correctness label | Method | AUROC [95 % CI] | n | wrong (positive) | correct (negative) |
|---|---|---|---|---|---|
| sentence similarity | EigenScore | – | 20 | 13 | 7 |
| sentence similarity | Distinct answers | – | 20 | 13 | 7 |
| sentence similarity | Distinct answers (exact tokens) | – | 20 | 13 | 7 |
| sentence similarity | EigenScore + FC | – | 20 | 13 | 7 |
| sentence similarity | Distinct answers (FC samples) | – | 20 | 13 | 7 |
| ROUGE-L | EigenScore | – | 20 | 16 | 4 |
| ROUGE-L | Distinct answers | – | 20 | 16 | 4 |
| ROUGE-L | Distinct answers (exact tokens) | – | 20 | 16 | 4 |
| ROUGE-L | EigenScore + FC | – | 20 | 16 | 4 |
| ROUGE-L | Distinct answers (FC samples) | – | 20 | 16 | 4 |

| Correctness label | Comparison | Difference [paired 95 % CI] | First method is |
|---|---|---|---|
| sentence similarity | EigenScore minus Distinct answers | – | not evidence |
| sentence similarity | EigenScore minus Distinct answers (exact tokens) | – | not evidence |
| sentence similarity | EigenScore + FC minus EigenScore | – | not evidence |
| sentence similarity | EigenScore + FC minus Distinct answers | – | not evidence |
| sentence similarity | EigenScore + FC minus Distinct answers (FC samples) | – | not evidence |
| ROUGE-L | EigenScore minus Distinct answers | – | not evidence |
| ROUGE-L | EigenScore minus Distinct answers (exact tokens) | – | not evidence |
| ROUGE-L | EigenScore + FC minus EigenScore | – | not evidence |
| ROUGE-L | EigenScore + FC minus Distinct answers | – | not evidence |
| ROUGE-L | EigenScore + FC minus Distinct answers (FC samples) | – | not evidence |

## Method and limitations

- The main comparison is EigenScore minus distinct answers with the sentence similarity label; it was chosen before any LLaMA-2 result was seen. The others are secondary, and their intervals are not corrected for multiple comparisons.
- Intervals: 2000 bootstrap resamples (seed 42) of whole clusters, since CoQA questions about one story are not independent. Differences are paired: both methods are scored on the same resampled questions.
- "Inconclusive" means that the interval includes 0. It is not evidence of equality.
- Distinct answers: lower-cased, without punctuation and a/an/the, white space collapsed. Paraphrases count as different answers.
- The count has at most K values, so it has many ties; a tie counts one half in the AUROC.
- Correctness labels are automatic, and the result holds for one model, dataset, layer, K and temperature.
- Clipping starts only once its memory bank is full, so the first questions of an FC run are not clipped.
