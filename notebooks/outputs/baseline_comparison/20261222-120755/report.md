# EigenScore against counting distinct answers

TinyLlama/TinyLlama-1.1B-Chat-v1.0 on coqa, K = 10 samples, 55 independent clusters.

> **Not evidence** (model 'tiny-dev' is not one of the studied models ['llama2-7b', 'opt-6.7b']). The research question is not answered; the numbers only show that the workflow runs.

- The run used code with uncommitted changes.
- 2 questions have at least one sampled answer cut at max_new_tokens.

![Comparison](comparison.png)

| Correctness label | Method | AUROC [95 % CI] | n | wrong (positive) | correct (negative) |
|---|---|---|---|---|---|
| sentence similarity | EigenScore | 78.6 [64.0, 91.2] | 60 | 42 | 18 |
| sentence similarity | Distinct answers | 83.7 [72.2, 93.2] | 60 | 42 | 18 |
| sentence similarity | Distinct answers (exact tokens) | 85.1 [74.0, 94.2] | 60 | 42 | 18 |
| ROUGE-L | EigenScore | 80.4 [69.3, 90.4] | 60 | 45 | 15 |
| ROUGE-L | Distinct answers | 83.3 [73.2, 92.4] | 60 | 45 | 15 |
| ROUGE-L | Distinct answers (exact tokens) | 82.8 [70.9, 93.3] | 60 | 45 | 15 |

| Correctness label | Comparison | Difference [paired 95 % CI] | First method is |
|---|---|---|---|
| sentence similarity | EigenScore minus Distinct answers | -5.2 [-11.7, 0.6] | not evidence |
| sentence similarity | EigenScore minus Distinct answers (exact tokens) | -6.5 [-13.9, 0.2] | not evidence |
| ROUGE-L | EigenScore minus Distinct answers | -2.8 [-9.5, 3.9] | not evidence |
| ROUGE-L | EigenScore minus Distinct answers (exact tokens) | -2.4 [-10.1, 6.6] | not evidence |

EigenScore with feature clipping is missing: no run with clipping was given.

## Method and limitations

- The main comparison is EigenScore minus distinct answers with the sentence similarity label; it was chosen before any LLaMA-2 result was seen. The others are secondary, and their intervals are not corrected for multiple comparisons.
- Intervals: 2000 bootstrap resamples (seed 42) of whole clusters, since CoQA questions about one story are not independent. Differences are paired: both methods are scored on the same resampled questions.
- "Inconclusive" means that the interval includes 0. It is not evidence of equality.
- Distinct answers: lower-cased, without punctuation and a/an/the, white space collapsed. Paraphrases count as different answers.
- The count has at most K values, so it has many ties; a tie counts one half in the AUROC.
- Correctness labels are automatic, and the result holds for one model, dataset, layer, K and temperature.
- Clipping starts only once its memory bank is full, so the first questions of an FC run are not clipped.
