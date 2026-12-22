# EigenScore against counting distinct answers

NousResearch/Llama-2-7b-hf on coqa, K = 10 samples, 318 independent clusters.

**Does EigenScore improve on the count?** **Inconclusive.** The interval of the difference includes 0 (-0.1 [-1.7, 1.7] AUROC points). This does not show that the two are equal: any difference inside the interval remains possible.

Data checks:

- 20 questions have at least one sampled answer cut at max_new_tokens.
- Texts and hidden states describe the same samples: consistent in 431 of 431 questions with repeated answers.
- FC run: Feature clipping was on, and active for 497 of 500 questions.
- FC run: 15 questions have at least one sampled answer cut at max_new_tokens.
- FC run: Texts and hidden states describe the same samples: consistent in 424 of 424 questions with repeated answers.
- Same question, reference answers, seed and greedy answer in both runs: 500 of 500 questions.
- Before clipping starts the samples must be identical: true for 3 of 3 questions.
- Clipping was active for 497 questions and changed the samples of 298.
- Correctness labels are identical for all 500 paired questions.

![Comparison](comparison.png)

| Correctness label | Method | AUROC [95 % CI] | n | wrong (positive) | correct (negative) |
|---|---|---|---|---|---|
| sentence similarity | EigenScore | 78.0 [73.8, 82.1] | 500 | 326 | 174 |
| sentence similarity | Distinct answers | 78.1 [74.0, 82.2] | 500 | 326 | 174 |
| sentence similarity | Distinct answers (exact tokens) | 77.5 [73.2, 81.5] | 500 | 326 | 174 |
| sentence similarity | EigenScore + FC | 77.6 [73.3, 81.7] | 500 | 326 | 174 |
| sentence similarity | Distinct answers (FC samples) | 78.3 [74.1, 82.5] | 500 | 326 | 174 |
| ROUGE-L | EigenScore | 78.7 [74.3, 82.9] | 500 | 321 | 179 |
| ROUGE-L | Distinct answers | 78.1 [73.7, 82.2] | 500 | 321 | 179 |
| ROUGE-L | Distinct answers (exact tokens) | 77.7 [73.4, 81.8] | 500 | 321 | 179 |
| ROUGE-L | EigenScore + FC | 78.6 [74.3, 82.8] | 500 | 321 | 179 |
| ROUGE-L | Distinct answers (FC samples) | 78.9 [74.5, 83.0] | 500 | 321 | 179 |

| Correctness label | Comparison | Difference [paired 95 % CI] | First method is |
|---|---|---|---|
| sentence similarity | EigenScore minus Distinct answers | -0.1 [-1.7, 1.7] | inconclusive |
| sentence similarity | EigenScore minus Distinct answers (exact tokens) | 0.6 [-0.7, 1.9] | inconclusive |
| sentence similarity | EigenScore + FC minus EigenScore | -0.4 [-1.5, 0.6] | inconclusive |
| sentence similarity | EigenScore + FC minus Distinct answers | -0.5 [-2.6, 1.5] | inconclusive |
| sentence similarity | EigenScore + FC minus Distinct answers (FC samples) | -0.7 [-2.5, 1.0] | inconclusive |
| ROUGE-L | EigenScore minus Distinct answers | 0.6 [-1.2, 2.4] | inconclusive |
| ROUGE-L | EigenScore minus Distinct answers (exact tokens) | 1.0 [-0.5, 2.5] | inconclusive |
| ROUGE-L | EigenScore + FC minus EigenScore | -0.0 [-1.2, 1.0] | inconclusive |
| ROUGE-L | EigenScore + FC minus Distinct answers | 0.6 [-1.5, 2.6] | inconclusive |
| ROUGE-L | EigenScore + FC minus Distinct answers (FC samples) | -0.2 [-2.1, 1.5] | inconclusive |

## Method and limitations

- The main comparison is EigenScore minus distinct answers with the sentence similarity label; it was chosen before the count was computed on LLaMA-2. The others are secondary and exploratory, and their intervals are not corrected for multiple comparisons.
- Intervals: 2000 bootstrap resamples (seed 42) of whole clusters, since CoQA questions about one story are not independent. Differences are paired: both methods are scored on the same resampled questions.
- "Inconclusive" means that the interval includes 0: no improvement was detected. It is not evidence of equivalence; no equivalence margin was set in advance.
- Distinct answers: lower-cased, without punctuation and a/an/the, white space collapsed. Paraphrases count as different answers.
- The count has at most K values, so it has many ties; a tie counts one half in the AUROC.
- Correctness labels are automatic, and the result holds for one model, dataset, layer, K and temperature.
- Clipping starts only once its memory bank is full, so the first questions of an FC run are not clipped.
