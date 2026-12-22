# INSIDE: LLM Hallucination Detection

A replication study of the ICLR 2024 paper [INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection](https://openreview.net/forum?id=).

## 1. Project Overview

This repository contains a replication study conducted by **Hajjout Safae** and **Lachgar Samia**, 5th-year Computer Science Engineering students, under the supervision of **Pr. Hamza Keurti**, for the *Advanced AI Topics* module.

The project investigates hallucination detection through uncertainty estimation: determining whether an LLM's generated answer is likely to be incorrect using only its internal signals, without external knowledge.

We reproduce the INSIDE methodology, which introduces **EigenScore**, a measure of semantic uncertainty derived from the model's hidden representations, and investigate the contribution of test-time feature clipping.

### Claims under investigation

1. **Main claim:** EigenScore outperforms conventional uncertainty baselines on CoQA, particularly perplexity, LN-Entropy, and lexical similarity.
2. **Dataset contrast:** EigenScore does not provide a comparable advantage on TriviaQA.
3. **Secondary claim:** Test-time feature clipping improves hallucination detection performance.

## 2. Experimental Scope

### 2.1. Models and datasets

| Component | Configuration |
|---|---|
| Main model | LLaMA-2-7B |
| Backend | Hugging Face Transformers |
| Datasets | CoQA, TriviaQA |
| Main CoQA experiment | 4,000 questions |
| Preliminary experiments | 500 questions per dataset |
| Hardware | 2 × NVIDIA T4 (16 GB each) |
| Precision | FP16 |
| Sampling | K = 10 answers per question |
| Temperature | 0.5 |
| Top-p | 0.99 |
| Top-k | 5 |
| EigenScore layer | Middle layer (16) |
| Covariance regularization | α = 10⁻³ |

The model weights were loaded from `NousResearch/Llama-2-7b-hf`, revision `8efe6c9`, verified to be byte-identical to the corresponding Meta checkpoint.

### 2.2. Methods evaluated

| Method | Description |
|---|---|
| Perplexity | Average negative log-probability of generated tokens |
| LN-Entropy | Length-normalized uncertainty over sampled answers |
| Energy | Average negative log-sum-exp of the output logits |
| Lexical Similarity | Mean pairwise ROUGE-L between sampled answers |
| EigenScore | Mean log-eigenvalue of the regularized covariance matrix of hidden-state embeddings |

Correctness is evaluated using two automatic criteria:

- **Sentence similarity:** `nli-roberta-large`, cosine similarity threshold > 0.9.
- **ROUGE-L:** threshold > 0.5.

Both criteria compare the greedy answer against the available reference answers.

## 3. Repository Structure

```text
configs/          Experiment configurations and model/dataset registries
scripts/          Generation, scoring, clipping and evaluation pipeline
analysis/         Post-experiment failure analysis
cloud/            Kaggle execution and output management
notebooks/        Experiment notebooks and paper comparisons
  inputs/         Local dataset subsets (not versioned)
  outputs/        Experiment results (not versioned)
tables/           Reference results transcribed from the paper
docs/             Methodology and reproduction documentation
tests/            Unit and end-to-end tests
```

## 4. Running the Experiments

Experiments can be executed through the provided Jupyter notebooks or the command-line pipeline.

**Notebook workflow**

1. Open the relevant notebook in `notebooks/`.
2. Configure the model, dataset and experiment parameters.
3. Execute the cells in order.
4. Results are saved under `notebooks/outputs/`.

**Command-line execution**

```bash
python -m scripts.pipeline --run 01_coqa_llama2_main
```

For the full Kaggle setup, GPU configuration, experiment execution and output recovery, see [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

## 5. Results

All AUROC values below use sentence-similarity correctness labels. Confidence intervals are bootstrap 95% intervals.

### Main claim: CoQA (4,000 questions)

| Method | Paper AUROC | Our AUROC (95% CI) |
|---|---:|---:|
| Perplexity | 62.2 | 60.5 (58.7–62.3) |
| LN-Entropy | 69.9 | 65.7 (63.9–67.5) |
| Lexical Similarity | 74.4 | 73.1 (71.4–74.7) |
| **EigenScore** | **78.6** | **77.8 (76.3–79.2)** |

EigenScore achieves an AUROC of 77.8, compared with 73.1 for lexical similarity, its strongest baseline among those reported in the paper. The difference is **+4.7 points (95% CI: 3.6–5.8)**, supporting the main claim.

However, an additional comparison against the number of distinct generated answers yields a difference of only **+0.1 points (95% CI: −0.5–0.8)**. The experiment therefore does not establish that EigenScore provides information beyond answer diversity.

### Dataset contrast: TriviaQA (500 questions)

| Method | Paper AUROC* | Our AUROC (95% CI) |
|---|---:|---:|
| Perplexity | 83.6 | 86.4 (83.0–89.4) |
| LN-Entropy | 83.4 | 86.7 (83.2–89.8) |
| Energy | 66.8 | 71.4 (66.3–76.6) |
| Lexical Similarity | 82.6 | 83.9 (79.7–87.4) |
| EigenScore | 82.7 | 83.9 (79.7–87.5) |

*Reference values are from the LLaMA-7B results in paper Table 1; no LLaMA-2-7B TriviaQA results are reported.*

EigenScore ties lexical similarity and falls below LN-Entropy and perplexity. This supports the dataset contrast: its advantage on CoQA does not generalize to TriviaQA.

### Feature clipping: CoQA (500 questions)

| Method | Paper Δ AUROC | Our Δ AUROC |
|---|---:|---:|
| LN-Entropy | +1.3 | +0.5 |
| Lexical Similarity | +1.8 | −0.2 |
| EigenScore | +1.1 | −0.4 |

Feature clipping does not reproduce the improvement reported in the paper. For EigenScore, the paired difference is −0.4 points (95% CI: −1.5–0.6), providing no evidence of an improvement.

*Reference values are from paper Table 2, LLaMA-7B.*

## 6. Conclusions and Limitations

### Conclusions

- **Main claim reproduced:** On 4,000 CoQA questions, EigenScore outperforms the paper's conventional baselines by 4.7 AUROC points over lexical similarity.
- **Dataset contrast reproduced:** On TriviaQA, EigenScore provides no advantage over the strongest conventional baselines.
- **Feature clipping not reproduced:** The observed change in EigenScore performance is negative and statistically inconclusive.
- **Contribution of hidden states remains inconclusive:** EigenScore performs almost identically to simply counting distinct answers, leaving its additional contribution unestablished.

### Limitations

- **Model coverage:** Experiments use LLaMA-2-7B. Comparisons with paper results on TriviaQA and feature clipping use LLaMA-7B reference values.
- **Dataset coverage:** The main CoQA experiment covers 4,000 of the 7,983 development questions; preliminary experiments use 500 questions.
- **Automatic correctness labels:** Results depend on sentence-similarity and ROUGE-L thresholds rather than manually verified correctness.
- **Feature clipping interpretation:** The paper does not provide an official implementation of feature clipping. Its layer, memory-bank behavior and clipping procedure are based on our interpretation of the described methodology.
- **Sampling variability:** Results depend on the selected sampling configuration and random seeds.
- **Limited generalizability:** Findings from two QA datasets and one model should not be generalized to all LLMs or hallucination-detection settings.

For detailed implementation choices, methodological deviations, validation procedures and additional failure analyses, see the documentation under [`docs/`](docs/).

## References

1. Chen, C. et al. (2024). *INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection.* ICLR 2024.
2. Xia, Z., Xu, J., Zhang, Y., & Liu, H. (2025). *A Survey of Uncertainty Estimation Methods on Large Language Models.* Findings of ACL 2025, pp. 21381–21396.
3. Kuhn, L. et al. (2023). *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation.*
4. [Official INSIDE implementation](https://github.com/D2I-ai/eigenscore).