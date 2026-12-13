---
title: "One-page brief: Replicating INSIDE (EigenScore) for LLM hallucination detection"
---

**Group:** Safae Hajjout, Samia Lachgar

### 1. Review paper and the question the field addresses

Xia, Z., Xu, J., Zhang, Y., & Liu, H. (2025). *A Survey of Uncertainty Estimation Methods on Large Language Models.* Findings of the Association for Computational Linguistics: ACL 2025, pp. 21381–21396.

**Main question:** at inference time, and without external knowledge, can we estimate how uncertain an LLM is about its own answer well enough to flag or withhold the answers that are wrong (hallucinated)?

### 2. How the review organises the field

The survey groups uncertainty estimation methods into four families, which also differ in model access (black-box vs. white-box) and in cost (one generation vs. several):

- **Verbalizing:** the model is prompted to state its own confidence (black-box, single generation).
- **Latent information:** the score comes from the model's internals, either token probabilities (perplexity, length-normalised entropy, P(True)) or hidden states (white-box).
- **Consistency-based:** several answers are sampled and their agreement is measured with ROUGE-L, BERTScore or NLI (black-box, multi-sample).
- **Semantic clustering:** sampled answers are clustered by meaning and the entropy over clusters is the score (semantic entropy, kernel language entropy).

### 3. Chosen work and why it is central

Chen, C., Liu, K., Chen, Z., Gu, Y., Wu, Y., Tao, M., Fu, Z., & Ye, J. (2024). *INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection.* ICLR 2024.

The survey places INSIDE in the latent-information family. INSIDE sits where that family meets the consistency family: it keeps the multi-sample self-consistency idea, but it measures agreement in the model's own hidden-state space rather than on decoded text, so it needs no external NLI or embedding model. Its **EigenScore** is the mean log-eigenvalue of the regularised covariance matrix of the K answers' middle-layer, last-token embeddings, which corresponds to a differential entropy in embedding space. The paper also proposes **test-time feature clipping** of extreme penultimate-layer activations, aimed at overconfident hallucinations. INSIDE has become a standard white-box baseline. The survey evaluates it on LLaMA-3.1-8B-Instruct and finds it weak on TruthfulQA and GSM8K. Kang et al. (2025) also find it behind other methods on TriviaQA (AUROC 0.711). Because of this gap between the original and later results, the original claim is worth testing directly.

### 4. Exact claim we set out to replicate

**Claim (INSIDE, Table 1 and Table 6):** on CoQA, EigenScore separates correct from hallucinated answers better than both logit-level baselines (perplexity, LN-entropy) and the language-level baseline (lexical similarity).

| AUROC, sentence-similarity correctness (%) | Perplexity | LN-Entropy | Lexical Sim. | **EigenScore** |
|---|---|---|---|---|
| LLaMA-7B, CoQA (Table 1) | 64.1 | 68.7 | 74.8 | **80.4** |
| LLaMA-2-7B, CoQA (Table 6, our target) | 62.2 | 69.9 | 74.4 | **78.6** |

**Protocol, as in the paper:**

- Sampling: K = 10 answers per question; temperature 0.5, top-p 0.99, top-k 5.
- Embeddings: last-token embedding at layer int(L/2), with regularisation α = 10⁻³.
- Correctness labels: ROUGE-L > 0.5, or nli-roberta-large cosine similarity > 0.9.
- Metrics: AUROC and PCC.

**What we change, and why:**

- We use LLaMA-2-7B in reduced precision on a single Colab GPU, because the original LLaMA-7B checkpoints are no longer distributed.
- We run on a random subset of CoQA questions, not the full dev set, and report bootstrap 95% confidence intervals.
- We run the same pipeline on TriviaQA. There the paper reports no advantage for EigenScore (82.7 vs. 83.6 for perplexity), so this tests whether the gain depends on longer answers.

**Secondary claim, if time allows:** feature clipping (memory bank N = 3000) adds about one AUROC point to EigenScore (LLaMA-7B, CoQA: 79.3 to 80.4).

**Success criterion:** we consider the claim replicated if EigenScore's AUROC on CoQA exceeds the best baseline's by more than the bootstrap confidence interval.
