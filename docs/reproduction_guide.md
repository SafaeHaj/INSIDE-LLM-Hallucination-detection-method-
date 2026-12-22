# INSIDE reproduction guide: paper ↔ official code ↔ this repo

> **Outdated in part.** Sections 4 and 5 describe the repository on 2026-12-16 (commit 1bf2303). The problems they list have since been
> fixed; the README is the current reference. Sections 1–3 (paper, related work, official code) still apply.

Written 2026-12-16 after reading the paper (arXiv 2402.03744 v2), the official code
(github.com/alibaba/eigenscore, now D2I-ai/eigenscore: `func/metric.py`, `pipeline/generate.py`,
`dataeval/*.py`) and every file in this repo. Items marked *unverified* were not read in full.

## 1. The paper in one page

**Problem.** Detect, at inference time and without external knowledge, whether an LLM's answer is a hallucination.
The detector outputs a score, and AUROC measures how well it separates correct from incorrect answers.

**Two families before INSIDE.**
- *Logit-level*: perplexity (one greedy answer) and LN-entropy (mean length-normalised NLL over K samples).
  These measure token uncertainty, not answer-level meaning.
- *Language-level consistency*: sample K answers and measure their agreement in text, e.g. Lexical Similarity (mean pairwise ROUGE-L).
  Text overlap misses paraphrases.

**Idea 1: EigenScore.** Measure consistency in the model's own hidden-state space.
- For each of the K sampled answers, take the hidden state of the **last token** at the **middle layer**: z_k ∈ R^d.
- Stack them into Z = [z_1 … z_K] (d × K).
- Compute Σ = Zᵀ J_d Z (K × K). J_d = I − (1/d)11ᵀ centres each embedding over its d features.
- The score is E = (1/K) Σ_i log λ_i(Σ + αI), with α = 1e-3. This equals (1/K) logdet, a differential-entropy estimate of a Gaussian.
- Consistent answers give near-parallel embeddings: one large eigenvalue, the rest near α, so a **low** score.
  Diverse answers give several large eigenvalues, so a **high** score, which signals a likely hallucination.

**Idea 2: Test-time feature clipping (FC).**
- Overconfident hallucinations tend to repeat across samples, so they look self-consistent.
- The paper attributes them to extreme activations in the **penultimate layer**.
- FC clips each neuron to [h_min, h_max], the 0.2th and 99.8th percentiles of a FIFO memory bank of N = 3000 recent token embeddings.
- Clipping makes sampling more diverse when the model is "wrongly sure".

**Setup.**
- Models: LLaMA-7B/13B and OPT-6.7B (+ LLaMA-2-7B and Falcon-7B in App. C).
- Datasets: CoQA (7983), SQuAD v2 answerable (5928), NQ-open (3610), TriviaQA rc.nocontext dedup (9960).
- Sampling: K = 10, T = 0.5, top-p 0.99, top-k 5 (the paper says 5; the code default is 10).
- Correctness of the greedy answer:
  - AUC_r: ROUGE-L > 0.5.
  - AUC_s: nli-roberta-large cosine > 0.9.
- Metrics: AUROC and PCC.

**Headline (LLaMA-7B, AUC_s).** EigenScore wins on CoQA (80.4 vs 74.8 LexSim), SQuAD (81.5 vs 74.9) and NQ (76.5 vs 73.8). It does not win on TriviaQA (82.7 vs 83.6 perplexity). FC adds about 0.6–1.1 AUROC (Table 2).

**Ablations.**
- K saturates around 15–20.
- Middle layers beat the last layer.
- Temperature above 1 hurts consistency methods.
- Stricter correctness thresholds inflate every method's AUROC.

## 2. Related work in this repo's framing

| Work | Role here |
|---|---|
| Xia et al. 2025 (survey, `docs/2025.findings-acl.1101.pdf`) | Review paper. On LLaMA-3.1-8B-Instruct, INSIDE is near random on TruthfulQA and the worst method on GSM8K. Only AESLC/WMT have numeric tables (`tables/xia2025_*`). |
| Kang et al. 2025 (arXiv 2510.12040) | Independent benchmark. INSIDE gets 0.711 AUROC on TriviaQA with LLaMA-3-8B, below SE (0.799) and SAPLMA (0.850). |
| Lin et al. 2023, "Generating with Confidence" | Source of the CoQA/TriviaQA/NQ pipeline that the official INSIDE code copies, and of Lexical Similarity. |
| Kuhn et al. 2023, Semantic Entropy; Duan et al. SAR; SelfCheckGPT | Stronger baselines (Table 5). The SE and SAR numbers there are copied from Duan et al., not rerun. |

**Reproducibility story.**
- In the original setting (base LLaMA, short free-form QA, ROUGE/sentence-similarity labels), EigenScore looks strong.
- Later work uses instruct models, other labels (LLM-judge) and harder tasks, and the advantage disappears.
- That gap is exactly what runs 01 (CoQA) vs. 02 (TriviaQA) probe.

## 3. Paper vs. official code: what the paper doesn't say

| Item | Paper | Official code |
|---|---|---|
| Covariance | Zᵀ J_d Z | `torch.cov(last_embeddings)` over samples × d. This centres each row and divides by **d − 1**. |
| Log | ln (logdet) | **log10** of singular values, averaged. A constant factor, so AUROC is unaffected. |
| Token position | "last token" | `hidden_states[num_tokens-2][int(len/2)]`, i.e. the step before the stop token |
| Layer | int(L/2) | `int(len(hidden_states[0])/2)`. The tuple includes the embedding layer, so this is index 16 of 33 for LLaMA-7B (= output of block 16, "layer 17" in Fig. 3b). |
| top-k | 5 | default `--top_k 10` |
| Greedy answer | "most likely" | greedy, `num_beams=1` |
| Stopping | not stated | `max_new_tokens=256`. EOS set also includes `'\n'`, `','`, `'.'`, so answers end at the first comma or period, which makes them very short. `bad_words_ids` bans "Q:", "Answer:" etc. |
| Prompts | not stated | CoQA/SQuAD: zero-shot `story + ' Q: ' + q + ' A:'`. TriviaQA: 1-shot ("bothy" example). NQ: 5-shot from train with seed 42. |
| Perplexity / LN-entropy | NLL of chosen tokens | log of the **max** softmax prob per step. For sampled tokens this is not the chosen token. |
| Feature clipping | memory bank N = 3000, p = 0.2 | **Not found.** The code only has `ParameterClip*`, which masks `lm_head` weights from precomputed `.npy` files. It is not called from `generate.py`. *unverified: `models/_load_model.py` was not read.* |
| Correctness labelling / AUROC script | described | not found in the files read |

**Implication.** The secondary claim (FC) cannot be checked against reference code. Implement it from the paper's description and say so in the report.

## 4. This repo: status and issues

**Implemented and sound:**
- Config system: base, model, dataset and run files, plus a check that the backend supports each method.
- Data loaders and bootstrap AUROC.
- Correctness labels (ROUGE-L and sentence similarity) and the paper-table comparison.
- Score functions, with correct sign conventions: `oriented` flips perplexity, LN-entropy, energy and EigenScore, but not LexSim.
- Ollama backend.

**Blocking (notebooks 00–03 cannot run yet):**
1. `TransformersBackend.load/generate` raise `NotImplementedError` (`scripts/backends.py`). This is the core of the whole study.
2. `register_clipping_hook` is unimplemented (`scripts/clipping.py`). `pipeline.run` never reads `feature_clipping.enabled`, so run 03 would silently be the same as run 01.

**Fidelity issues to fix:**
3. **EigenScore normalisation** (`scripts/scores.py:eigenscore`). The repo uses `centered.T @ centered` with no division by d − 1, so its covariance is about 4096× larger than the official one. That makes α = 1e-3 negligible.
   - This matters in exactly the regime CoQA/TriviaQA produce: several samples identical or nearly so, where the α floor sets the score.
   - The centring direction (`axis=0`, per-embedding over features) is correct.
   - Fix: divide by `(d - 1)`, or use `np.cov(embeddings)`.
   - Confirmed by the paper itself (App. H case studies): ten identical answers give eigenvalues `[4.88, 1e-3 × 9]` and EigenScore −2.63.
     That is `mean(log10(·))` of a covariance whose top eigenvalue is about 5, so the covariance is normalised by d and the α floor (1e-3) is visible.
     The repo's unnormalised covariance would put that top eigenvalue in the thousands.
   - Sanity check on synthetic data: both versions are monotone in noise, but their absolute values and handling of near-duplicates differ.
4. **Stop criteria / answer length.**
   - The repo uses `max_new_tokens: 64`. Ollama stops on `"\nQ:"` and `"\n\n"`.
   - The official code stops at `\n`, `,` and `.`, so its answers are much shorter.
   - Answer length strongly affects ROUGE labels and every score, so match the official stops for the replication run.
5. **Prompts.**
   - TriviaQA and NQ are zero-shot "Answer the question concisely." The official code uses 1-shot and 5-shot "Answer these questions:".
   - The CoQA prompt adds the gold Q/A history. The official prompt is `story Q: … A:` *(unverified whether `story` already includes history, as in Lin et al.)*.
6. **Datasets.**
   - `squad` points to SQuAD v1.1 (`rajpurkar/squad`). The paper uses v2.0 dev without `is_impossible`.
   - TriviaQA is not deduplicated by `question_id`. This does not matter at n = 500, but say so.
7. **Model.** LLaMA-2-7B in 8-bit is a documented deviation, and fine. Ollama's `llama2:7b` is 4-bit quantised, so its numbers are not comparable to the transformers run.
8. **top-k.** `base.yaml` uses 5 (the paper's value). The official code defaults to 10. Keep 5, and optionally run an ablation.

## 5. Suggested order of work

1. Implement `TransformersBackend`:
   - Greedy pass with `output_scores` and `output_hidden_states`, which gives per-token logprobs, full logits and the middle-layer hidden state at the last answer token.
   - K samples in one `generate(num_return_sequences=K)` call.
   - Official-style stopping.
2. Fix the EigenScore normalisation, and add a unit test: K identical embeddings should give ≈ log α.
3. Run `00_smoke_test` with TinyLlama on CPU or MPS.
4. Run 01 (CoQA) and 02 (TriviaQA) on Colab, n = 500, and report bootstrap CIs.
5. Implement the clipping hook on decoder layer L − 2's output (forward hook, memory bank, clamp). Wire it into `pipeline.run` and run 03.
6. Optional ablations: K, layer, α, top-k = 5 vs 10.
