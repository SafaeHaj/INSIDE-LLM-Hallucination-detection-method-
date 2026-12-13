# INSIDE-LLM-Hallucination-detection-method-
An implementation of the ICLR 2024 conference paper INSIDE: LLMs internal states retain the power of hallucination detection.

## About this project

This repository is a replication study carried out by **Hajjout Safae** and **Lachgar Samia**, 5th-year Computer Science engineering students, under the supervision of **Pr. Hamza Keurti**, for the *Advanced AI Topics* module.

**Field.** Hallucination detection in large language models through uncertainty estimation: given a question, decide at inference time, without external knowledge, whether the model's answer is likely to be wrong.

**Review paper.** Xia, Z., Xu, J., Zhang, Y., & Liu, H. (2025). *A Survey of Uncertainty Estimation Methods on Large Language Models.* Findings of ACL 2025, pp. 21381–21396. The survey groups methods into four families: verbalizing, latent information, consistency-based and semantic clustering.

**Key work.** Chen, C. et al. (2024). *INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection.* ICLR 2024. INSIDE is a latent-information method that applies the multi-sample consistency idea in the model's own hidden-state space:

- **EigenScore:** sample K answers and take the last-token embedding of each at the middle layer. The score is the mean log-eigenvalue of the regularised covariance matrix of these K embeddings, which is a differential-entropy estimate of semantic divergence. A higher score means the answers disagree more, so a hallucination is more likely.
- **Test-time feature clipping:** extreme activations in the penultimate layer are clipped to per-neuron percentile thresholds, which are estimated from a memory bank of recent token features. This targets overconfident, self-consistent hallucinations.

**Claim under test.** On CoQA, EigenScore separates correct from hallucinated answers better than perplexity, LN-entropy and lexical similarity. The reference numbers are from INSIDE Table 6, LLaMA-2-7B, AUROC with sentence-similarity correctness: EigenScore 78.6, lexical similarity 74.4, LN-entropy 69.9, perplexity 62.2. As a contrast, we run the same pipeline on TriviaQA, where the paper reports no gain for EigenScore and later work (Xia et al. 2025; Kang et al. 2025) reports weaker results. Feature clipping is tested as a secondary claim.

## Repository structure

```
configs/
  base.yaml              paper defaults: sampling, EigenScore, feature clipping, correctness, evaluation
  models.yaml            model registry, backends (transformers / ollama) and what each backend supports
  datasets.yaml          HF dataset ids, splits, sample sizes, prompt templates
  runs/                  one file per experiment; selects model + dataset + methods + overrides
scripts/                 helper modules imported by the notebooks
  config.py              loads and merges base + model + dataset + run, checks backend/method compatibility
  data.py                downloads QA datasets and writes them to notebooks/inputs/ as JSONL
  backends.py            generation interface: Hugging Face transformers (white-box) and Ollama (black-box)
  scores.py              perplexity, LN-entropy, energy, lexical similarity, EigenScore
  clipping.py            memory bank and feature clipping
  correctness.py         ROUGE-L and sentence-similarity correctness labels
  evaluation.py          AUROC, PCC, bootstrap confidence intervals
  pipeline.py            runs one config end to end and writes to notebooks/outputs/
  compare.py             joins our metrics with the paper's tables
notebooks/
  inputs/                local copies of the QA questions (JSONL)
  outputs/               one folder per run: config snapshot, generations, scores, metrics
  00_smoke_test.ipynb ... 04_ollama_blackbox.ipynb, 99_compare_with_paper.ipynb
tables/                  results transcribed from INSIDE and the surveys (see tables/README.md)
docs/                    paper and reading notes
```

## Backends

| Backend | Where | Supports | Methods it can run |
|---|---|---|---|
| `transformers` | Colab GPU (LLaMA-2-7B, 8-bit) | generation, token log-probs, full logits, hidden states, activation hooks | all |
| `ollama` | local machine | generation, token log-probs | perplexity, LN-entropy, lexical similarity |

Ollama's API returns text and token log-probabilities, but not intermediate hidden states. EigenScore (middle-layer embeddings), feature clipping (penultimate-layer activations) and energy (full logits) therefore need the `transformers` backend. `config.py` refuses run configs that ask a backend for a method it cannot provide.

## Usage

```bash
pip install -r requirements.txt
python -m scripts.data --dataset coqa --n 500
```

Then open a notebook in `notebooks/`. Each notebook loads a run config from `configs/runs/`, fetches its inputs, runs the pipeline and writes results to `notebooks/outputs/<run name>/<timestamp>/`. On Colab the first cells clone the repository and install the requirements. LLaMA-2-7B is gated on Hugging Face, so request access and log in with a token first.

## Roadmap

| Status | Task |
|---|---|
| done | One-page brief and choice of review paper |
| done | Repository skeleton, configs, reference tables |
| todo | `TransformersBackend`: load model, greedy reference + K samples, keep log-probs, logits and middle-layer last-token embeddings |
| todo | Smoke test end to end on the tiny model (`00_smoke_test`) |
| todo | Main run: CoQA, LLaMA-2-7B (`01`) |
| todo | Contrast run: TriviaQA (`02`) |
| todo | Feature clipping hook and run (`03`) |
| todo | Optional: Ollama black-box baselines (`04`), K and layer ablations |
| todo | Comparison with paper and surveys (`99`), slides |

## Points the paper leaves underspecified

- Prompt templates and few-shot formatting for each dataset.
- Generation length and stop criteria.
- The exact CoQA / TriviaQA preprocessing and subset used. We follow Lin et al. (2023) where possible.
- Whether feature clipping is applied during sampling of all K answers or only during embedding extraction.

## Remarks

Observations from each run go here.
