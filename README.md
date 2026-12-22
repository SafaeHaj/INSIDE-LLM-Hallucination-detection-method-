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
  datasets.yaml          data sources, sample sizes, prompt templates, stop strings
  analysis.yaml          settings of the failure analysis, fixed before it was run on LLaMA-2
  runs/                  one file per experiment; selects model + dataset + methods + overrides
scripts/                 helper modules imported by the notebooks
  config.py              loads and merges base + model + dataset + run, checks backend/method compatibility
  data.py                downloads QA datasets and writes seeded subsets to notebooks/inputs/ as JSONL
  backends.py            generation: Hugging Face transformers (white-box) and Ollama (black-box)
  scores.py              perplexity, LN-entropy, energy, lexical similarity, EigenScore
  clipping.py            memory bank and feature clipping hook
  correctness.py         ROUGE-L and sentence-similarity correctness labels
  evaluation.py          AUROC, PCC, bootstrap confidence intervals
  pipeline.py            command line entry point: runs one config end to end, rescoring
  compare.py             joins our metrics with the paper's tables
analysis/                failure analysis of finished runs (reads run folders, never writes to them)
tests/                   unit and end-to-end tests (pytest)
notebooks/
  inputs/                local copies of the QA questions (JSONL, not versioned)
  outputs/               one folder per run (not versioned)
  00_smoke_test.ipynb ... 04_ollama_blackbox.ipynb, 99_compare_with_paper.ipynb
tables/                  results transcribed from INSIDE and the surveys (see tables/README.md)
docs/                    paper and reading notes
```

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`bitsandbytes` (8-bit loading) is installed on Linux only; it needs a CUDA GPU.

### Hugging Face access (LLaMA-2 runs only)

`meta-llama/Llama-2-7b-hf` is gated. Accept the licence on its model page with your Hugging Face account, create a read token, then log in once on the machine that runs the experiments:

```bash
hf auth login
```

or set the `HF_TOKEN` environment variable. On Colab, add the token once in Colab Secrets (key icon on the left) under the name `HF_TOKEN` and turn on notebook access. Notebooks 01–03 read it from there and check access to the model before anything else runs. Never write a token into a notebook, a config file or a commit. The smoke test (TinyLlama) and the unit tests need no login.

## Hardware

| Run | Model | Weights | Peak memory (estimate) | Where it runs |
|---|---|---|---|---|
| tests | tiny random LLaMA (2 layers) | < 10 MB | < 1 GB | any CPU |
| 00 smoke | TinyLlama-1.1B, fp16 | 2.2 GB | ~4 GB | laptop GPU (CUDA or Apple MPS) or CPU |
| 01–03 | LLaMA-2-7B, fp16 | 13.5 GB | ~20 GB | GPU with ≥ 24 GB (A100, L4, A10G) |
| 01–03 | LLaMA-2-7B, `--precision 8bit` | 7 GB | ~13 GB | 16 GB CUDA GPU (Colab T4) |

The peak estimate adds the KV cache of K = 10 sequences: 0.5 MB per token per sequence for LLaMA-2-7B, and CoQA prompts reach 875 tokens (median 410) plus up to 256 new tokens. The sentence-similarity model (`nli-roberta-large`, 1.4 GB) is loaded after generation, when the LLM has been released. 8-bit quantisation is a deviation from the paper (which ran fp16) and slightly changes the activations. A Mac with 18 GB of unified memory cannot hold the fp16 weights next to the operating system, and 8-bit loading is CUDA-only. Each run records its runtime, device and library versions in `run_info.json`.

## Running the experiments

Every experiment is one command. `--limit N` runs only the first N questions; the questions are a fixed seeded shuffle, so a limited run is a prefix of the full one.

```bash
# unit and end-to-end tests (downloads a few MB of tiny models)
python -m pytest tests

# 00 smoke test: TinyLlama, 10 CoQA questions, K = 5 (about a minute on an Apple M3 Pro)
python -m scripts.pipeline --run 00_smoke_tiny_coqa

# 01 main claim: CoQA, LLaMA-2-7B, 500 questions, K = 10
python -m scripts.pipeline --run 01_coqa_llama2_main --limit 20   # check the setup first
python -m scripts.pipeline --run 01_coqa_llama2_main

# 02 contrast: TriviaQA, LLaMA-2-7B
python -m scripts.pipeline --run 02_triviaqa_llama2_contrast

# 03 feature clipping: runs the CoQA config twice, without and with clipping
python -m scripts.pipeline --run 03_coqa_llama2_feature_clipping --compare-clipping

# recompute scores and metrics of a finished run from its saved files
python -m scripts.pipeline --rescore notebooks/outputs/coqa_llama2_main/<timestamp>
```

Options: `--precision {fp32,fp16,bf16,8bit}`, `--device {cuda,mps,cpu}`, `--model-id <path>` (e.g. weights on Google Drive), and `--model tiny-dev` to debug a LLaMA-2 config with TinyLlama. A `--model` run writes to `<run name>__<model>/`, so it is never confused with the real experiment. The notebooks in `notebooks/` call the same functions.

### On Colab (notebooks 01–03)

1. Once: accept the licence on the `meta-llama/Llama-2-7b-hf` model page, create a Hugging Face read token, and add it in Colab Secrets as `HF_TOKEN`. The repository is private, so also create a GitHub fine-grained token with read-only *Contents* access to this repository and add it as `GITHUB_TOKEN`; to open a notebook from GitHub, Colab also asks you to authorize it with GitHub. Turn on notebook access for both secrets.
2. Runtime > Change runtime type > A100 or L4 for fp16. On a 16 GB T4 the GPU cell stops; `PRECISION = "8bit"` there makes the run fit, as a documented deviation.
3. Run the cells in order. The setup cell clones `main`, prints the commit and stops if it predates `fda361a`. The next cells check Hugging Face access and the GPU, and link the outputs to `MyDrive/inside-outputs` so a disconnect loses nothing already written.
4. Run with `LIMIT = 20` first: it checks everything end to end and prints the time per question and the projected time for 500. Then set `LIMIT = None` and run the generation cell again. Use the same runtime type and `PRECISION` for 01, 02 and 03, so the three runs stay comparable.
5. Each run folder (with its `config.yaml` and `run_info.json`, which record the precision, GPU and git commit) stays in Drive; notebook 99 compares the metrics with the paper.

### Outputs

Each run writes `notebooks/outputs/<run name>/<timestamp>/`:

| File | Content |
|---|---|
| `config.yaml` | the full merged configuration: model id, dataset, split, seed, K, sampling parameters, thresholds |
| `run_info.json` | git commit of the code (and whether it had uncommitted changes), model and Hub revision, device, dtype, GPU, library versions, start time, load / generation / scoring time, fraction of clipped features |
| `generations.jsonl` | per question: id, seed, question, reference answers, greedy answer and the K sampled answers, each with token ids, token log-probabilities, token logsumexp and whether it ended on a stop token |
| `embeddings/00000.npy` … | the K × d middle-layer embeddings of each question's sampled answers |
| `scores.csv` | per question: greedy answer, references, ROUGE-L, sentence similarity, both correctness labels, every method's score |
| `metrics.csv` | per method: AUCs (with bootstrap 95 % CI), AUCr, PCC with ROUGE-L and with sentence similarity, accuracy |

Scores and metrics are always computed from `generations.jsonl` and `embeddings/` read back from disk, so `--rescore` reproduces them exactly. With `--compare-clipping`, the clipping run's folder also holds `comparison_no_fc_vs_fc.csv`.

## Failure analysis

Our contribution beyond the reproduction: when and why does EigenScore fail? `analysis/` is separate from the pipeline, reads finished run folders and never changes them.

```bash
python -m analysis.run notebooks/outputs/coqa_llama2_main/<timestamp> notebooks/outputs/triviaqa_llama2_contrast/<timestamp>
```

It writes `notebooks/outputs/failure_analysis/<timestamp>/`: `report.md`, and per run `tables/` (CSV), `figures/` (PNG and PDF) and `findings.json`. `--no-semantic` skips the NLI model (1.7 GB download).

| Question | How it is tested |
|---|---|
| Does EigenScore only count different answers? | Repeated answers have identical embeddings, so they add only eigenvalues at the α floor. We compare EigenScore with the plain count of different answers (paired AUROC gap), and compute its AUROC among questions with the same count (exploratory): above 50 means that EigenScore holds some information the count lacks. That can be how often each answer is repeated, so it is not proof of a contribution from the hidden states. |
| A. Answer length | AUROC and error rates per length quantile; correlation with length among correct and among wrong answers separately, and with correctness and the count of different answers held fixed; AUROC at equal length |
| B. Score distributions | overlap of the classes, misses and false alarms with a cross-fitted G-mean threshold, most extreme examples |
| C. Semantic uncertainty or harmless variation? | Answers are grouped by meaning with an NLI model (`cross-encoder/nli-deberta-v3-large`). Paraphrases are then given one shared embedding and EigenScore is recomputed: the drop is the part of the score due to wording. We test whether this merged score detects errors better, and how often correct answers that vary only in wording are flagged |
| Do hidden states encode meaning beyond wording? | Within a question, are answers with different meanings further apart than paraphrases? The raw comparison is not informative, because paraphrases share words and last tokens (the embedding is the last-token state), so the conclusion uses only pairs with similar wording |
| D. Question characteristics | CoQA domain (metadata); question form, reference answer type and context dependence (documented rules in `analysis/questions.py`) |

- **Statistics.** 95 % intervals resample whole CoQA stories, since questions about one story are not independent. Group gaps are Holm-corrected; all other results of this analysis are exploratory and uncorrected. Groups under 50 questions, or with under 15 correct or wrong answers, get no metrics.
- **Two definitions of "same meaning".** Strict: each answer entails the other (Kuhn et al. 2023). Lenient: one entails the other and neither contradicts. On a 60-question TinyLlama debug run the strict rule often split answers that only add detail, and the wording share of EigenScore went from 17 % (strict) to 56 % (lenient). Every semantic conclusion is therefore reported under both, and marked when they disagree.
- **Evidence rule.** Runs with a debug model or fewer than 200 questions are refused; `--allow-debug` accepts them, but the report then answers no research question.
- **Sample size.** At an AUROC of 78.6, the 95 % margin is about ±4 points for 500 questions and ±8 for a quarter of them. Subgroup differences need more: `--limit 2000` (or `LIMIT = 2000` in the notebooks) runs 2,000 questions, of which the first 500 are the configured ones.
- **Limits.** Everything is observational. The NLI model sees the question but not the CoQA passage; check `tables/semantic_audit.csv` by hand before relying on analysis C.

### Does EigenScore beat counting answers?

The shortest version of the question, in one table and one figure (`analysis/baseline.py`):

```bash
python -m analysis.baseline notebooks/outputs/coqa_llama2_feature_clipping_fc_off/<timestamp> --fc notebooks/outputs/coqa_llama2_feature_clipping_fc_on/<timestamp>
```

Notebook `03` with `LIMIT = None` produces both folders. Without `--fc`, any single run works and the clipping rows are left out. Results go to `notebooks/outputs/baseline_comparison/<timestamp>/`: `report.md`, `comparison.png`/`.pdf`, `auroc.csv` and `differences.csv`.

- **Baseline.** The number of different answers among the K samples. Answers are the same if they are equal after lower-casing, deleting punctuation and a/an/the, and collapsing white space. The count on exact tokens is reported as a robustness check.
- **Main comparison**, chosen before the count was computed on LLaMA-2 (EigenScore's own result was already known): EigenScore minus the count, correctness by sentence similarity. EigenScore with feature clipping is compared with EigenScore, with the count, and with the count over its own samples, because clipping changes the samples.
- **Data checks.** The two runs must have the same questions, seeds, reference answers, greedy answers and correctness labels, or the comparison stops. The report also confirms that texts and hidden states belong to the same samples, and that samples differ only where clipping was active.
- **Decision rule.** A method is called better only if the paired 95 % interval of the AUROC difference excludes 0. Otherwise the comparison is *inconclusive*: no improvement was detected, which is not evidence that the methods are equivalent. We set no equivalence margin in advance and claim no equivalence.
- **Evidence.** Debug runs are refused unless `--allow-debug` is given, and then marked as not evidence.

#### Results on LLaMA-2-7B (December 2026)

Run 03 from Kaggle: 500 CoQA questions from 318 stories, generated without and with clipping (code `74060cd`, `NousResearch/Llama-2-7b-hf` revision `8efe6c9`, fp16, 2 × T4). 326 greedy answers are wrong and 174 correct by sentence similarity. All data checks passed: questions, reference answers, seeds, greedy answers and labels are identical in both runs, and clipping was active for 497 questions and changed the samples of 298.

| Method | AUROC, sentence similarity [95 % CI] | AUROC, ROUGE-L [95 % CI] |
|---|---|---|
| EigenScore | 78.0 [73.8, 82.1] | 78.7 [74.3, 82.9] |
| Distinct answers | 78.1 [74.0, 82.2] | 78.1 [73.7, 82.2] |
| Distinct answers (exact tokens) | 77.5 [73.2, 81.5] | 77.7 [73.4, 81.8] |
| EigenScore + FC | 77.6 [73.3, 81.7] | 78.6 [74.3, 82.8] |
| Distinct answers (FC samples) | 78.3 [74.1, 82.5] | 78.9 [74.5, 83.0] |

| Paired difference in AUROC points | Sentence similarity [95 % CI] | ROUGE-L [95 % CI] | Verdict |
|---|---|---|---|
| **EigenScore minus distinct answers** (main comparison) | **-0.1 [-1.7, 1.7]** | 0.6 [-1.2, 2.4] | inconclusive |
| EigenScore minus distinct answers (exact tokens) | 0.6 [-0.7, 1.9] | 1.0 [-0.5, 2.5] | inconclusive |
| EigenScore + FC minus EigenScore | -0.4 [-1.5, 0.6] | -0.0 [-1.2, 1.0] | inconclusive |
| EigenScore + FC minus distinct answers | -0.5 [-2.6, 1.5] | 0.6 [-1.5, 2.6] | inconclusive |
| EigenScore + FC minus distinct answers (FC samples) | -0.7 [-2.5, 1.0] | -0.2 [-2.1, 1.5] | inconclusive |

- **Main result: no improvement over counting was detected.** EigenScore separates wrong from correct answers well, but so does the count. The comparison is inconclusive, not evidence of equivalence: any difference inside the interval, up to 1.7 points either way, remains compatible with the data.
- **Exploratory: a weak signal at equal count.** Wrong and correct answers are compared only within groups of questions with the same number of different answers (exact tokens). The AUROC over these pairs is 58.4 [52.5, 64.5], where 50 is chance. Three reasons for caution: only 4,834 of the 56,724 wrong-correct pairs (8.5 %) share a count; the interval is not corrected for multiple comparisons, and with the normalised count of the main comparison it almost reaches 50 (57.0 [50.9, 63.4], computed from `questions.csv`); and EigenScore also depends on how often each answer is repeated (9 + 1 against 5 + 5), which the count ignores. The result therefore does not show that the hidden states themselves add information.
- **No improvement from feature clipping was detected.** The comparison is inconclusive and does not show that clipping has no effect. The paper reports +1.1 points for LLaMA-7B, a different model.
- **Exploratory: meaning or wording?** Unresolved. Wording alone accounts for 29 % of EigenScore's rise under the strict definition of "same meaning" and 62 % under the lenient one. The NLI labels behind these shares have not been checked by hand.
- **Scope.** One model (a re-upload of Meta's weights, not verified to be identical), one dataset, one temperature and layer, automatic correctness labels. The secondary intervals are not corrected for multiple comparisons.

## How the implementation follows the paper

Where the paper is silent, we follow the authors' official code ([D2I-ai/eigenscore](https://github.com/D2I-ai/eigenscore)), which builds on Kuhn et al. (2023) and Lin et al. (2023).

**Generation** (`scripts/backends.py`). For each question, one greedy answer and K = 10 sampled answers (temperature 0.5, top-p 0.99, top-k 5) from the same prompt. Every decoding parameter is set explicitly, and the checkpoint's own `generation_config.json` is discarded on load except for the token ids: LLaMA-2's sets `do_sample: true` with its own temperature and top-p, and transformers 4.50–4.5x merges such values into ours for checkpoints saved with transformers ≥ 4.50 (for example a copy saved to Google Drive), which would turn the greedy answer into a sampled one. Sampling is seeded per question (`seed + question index`), so any question can be regenerated on its own. An answer ends at the first stop token or EOS; the stop token is scored but not part of the answer text.

**What each score uses.**

| Score | Answers | Quantity |
|---|---|---|
| Perplexity (Eq. 1) | greedy | mean negative log-probability of the generated tokens |
| Energy | greedy | mean over tokens of −logsumexp(logits), T = 1 |
| LN-Entropy (Eq. 2) | K samples | mean over samples of the length-normalised negative log-probability |
| Lexical Similarity | K samples | mean pairwise ROUGE-L |
| EigenScore (Eq. 4–6) | K samples | mean log-eigenvalue of Σ + αI, α = 10⁻³ |
| correctness label | greedy | ROUGE-L > 0.5 / nli-roberta-large cosine > 0.9, best over the reference answers |

Token log-probabilities are those of the tokens actually generated, under the model's own distribution (raw logits, temperature 1), not under the temperature-scaled and truncated sampling distribution. For the greedy answer this is the maximum softmax probability of the paper's notation. Only two numbers per token are kept (log-probability and logsumexp); the vocabulary logits are reduced right after each `generate()` call.

**Sentence embedding.** The paper uses "the last token embedding in the middle layer, layer index int(L/2)". In Hugging Face's `hidden_states` tuple, index 0 is the token embedding and index i the output of block i, so we take `hidden_states[L // 2]` (16 for LLaMA-2-7B), the same index as the official code. Figure 3 of the paper calls it "layer 17" because it counts the embedding layer as 1. A forward hook on block L/2 records the last position of every forward pass. The embedding is the state at the last answer token, i.e. the pass in which that token is the input (the pass that emits the stop token). A test recomputes it with a separate forward pass.

**EigenScore.** Σ = Zᵀ J_d Z / (d − 1): J_d centres each embedding over its d features (Eq. 4), and the 1/(d − 1) factor is what `torch.cov` applies in the official code. It matters because α = 10⁻³ is only small relative to that scale. We use the natural log (Eq. 6); the official code uses log10, which rescales the score without changing AUROC or PCC. A test checks our value against the official function.

**Data.** CoQA: the 7,983 questions of the official dev file, prompt `"{story} Q: {question} A:"` without the conversation history, references = gold answer + the three additional annotations (only the Stanford file has these, not the Hugging Face copy). TriviaQA: rc.nocontext validation, deduplicated to 9,960 questions, the official one-shot prompt `"Answer these questions:\nQ: In Scotland a bothy/bothie is a?\nA: House\nQ: …\nA:"`, scored against `answer.value` as in the official code. Stop tokens are the official ones: CoQA stops at `.` and newline; TriviaQA at newline and the stand-alone forms of `,` and `.`, so `Sgt. Pepper` stays whole.

**Feature clipping** (`scripts/clipping.py`). The official repository does not contain it. Our reading:
- *Layer.* "Penultimate layer" as in the OOD methods the paper builds on (ReAct): the feature vector entering the final linear layer, i.e. the input of the LM head. Clipping there changes the next-token distribution, which is why LN-Entropy and Lexical Similarity change too in Table 2.
- *Memory bank.* A FIFO of the last N = 3000 feature vectors, one per sequence per decoding step (at prefill, one copy of the shared prompt). Thresholds per neuron are the 0.2th and 99.8th percentiles (p = 0.2 means 0.2 %), with NumPy's linear interpolation.
- *When.* Only for the K sampled answers, so the greedy answer and therefore the correctness labels are identical with and without clipping. Clipping starts once the bank is full (after 13 CoQA questions in our TinyLlama run; it depends on answer lengths); earlier, percentiles over a few tokens would just be their min and max. `clipping_active` in `scores.csv` marks the clipped questions.
- *KV cache.* Each decoding pass sees one new position, and the cache holds keys and values of the decoder blocks, upstream of the LM head, so nothing is clipped twice.

## Deviations from the paper and known limitations

- **Model and precision.** LLaMA-2-7B (paper Table 6) instead of LLaMA-7B (Table 1). fp16 as in the official code; `--precision 8bit` on a 16 GB GPU is a further deviation.
- **Subset.** 500 seeded questions per dataset instead of the full sets, reported with bootstrap 95 % confidence intervals.
- **top-k = 5** as stated in the paper; the official `pipeline/generate.py` defaults to `--top_k 10`.
- **LN-Entropy** follows Eq. 2: the log-probability of each sampled token under the model's distribution. The official code instead takes, at each step, the maximum probability of the *processed* sampling distribution (temperature 0.5, top-k, top-p), which is not the probability of the sampled token.
- **Energy** uses the raw logits of the greedy answer; the official code uses the processed scores, which differ only where a banned word is masked.
- **Embedding token for answers ending in EOS.** The official code indexes `hidden_states[num_tokens - 2]`; for answers ending in a stop token (`.`, newline) this is the same token as ours, for answers ending in EOS it is one token earlier.
- **Seeds.** The official code seeds once (2023); we seed each question with `42 + index`, so any question can be regenerated alone. This changes which samples are drawn, not the protocol.
- **`max_new_tokens = 256`** as in the official code (the paper does not say); answers normally stop far earlier.
- **Banned words.** The official CoQA config bans the first token of framing words such as "Question:"; we ban the full token sequences of `Question:`, `Answer:`, `Q:`, which avoids banning common single tokens.
- **Stopping is token-based**, as in the official code: a period merged into another token (e.g. `").`) does not end the answer, which then runs to the next newline or stop token.
- **Feature clipping** is our interpretation (see above); the first questions of a run, until the bank holds 3,000 features, are not clipped.
- **MPS only:** transformers runs one discarded extra forward pass per `generate()`; it is excluded from the embeddings, but with clipping enabled its features enter the memory bank. CUDA does not do this.
- **TriviaQA has no LLaMA-2-7B row in the paper**; the comparison point is LLaMA-7B (Table 1).

## Validation status

| What | Status |
|---|---|
| Unit and end-to-end tests (`pytest tests`) | 57 pipeline tests passed on transformers 5.27.1 and 4.56.2; all 119 tests, including the 62 of `analysis/`, passed on 5.27.1 |
| 00 smoke test, TinyLlama, 10 CoQA questions | executed from the command line and as a notebook (identical metrics) |
| Configs 01, 02, 03 with `--model tiny-dev` (20, 20 and 60 questions) | executed, all outputs produced; for 03, greedy answers and labels identical with and without clipping, 0.47 % of LM-head features clipped (≈ 0.4 % expected from two 0.2 % tails) |
| 01, 02 with LLaMA-2-7B, 500 questions | executed on Kaggle; not analysed on this branch |
| 03 with LLaMA-2-7B, 500 CoQA questions, without and with clipping | executed on Kaggle (fp16, 2 × T4); analysed under "Does EigenScore beat counting answers?" |

The TinyLlama runs only show that the pipeline works on real data; their metrics are not a reproduction of anything (TinyLlama is not in the paper and the samples are tiny).

## Troubleshooting

| Problem | Fix |
|---|---|
| `401` / `GatedRepoError` for `meta-llama/Llama-2-7b-hf` | accept the licence on the model page, then `hf auth login` (or set `HF_TOKEN`) |
| `precision '8bit' needs bitsandbytes on a CUDA GPU` | use `--precision fp16` on a ≥ 24 GB GPU, or run on a CUDA machine |
| CUDA out of memory with fp16 on a 16 GB GPU | `--precision 8bit` |
| `configs/models.yaml says N layers` | the checkpoint does not match its models.yaml entry; fix `num_layers` there |
| `AUROC undefined: all answers have the same correctness label` | the subset is too small or the model gets everything wrong; use more questions |
| old input files after changing `datasets.yaml` | delete `notebooks/inputs/<dataset>_n<N>.jsonl` or run `python -m scripts.data --dataset coqa --n 500 --force` |
| Colab disconnects during a long run | runs are not resumable. With `SAVE_TO_DRIVE = True` (the default in notebooks 01–03) the questions finished so far are already in `MyDrive/inside-outputs`; re-running starts the run over in a new folder |
| `SecretNotFoundError: HF_TOKEN` or `GITHUB_TOKEN` | add the token in Colab Secrets under that name and allow this notebook to access it |
| `git failed: ... Authentication failed` | `GITHUB_TOKEN` is wrong, expired, or lacks read access to this repository |
| `This checkout predates commit fda361a` | the Colab copy is old: re-run the setup cell, which pulls the latest `main` |
| `... GiB is likely too little for fp16` | choose an A100 or L4 runtime, or set `PRECISION = "8bit"` in that cell (a documented deviation) |

## Roadmap

| Status | Task |
|---|---|
| done | One-page brief and choice of review paper |
| done | Repository skeleton, configs, reference tables |
| done | `TransformersBackend`: greedy reference + K samples, token log-probs, logsumexp, middle-layer last-token embeddings |
| done | Smoke test end to end on the tiny model (`00_smoke_test`) |
| done | Feature clipping hook, memory bank, with/without comparison |
| done | Colab setup: secrets, GPU and commit checks, outputs on Drive |
| done | Failure-analysis workflow (`analysis/`) |
| done | Main run: CoQA, LLaMA-2-7B (`01`), on Kaggle |
| done | Contrast run: TriviaQA (`02`), on Kaggle |
| done | Feature clipping run (`03`), on Kaggle |
| todo | Optional: Ollama black-box baselines (`04`), K and layer ablations |
| done | EigenScore against counting answers (`analysis/baseline.py`) on LLaMA-2 CoQA |
| todo | Hand check of the NLI labels (`semantic_audit.csv`); failure analysis of the TriviaQA run |
| todo | Comparison with paper and surveys (`99`), slides |

## Remarks

Observations from each run go here.
