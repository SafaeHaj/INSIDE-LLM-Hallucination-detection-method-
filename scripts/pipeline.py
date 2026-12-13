import numpy as np
import pandas as pd

from . import scores
from .backends import make_backend
from .correctness import label
from .data import build_prompt, fetch, load_inputs
from .evaluation import summarize
from .io_utils import new_run_dir, write_jsonl


def score_generation_set(gs, methods, cfg) -> dict:
    out = {}
    if "perplexity" in methods:
        out["perplexity"] = scores.perplexity(gs.reference.token_logprobs)
    if "ln_entropy" in methods:
        out["ln_entropy"] = scores.ln_entropy([s.token_logprobs for s in gs.samples])
    if "energy" in methods:
        out["energy"] = scores.energy(gs.reference.token_logits)
    if "lexical_similarity" in methods:
        out["lexical_similarity"] = scores.lexical_similarity([s.text for s in gs.samples])
    if "eigenscore" in methods:
        out["eigenscore"] = scores.eigenscore(np.stack([s.embedding for s in gs.samples]), cfg["eigenscore"]["alpha"])
    return out


def run(cfg: dict):
    n = cfg["dataset"]["n_questions"]
    fetch(cfg["dataset"]["key"], n, cfg["seed"])
    rows = load_inputs(cfg["dataset"]["key"], n)
    backend = make_backend(cfg)
    if hasattr(backend, "load"):
        backend.load()

    run_dir = new_run_dir(cfg)
    records, generations = [], []
    for row in rows:
        gs = backend.generate(build_prompt(row, cfg["dataset"]["prompt"]))
        record = {"id": row["id"], "reference": gs.reference.text}
        record.update(label(gs.reference.text, row["answers"], cfg))
        record.update(score_generation_set(gs, cfg["methods"], cfg))
        records.append(record)
        generations.append({"id": row["id"], "reference": gs.reference.text, "samples": [s.text for s in gs.samples]})

    write_jsonl(generations, run_dir / "generations.jsonl")
    df = pd.DataFrame(records)
    df.to_csv(run_dir / "scores.csv", index=False)
    summary = summarize(df, cfg["methods"], cfg)
    summary.to_csv(run_dir / "metrics.csv", index=False)
    return run_dir, df, summary
