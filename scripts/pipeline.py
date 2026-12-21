"""Run one experiment end to end: generate, save, then score and evaluate from the saved files.

    python -m scripts.pipeline --run 00_smoke_tiny_coqa
    python -m scripts.pipeline --run 01_coqa_llama2_main --limit 20
    python -m scripts.pipeline --run 03_coqa_llama2_feature_clipping --compare-clipping
    python -m scripts.pipeline --rescore notebooks/outputs/<run>/<timestamp>
    python -m scripts.pipeline --run 01_coqa_llama2_main --resume notebooks/outputs/<run>/<timestamp>

Scoring always reads generations.jsonl and embeddings/ back from disk, so every run also checks
that its outputs are complete enough to recompute all metrics.
"""
import argparse
import gc
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import scores
from .backends import Generation, GenerationSet, make_backend
from .config import deep_merge, load_run, swap_model
from .correctness import label
from .data import build_prompt, fetch, load_inputs
from .evaluation import summarize
from .io_utils import (append_jsonl, embedding_path, environment_info, load_embeddings, new_run_dir, read_jsonl,
                       save_embeddings, write_json)


def score_generation_set(gs: GenerationSet, methods, cfg) -> dict:
    out = {}
    if "perplexity" in methods:
        out["perplexity"] = scores.perplexity(gs.reference.token_logprobs)
    if "ln_entropy" in methods:
        out["ln_entropy"] = scores.ln_entropy([s.token_logprobs for s in gs.samples])
    if "energy" in methods:
        out["energy"] = scores.energy(gs.reference.token_logsumexp)
    if "lexical_similarity" in methods:
        out["lexical_similarity"] = scores.lexical_similarity([s.text for s in gs.samples])
    if "eigenscore" in methods:
        out["eigenscore"] = scores.eigenscore(np.stack([s.embedding for s in gs.samples]), cfg["eigenscore"]["alpha"])
    return out


def generation_record(index: int, row: dict, seed: int, gs: GenerationSet) -> dict:
    return {
        "index": index,
        "id": row["id"],
        "seed": seed,
        "question": row.get("question"),
        "answers": row["answers"],
        "clipping_active": gs.clipping_active,
        "reference": gs.reference.to_dict(),
        "samples": [s.to_dict() for s in gs.samples],
    }


def load_generation_sets(run_dir: Path) -> list[tuple[dict, GenerationSet]]:
    """Rebuild the GenerationSets of a run from generations.jsonl and embeddings/."""
    loaded = []
    for record in read_jsonl(run_dir / "generations.jsonl"):
        samples = [Generation.from_dict(s) for s in record["samples"]]
        if (run_dir / "embeddings").exists():
            for sample, embedding in zip(samples, load_embeddings(run_dir, record["index"])):
                sample.embedding = embedding
        gs = GenerationSet(prompt="", reference=Generation.from_dict(record["reference"]), samples=samples,
                           clipping_active=record["clipping_active"])
        loaded.append((record, gs))
    return loaded


def evaluate_run(run_dir: Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correctness labels of the greedy answers, method scores, and the AUROC/PCC summary."""
    rows = []
    for record, gs in load_generation_sets(run_dir):
        row = {"id": record["id"], "reference": gs.reference.text, "answers": " || ".join(record["answers"]),
               "reference_stopped": gs.reference.stopped, "clipping_active": record["clipping_active"]}
        row.update(label(gs.reference.text, record["answers"], cfg))
        row.update(score_generation_set(gs, cfg["methods"], cfg))
        rows.append(row)
    df = pd.DataFrame(rows)
    summary = summarize(df, cfg["methods"], cfg)
    df.to_csv(run_dir / "scores.csv", index=False)
    summary.to_csv(run_dir / "metrics.csv", index=False)
    return df, summary


def _without_question_count(cfg: dict) -> str:
    cfg = json.loads(json.dumps(cfg))
    cfg["dataset"].pop("n_questions", None)
    return json.dumps(cfg, sort_keys=True)


def completed_questions(run_dir: Path, cfg: dict) -> int:
    """Prepare an interrupted run for resuming; return how many questions it has completely saved.

    The run must have used the same configuration (the number of questions may grow, since smaller
    subsets are prefixes of larger ones). A question counts only if its record and its embeddings
    are both on disk; a partly written last line or a record without embeddings is dropped. Every
    question has its own seed, so resumed questions get the same answers as in an uninterrupted run.
    """
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        saved = yaml.safe_load(f)
    if _without_question_count(saved) != _without_question_count(cfg):
        raise ValueError(f"{run_dir} was run with a different configuration; start a new run instead")

    path = run_dir / "generations.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    has_embeddings = (run_dir / "embeddings").exists()
    kept = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:  # cut off while being written
            break
        if record["index"] != len(kept) or (has_embeddings and not embedding_path(run_dir, record["index"]).exists()):
            break
        kept.append(line)
    if len(kept) > cfg["dataset"]["n_questions"]:
        raise ValueError(f"{run_dir} already holds {len(kept)} questions, more than the {cfg['dataset']['n_questions']} asked for")
    if cfg.get("feature_clipping", {}).get("enabled") and 0 < len(kept) < cfg["dataset"]["n_questions"]:
        raise ValueError("A run with feature clipping cannot be resumed: its memory bank of earlier answers is not saved")
    path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return len(kept)


def run(cfg: dict, limit: int | None = None, run_suffix: str = "", resume: Path | None = None):
    """Generate, save and evaluate one run. With resume, continue the run saved in that directory."""
    if limit:
        cfg = deep_merge(cfg, {"dataset": {"n_questions": limit}})
    n = cfg["dataset"]["n_questions"]
    fetch(cfg["dataset"]["key"], n, cfg["seed"])
    rows = load_inputs(cfg["dataset"]["key"], n)

    if resume is not None:
        run_dir = Path(resume)
        done = completed_questions(run_dir, cfg)
        print(f"Resuming {run_dir} after {done} saved questions", flush=True)
    else:
        done = 0

    started = time.time()
    backend = make_backend(cfg)
    if hasattr(backend, "load") and done < len(rows):
        backend.load()
    loaded = time.time()

    if resume is None:
        run_dir = new_run_dir(cfg, run_suffix)
        print(f"Writing to {run_dir}", flush=True)
    for index, row in enumerate(rows):
        if index < done:
            continue
        seed = cfg["seed"] + index
        gs = backend.generate(build_prompt(row, cfg["dataset"]["prompt"]), seed=seed)
        # embeddings first: a question counts as saved once its record is written (see completed_questions)
        if all(s.embedding is not None for s in gs.samples):
            save_embeddings(run_dir, index, np.stack([s.embedding for s in gs.samples]))
        append_jsonl(generation_record(index, row, seed, gs), run_dir / "generations.jsonl")
        print(f"[{index + 1}/{len(rows)}] {time.time() - loaded:7.0f}s  greedy: {gs.reference.text[:60]!r}", flush=True)
    generated = time.time()

    clipper = getattr(backend, "clipper", None)
    info = {
        "run": cfg["run"]["name"] + run_suffix,
        "model": cfg["model"]["hf_id"] if "hf_id" in cfg["model"] else cfg["model"].get("ollama_tag"),
        "dataset": cfg["dataset"]["key"],
        "split": cfg["dataset"]["split"],
        "n_questions": len(rows),
        "resumed_after": done,  # questions generated in earlier sessions; the timings below cover this one
        "questions_generated": len(rows) - done,
        "seed": cfg["seed"],
        "generation": cfg["generation"],
        "feature_clipping": cfg.get("feature_clipping", {}),
        "started": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "load_seconds": round(loaded - started, 1),
        "generation_seconds": round(generated - loaded, 1),
        "environment": environment_info(backend),
    }
    if clipper is not None:
        info["clipped_feature_fraction"] = clipper.clipped_features / max(clipper.seen_features, 1)
    del backend, clipper
    _release_accelerator_memory()

    df, summary = evaluate_run(run_dir, cfg)
    info["scoring_seconds"] = round(time.time() - generated, 1)
    write_json(info, run_dir / "run_info.json")
    return run_dir, df, summary


def run_clipping_comparison(cfg: dict, limit: int | None = None):
    """Same questions, seeds and evaluation, without and with feature clipping (Table 2)."""
    off_dir, off_df, off = run(deep_merge(cfg, {"feature_clipping": {"enabled": False}}), limit, "_fc_off")
    on_dir, on_df, on = run(deep_merge(cfg, {"feature_clipping": {"enabled": True}}), limit, "_fc_on")
    if not (off_df["reference"].values == on_df["reference"].values).all():
        raise RuntimeError("Greedy answers differ between the two runs, so the correctness labels are not comparable")
    comparison = off.merge(on, on="method", suffixes=("_no_fc", "_fc"))
    comparison["delta_auc_s"] = comparison["auc_s_fc"] - comparison["auc_s_no_fc"]
    comparison["delta_pcc"] = comparison["pcc_fc"] - comparison["pcc_no_fc"]
    comparison.to_csv(on_dir / "comparison_no_fc_vs_fc.csv", index=False)
    return off_dir, on_dir, comparison


def rescore(run_dir: Path):
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return evaluate_run(run_dir, cfg)


def _release_accelerator_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", help="run config name in configs/runs/, e.g. 01_coqa_llama2_main")
    target.add_argument("--rescore", type=Path, help="recompute scores and metrics of an existing run directory")
    parser.add_argument("--limit", type=int, help="use only the first N questions (debugging)")
    parser.add_argument("--model", help="another model key from configs/models.yaml, e.g. tiny-dev (debugging)")
    parser.add_argument("--device", help="cuda, mps or cpu (default: auto)")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16", "8bit"])
    parser.add_argument("--model-id", help="override the Hugging Face model id, e.g. a local path")
    parser.add_argument("--compare-clipping", action="store_true", help="run without and with feature clipping")
    parser.add_argument("--resume", type=Path, help="continue an interrupted run saved in this directory")
    args = parser.parse_args()

    if args.rescore:
        _, summary = rescore(args.rescore)
        print(summary.to_string(index=False))
        return

    cfg = load_run(args.run)
    if args.model:
        cfg = swap_model(cfg, args.model)
    model_overrides = {k: v for k, v in {"device": args.device, "precision": args.precision,
                                         "hf_id": args.model_id}.items() if v}
    cfg = deep_merge(cfg, {"model": model_overrides})
    if args.compare_clipping:
        _, on_dir, comparison = run_clipping_comparison(cfg, args.limit)
        print(comparison.to_string(index=False))
        print(f"\nSaved to {on_dir}")
    else:
        run_dir, _, summary = run(cfg, args.limit, resume=args.resume)
        print(summary.to_string(index=False))
        print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
