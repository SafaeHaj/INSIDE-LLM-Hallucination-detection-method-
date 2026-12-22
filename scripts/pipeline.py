"""Run one experiment end to end: generate, save, then score and evaluate from the saved files.

    python -m scripts.pipeline --run 00_smoke_tiny_coqa
    python -m scripts.pipeline --run 01_coqa_llama2_main --limit 20
    python -m scripts.pipeline --run 03_coqa_llama2_feature_clipping --compare-clipping
    python -m scripts.pipeline --rescore notebooks/outputs/<run>/<timestamp>
    python -m scripts.pipeline --run 01_coqa_llama2_main --resume notebooks/outputs/<run>/<timestamp>
    python -m scripts.pipeline --run 05_coqa_llama2_claim --questions 0:2000
    python -m scripts.pipeline --merge notebooks/outputs/<run>_q0-2000/<timestamp> ...

Scoring always reads generations.jsonl and embeddings/ back from disk, so every run also checks
that its outputs are complete enough to recompute all metrics. A run too long for one session is
split with --questions into shards, which keep the seeds they have in the whole run, and the shards
are joined with --merge. --resume continues an interrupted run, or shard, in its own folder.
"""
import argparse
import copy
import gc
import json
import shutil
import time
import warnings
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
from .io_utils import (append_jsonl, embedding_path, environment_info, load_embeddings, new_run_dir,
                       read_jsonl, save_embeddings, write_json)

# Written by run() and evaluate_run(); merge_runs() joins these, and keeps a shard's other files apart.
DATA_FILES = {"generations.jsonl", "embeddings", "scores.csv"}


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
    subsets are prefixes of larger ones; a shard keeps its question range). A question counts only if
    its record and its embeddings are both on disk; a partly written last line or a record without
    embeddings is dropped. Every question has its own seed, so resumed questions get the same answers
    as in an uninterrupted run.
    """
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        saved = yaml.safe_load(f)
    if _without_question_count(saved) != _without_question_count(cfg):
        raise ValueError(f"{run_dir} was run with a different configuration; start a new run instead")
    start, stop = cfg["dataset"].get("question_range", (0, cfg["dataset"]["n_questions"]))

    path = run_dir / "generations.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    has_embeddings = (run_dir / "embeddings").exists()
    kept = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:  # cut off while being written
            break
        if record["index"] != start + len(kept) or \
                (has_embeddings and not embedding_path(run_dir, record["index"]).exists()):
            break
        kept.append(line)
    if len(kept) > stop - start:
        raise ValueError(f"{run_dir} already holds {len(kept)} questions, more than the {stop - start} asked for")
    if cfg.get("feature_clipping", {}).get("enabled") and 0 < len(kept) < stop - start:
        raise ValueError("A run with feature clipping cannot be resumed: its memory bank of earlier answers is not saved")
    path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return len(kept)


def run(cfg: dict, limit: int | None = None, run_suffix: str = "", resume: Path | None = None,
        questions: tuple[int, int] | None = None):
    """Generate, save and evaluate one run. With resume, continue the run saved in that directory.

    questions=(start, stop) generates only questions start..stop-1 of the run's subset, a shard, into
    <run name>_q<start>-<stop>/; each question keeps the seed and index it has in the whole run.
    """
    if limit:
        cfg = deep_merge(cfg, {"dataset": {"n_questions": limit}})
    n = cfg["dataset"]["n_questions"]
    start, stop = questions if questions is not None else (0, n)
    if questions is not None:
        if not 0 <= start < stop <= n:
            raise ValueError(f"Questions {start}:{stop} are not within the run's {n} questions")
        if cfg.get("feature_clipping", {}).get("enabled"):
            raise ValueError("A shard cannot use feature clipping: its memory bank would start empty, "
                             "unlike in the whole run")
        cfg = deep_merge(cfg, {"dataset": {"question_range": [start, stop]}})
        run_suffix += f"_q{start}-{stop}"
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
    if hasattr(backend, "load") and done < stop - start:
        backend.load()
    loaded = time.time()

    if resume is None:
        run_dir = new_run_dir(cfg, run_suffix)
        print(f"Writing to {run_dir}", flush=True)
    for index in range(start + done, stop):
        row, seed = rows[index], cfg["seed"] + index
        gs = backend.generate(build_prompt(row, cfg["dataset"]["prompt"]), seed=seed)
        # embeddings first: a question counts as saved once its record is written (see completed_questions)
        if all(s.embedding is not None for s in gs.samples):
            save_embeddings(run_dir, index, np.stack([s.embedding for s in gs.samples]))
        append_jsonl(generation_record(index, row, seed, gs), run_dir / "generations.jsonl")
        print(f"[{index - start + 1}/{stop - start}] {time.time() - loaded:7.0f}s  greedy: {gs.reference.text[:60]!r}",
              flush=True)
    generated = time.time()

    clipper = getattr(backend, "clipper", None)
    info = {
        "run": cfg["run"]["name"] + run_suffix,
        "model": cfg["model"]["hf_id"] if "hf_id" in cfg["model"] else cfg["model"].get("ollama_tag"),
        "dataset": cfg["dataset"]["key"],
        "split": cfg["dataset"]["split"],
        "n_questions": stop - start,
        "resumed_after": done,  # questions generated in earlier sessions; the timings below cover this one
        "questions_generated": stop - start - done,
        "seed": cfg["seed"],
        "generation": cfg["generation"],
        "feature_clipping": cfg.get("feature_clipping", {}),
        "started": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "load_seconds": round(loaded - started, 1),
        "generation_seconds": round(generated - loaded, 1),
        "environment": environment_info(backend),
    }
    if questions is not None:
        info["question_range"] = [start, stop]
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


def merge_runs(run_dirs) -> Path:
    """Join the shards of one run, made with --questions, into one folder <run name>/<timestamp>/.

    The shards must have the same configuration and together hold each question of the run once.
    generations.jsonl, embeddings/ and the rows of scores.csv, which each shard computed from its own
    saved files, are joined byte for byte in question order, and metrics.csv is computed again over all
    questions. A shard's other files (config.yaml, run_info.json, metrics.csv, logs) are kept under
    shards/<shard folder>/, and also at the top when every shard has the same copy. --rescore on the
    merged folder recomputes every row from the saved generations.
    """
    shards = []
    for run_dir in map(Path, run_dirs):
        with open(run_dir / "config.yaml", encoding="utf-8") as f:
            shard_cfg = yaml.safe_load(f)
        if "question_range" not in shard_cfg["dataset"]:
            raise ValueError(f"{run_dir} is not a shard: its config.yaml has no question_range")
        shards.append((tuple(shard_cfg["dataset"]["question_range"]), run_dir, shard_cfg))
    shards.sort(key=lambda shard: shard[0])

    cfg = copy.deepcopy(shards[0][2])
    del cfg["dataset"]["question_range"]
    covered, header = 0, None
    for (start, stop), run_dir, shard_cfg in shards:
        rest = copy.deepcopy(shard_cfg)
        del rest["dataset"]["question_range"]
        if rest != cfg:
            raise ValueError(f"{run_dir} and {shards[0][1]} were run with different configurations")
        if start != covered:
            raise ValueError(f"The shards do not cover each question once: {run_dir} starts at question {start}, "
                             f"the shards before it end at {covered}")
        covered = stop
        if not (run_dir / "run_info.json").exists():
            raise ValueError(f"{run_dir} is incomplete: no run_info.json")
        records = read_jsonl(run_dir / "generations.jsonl")
        rows = pd.read_csv(run_dir / "scores.csv", dtype={"id": str}, keep_default_na=False)
        if [r["index"] for r in records] != list(range(start, stop)) or \
                list(rows["id"]) != [str(r["id"]) for r in records]:
            raise ValueError(f"{run_dir} is incomplete: generations.jsonl or scores.csv do not hold "
                             f"questions {start}-{stop - 1}")
        with open(run_dir / "scores.csv", encoding="utf-8", newline="") as f:
            first_line = f.readline()
        if header not in (None, first_line):
            raise ValueError(f"{run_dir}/scores.csv has other columns than the first shard's")
        header = first_line
    if covered != cfg["dataset"]["n_questions"]:
        raise ValueError(f"The shards cover questions 0-{covered - 1}, the run has {cfg['dataset']['n_questions']}")

    merged = new_run_dir(cfg)
    with open(merged / "generations.jsonl", "wb") as generations, \
            open(merged / "scores.csv", "w", encoding="utf-8", newline="") as table:
        table.write(header)
        for (start, stop), run_dir, _ in shards:
            with open(run_dir / "generations.jsonl", "rb") as f:
                shutil.copyfileobj(f, generations)
            with open(run_dir / "scores.csv", encoding="utf-8", newline="") as f:
                f.readline()
                shutil.copyfileobj(f, table)
            for index in range(start, stop):
                if embedding_path(run_dir, index).exists():
                    embedding_path(merged, index).parent.mkdir(exist_ok=True)
                    shutil.copyfile(embedding_path(run_dir, index), embedding_path(merged, index))
            kept = merged / "shards" / run_dir.parent.name
            kept.mkdir(parents=True)
            for path in run_dir.iterdir():
                if path.name not in DATA_FILES:
                    (shutil.copytree if path.is_dir() else shutil.copyfile)(path, kept / path.name)

    df = pd.read_csv(merged / "scores.csv")
    summarize(df, cfg["methods"], cfg).to_csv(merged / "metrics.csv", index=False)

    infos = []
    for _, run_dir, _ in shards:
        with open(run_dir / "run_info.json", encoding="utf-8") as f:
            infos.append({"folder": f"{run_dir.parent.name}/{run_dir.name}", **json.load(f)})
    first = infos[0]
    info = {"run": cfg["run"]["name"], **{k: first[k] for k in ("model", "dataset", "split")},
            "n_questions": len(df), **{k: first[k] for k in ("seed", "generation", "feature_clipping")},
            "merged": datetime.now().isoformat(timespec="seconds"),
            "generation_seconds": round(sum(i["generation_seconds"] for i in infos), 1),
            "environment": first["environment"], "shards": infos}
    differs = sorted({k for i in infos for k in set(i["environment"]) | set(first["environment"])
                      if i["environment"].get(k) != first["environment"].get(k)})
    if differs:
        info["environment_differs_between_shards"] = differs
        warnings.warn(f"The shards ran with different {', '.join(differs)}; see shards in run_info.json")
    write_json(info, merged / "run_info.json")

    shard_dirs = [merged / "shards" / run_dir.parent.name for _, run_dir, _ in shards]
    for path in shard_dirs[0].iterdir():
        copies = [d / path.name for d in shard_dirs]
        if path.is_file() and not (merged / path.name).exists() and \
                all(c.is_file() and c.read_bytes() == path.read_bytes() for c in copies):
            shutil.copyfile(path, merged / path.name)
    return merged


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


def question_range(text: str) -> tuple[int, int]:
    """argparse type of --questions: START:STOP."""
    try:
        start, stop = (int(part) for part in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected START:STOP, e.g. 0:2000, got {text!r}") from None
    return start, stop


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", help="run config name in configs/runs/, e.g. 01_coqa_llama2_main")
    target.add_argument("--rescore", type=Path, help="recompute scores and metrics of an existing run directory")
    target.add_argument("--merge", nargs="+", type=Path, metavar="RUN_DIR",
                        help="join the shards of a run, made with --questions, into one run directory")
    parser.add_argument("--limit", type=int, help="use only the first N questions (debugging)")
    parser.add_argument("--questions", type=question_range, metavar="START:STOP",
                        help="generate only questions START to STOP-1 of the run, a shard to join with --merge")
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
    if args.merge:
        merged = merge_runs(args.merge)
        print(pd.read_csv(merged / "metrics.csv").to_string(index=False))
        print(f"\nSaved to {merged}")
        return
    if args.questions and args.compare_clipping:
        parser.error("--questions cannot be combined with --compare-clipping: feature clipping needs the whole run")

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
        run_dir, _, summary = run(cfg, args.limit, resume=args.resume, questions=args.questions)
        print(summary.to_string(index=False))
        print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
