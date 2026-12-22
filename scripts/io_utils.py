import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from .paths import OUTPUTS, REPO_ROOT


def write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(row: dict, path: Path) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def new_run_dir(cfg: dict, suffix: str = "") -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = OUTPUTS / (cfg["run"]["name"] + suffix) / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir


def latest_run_dir(run_name: str) -> Path:
    runs = sorted((OUTPUTS / run_name).glob("*/"))
    if not runs:
        raise FileNotFoundError(f"No outputs yet for {run_name}")
    return runs[-1]


def embedding_path(run_dir: Path, index: int) -> Path:
    return run_dir / "embeddings" / f"{index:05d}.npy"


def save_embeddings(run_dir: Path, index: int, embeddings: np.ndarray) -> None:
    """K x d sentence embeddings of one question's sampled answers."""
    path = embedding_path(run_dir, index)
    path.parent.mkdir(exist_ok=True)
    np.save(path, embeddings.astype(np.float32))


def load_embeddings(run_dir: Path, index: int) -> np.ndarray:
    return np.load(embedding_path(run_dir, index))


def environment_info(backend=None) -> dict:
    """Software and hardware the run used, for the run_info.json file."""
    info = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
            **git_state()}
    try:
        import torch
        import transformers

        info.update(torch=torch.__version__, transformers=transformers.__version__)
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
            info["gpu_count"] = torch.cuda.device_count()
    except ImportError:
        pass
    model = getattr(backend, "model", None)
    if model is not None:
        info["device"] = str(model.device)
        device_map = getattr(model, "hf_device_map", None)
        if device_map:
            info["device_map_devices"] = sorted({str(d) for d in device_map.values()})
        info["dtype"] = str(model.dtype)
        info["model_revision"] = _cached_revision(model.name_or_path)
    return info


RESULT_PATHS = ("scripts", "configs", "tables", "requirements.txt")


def git_state() -> dict:
    """The code commit a run used, and whether the files that produce results had uncommitted changes.

    Only code, configs and reference tables count: on Colab, notebooks/outputs is replaced by a link
    to Google Drive, which git reports as a deleted tracked file.
    """
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
        changes = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no",
                                  "--", *RESULT_PATHS], check=True, capture_output=True, text=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):  # no git, or not a clone
        return {"git_commit": None, "git_uncommitted_changes": None}
    return {"git_commit": commit, "git_uncommitted_changes": bool(changes)}


def _cached_revision(model_id: str) -> str | None:
    """Commit hash of the Hub snapshot the weights were loaded from (None for a local folder)."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_id, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def write_json(data: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
