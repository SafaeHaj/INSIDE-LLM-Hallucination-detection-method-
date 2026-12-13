import json
from datetime import datetime
from pathlib import Path

import yaml

from .paths import OUTPUTS


def write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def new_run_dir(cfg: dict) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = OUTPUTS / cfg["run"]["name"] / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir


def latest_run_dir(run_name: str) -> Path:
    runs = sorted((OUTPUTS / run_name).glob("*/"))
    if not runs:
        raise FileNotFoundError(f"No outputs yet for {run_name}")
    return runs[-1]
