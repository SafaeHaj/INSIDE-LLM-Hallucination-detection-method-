from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
RUNS = CONFIGS / "runs"
TABLES = REPO_ROOT / "tables"
INPUTS = REPO_ROOT / "notebooks" / "inputs"
OUTPUTS = REPO_ROOT / "notebooks" / "outputs"
