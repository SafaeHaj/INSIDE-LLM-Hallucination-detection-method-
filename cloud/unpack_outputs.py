"""Unpack a downloaded Kaggle kernel output into the repository layout.

    kaggle kernels output <user>/<kernel> -p <empty folder>
    python -I cloud/unpack_outputs.py <that folder> [<repository root>]

runs/<step>.tar holds outputs/<run>/<timestamp>/...: it is extracted into notebooks/, and the step's
console log and the session's pip freeze are copied into each run folder as console.log and
pip_freeze.txt. inputs.tar holds the question subsets (inputs/*.jsonl). Only paths under outputs/
and inputs/ are extracted, with tarfile's "data" filter.
"""
import json
import shutil
import sys
import tarfile
from pathlib import Path

src = Path(sys.argv[1])
repo = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1]
notebooks = repo / "notebooks"
summary = json.loads((src / "summary.json").read_text()) if (src / "summary.json").exists() else {}

for archive in sorted((src / "runs").glob("*.tar")):
    step = archive.stem
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("outputs/")]
        tar.extractall(notebooks, members=members, filter="data")
    run_dirs = sorted({"/".join(Path(m.name).parts[1:3]) for m in members if len(Path(m.name).parts) >= 3})
    for rel in run_dirs:
        run_dir = notebooks / "outputs" / rel
        if (src / "logs" / f"{step}.log").exists():
            shutil.copy(src / "logs" / f"{step}.log", run_dir / "console.log")
        if (src / "logs" / "pip-freeze.txt").exists():
            shutil.copy(src / "logs" / "pip-freeze.txt", run_dir / "pip_freeze.txt")
        print(f"{step}: notebooks/outputs/{rel}")

if (src / "inputs.tar").exists():
    with tarfile.open(src / "inputs.tar") as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("inputs/")]
        tar.extractall(notebooks, members=members, filter="data")
    print("inputs:", ", ".join(sorted(Path(m.name).name for m in members)))

print(json.dumps({k: v for k, v in summary.items() if k != "weights"}, indent=2))
