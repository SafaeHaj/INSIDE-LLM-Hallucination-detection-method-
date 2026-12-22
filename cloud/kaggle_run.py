"""Run the INSIDE reproduction on a free Kaggle GPU (T4 x2) as a Kaggle script kernel.

The code comes from a private Kaggle dataset that holds a git bundle of this repository and the
uncommitted local patch, so every run_info.json records the exact commit. LLaMA-2-7B is loaded from
an ungated mirror whose weights are byte-identical to meta-llama/Llama-2-7b-hf (README, "Without
gated access"), so no Hugging Face token is needed. Each finished step is archived to /kaggle/working/,
which `kaggle kernels output` downloads; cloud/unpack_outputs.py unpacks it into notebooks/.

STEPS is set before each push (README.md, "On Kaggle"). With only "env" and "pytest", the kernel
needs no GPU, so the tests can run on a CPU session, which uses none of the weekly GPU quota.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

STEPS = ["env", "pytest", "weights", "claim_q0-2000"]
MIRROR = "NousResearch/Llama-2-7b-hf"
MIRROR_REVISION = "8efe6c9b93655b934e27bd9981e3ec13e55aee9d"
PIPELINE = {
    "smoke": ["--run", "00_smoke_tiny_coqa"],
    "check01": ["--run", "01_coqa_llama2_main", "--model-id", MIRROR, "--limit", "20"],
    "run01": ["--run", "01_coqa_llama2_main", "--model-id", MIRROR],
    "run02": ["--run", "02_triviaqa_llama2_contrast", "--model-id", MIRROR],
    "run03": ["--run", "03_coqa_llama2_feature_clipping", "--model-id", MIRROR, "--compare-clipping"],
    # 05, 4,000 CoQA questions: one shard per session, two sessions in parallel (about 3.8 h each),
    # joined with --merge afterwards
    "claim_q0-2000": ["--run", "05_coqa_llama2_claim", "--model-id", MIRROR, "--questions", "0:2000"],
    "claim_q2000-4000": ["--run", "05_coqa_llama2_claim", "--model-id", MIRROR, "--questions", "2000:4000"],
}
NO_GPU_STEPS = {"env", "pytest"}
# Kaggle's CUDA build of torch matches its driver, so the torch stack is never reinstalled
TORCH_STACK = {"torch", "torchvision", "torchaudio", "triton"}

REPO = Path("/tmp/inside")
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
os.environ["HF_HOME"] = "/tmp/hf"            # the 13.5 GB of weights must not land in the saved output
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"
# Run 05's first session ran out of memory on GPU 0 at an 807-word story, 4.87 GiB being reserved by PyTorch
# but unallocated: expandable segments stop that fragmentation. Only the allocator changes, no computation.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
summary = {"steps": {}, "mirror": MIRROR, "mirror_revision": MIRROR_REVISION}


def sh(cmd, log_name, cwd=REPO, check=True):
    """Run a command, stream its output to stdout and to logs/<log_name>.log."""
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"\n$ {' '.join(map(str, cmd))}", flush=True)
    with open(LOGS / f"{log_name}.log", "a", encoding="utf-8") as log:
        proc = subprocess.Popen(list(map(str, cmd)), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
    if check and proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} exited with {proc.returncode} (see logs/{log_name}.log)")
    return proc.returncode


def check_session():
    """GPU and internet both need a phone-verified Kaggle account; without it Kaggle silently runs the
    session on its CPU image, so this is checked before anything is installed."""
    import shutil
    import urllib.request

    try:
        urllib.request.urlopen("https://huggingface.co/api/models/" + MIRROR, timeout=15)
        internet = True
    except OSError as exc:
        internet = f"no ({exc})"
    gpu = shutil.which("nvidia-smi") is not None
    need_gpu = not set(STEPS) <= NO_GPU_STEPS
    summary["session"] = {"gpu": gpu, "internet": internet, "python": sys.version.split()[0],
                          "kaggle_docker_image": os.environ.get("KAGGLE_DOCKER_IMAGE"),
                          "pytorch_cuda_alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"]}
    print("session:", summary["session"], flush=True)
    if (need_gpu and not gpu) or internet is not True:
        raise RuntimeError("This session has no GPU and/or no internet. Kaggle enables both only for "
                           "phone-verified accounts (kaggle.com > Settings > Phone verification).")


def step_env():
    check_session()
    if summary["session"]["gpu"]:
        sh(["nvidia-smi"], "env", cwd="/")
    sh(["df", "-h", "/tmp", "/kaggle/working"], "env", cwd="/")
    bundle = next(Path("/kaggle/input").rglob("repo.bundle"))
    sh(["git", "clone", "--quiet", bundle, REPO], "env", cwd="/")
    patch = bundle.with_name("local_changes.diff")
    if patch.exists() and patch.stat().st_size:
        sh(["sha256sum", patch], "env", cwd="/")  # shows which dataset version the session mounted
        # --index stages the patch, new files included, so `git diff HEAD` (uncommitted_changes.diff) shows all of it
        sh(["git", "apply", "--index", "--whitespace=nowarn", patch], "env")
    sh(["git", "log", "-1", "--format=commit %H%n%s"], "env")
    sh(["git", "status", "--short"], "env")

    # requirements.txt without jupyter (not needed to run scripts) and with torch pinned to Kaggle's
    # preinstalled build. constraints.txt, if the dataset has it, is the pip freeze of the session that
    # ran 01-03: every later session then installs the same library versions, not the latest ones.
    import torch
    pins = [f"torch=={torch.__version__}"]
    frozen = bundle.with_name("constraints.txt")
    if frozen.exists():
        for line in frozen.read_text().splitlines():
            name = re.split(r"[=<>!~;@\s\[]", line.strip(), maxsplit=1)[0].lower().replace("_", "-")
            if "==" in line and " @ " not in line and name not in TORCH_STACK and not name.startswith("nvidia-"):
                pins.append(line.strip())
        sh(["sha256sum", frozen], "env", cwd="/")
    Path("/tmp/constraints.txt").write_text("\n".join(pins) + "\n")
    summary["session"].update(torch=torch.__version__, pinned_versions=len(pins))
    wanted = []
    for line in (REPO / "requirements.txt").read_text().splitlines():
        name = re.split(r"[<>=!~;\s\[]", line.strip())[0].lower()
        if name and name not in {"torch", "jupyter"}:
            wanted.append(line.strip())
    sh([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "-c", "/tmp/constraints.txt", *wanted], "env")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (LOGS / "pip-freeze.txt").write_text(freeze)
    sh([sys.executable, "-c", "import torch, transformers, sentence_transformers, datasets, accelerate; "
        "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count()); "
        "print('transformers', transformers.__version__, '| sentence-transformers', sentence_transformers.__version__,"
        " '| datasets', datasets.__version__, '| accelerate', accelerate.__version__)"], "env")


def step_pytest():
    sh([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], "pytest")


def step_weights():
    """Download the mirror at the pinned revision and check every weight file's SHA-256."""
    from huggingface_hub import HfApi, snapshot_download

    started = time.time()
    path = Path(snapshot_download(MIRROR, revision=MIRROR_REVISION,
                                  allow_patterns=["*.json", "*.safetensors", "tokenizer.model"]))
    info = HfApi().model_info(MIRROR, revision=MIRROR_REVISION, files_metadata=True)
    checked = {}
    for sibling in info.siblings:
        if sibling.lfs and (path / sibling.rfilename).exists():
            digest = hashlib.sha256()
            with open(path / sibling.rfilename, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    digest.update(chunk)
            ok = digest.hexdigest() == sibling.lfs.sha256
            checked[sibling.rfilename] = {"sha256": digest.hexdigest(), "matches_hub": ok}
            if not ok:
                raise RuntimeError(f"SHA-256 mismatch for {sibling.rfilename}")
    summary["weights"] = {"snapshot": str(path), "files": checked, "seconds": round(time.time() - started)}
    print(json.dumps(summary["weights"], indent=2), flush=True)


def run_dirs() -> set:
    return {p for p in (REPO / "notebooks" / "outputs").glob("*/*") if p.is_dir()}


def step_pipeline(name):
    before = run_dirs()
    try:
        sh([sys.executable, "-m", "scripts.pipeline", *PIPELINE[name]], name)
    finally:
        new = sorted(run_dirs() - before)
        diff = subprocess.run(["git", "diff", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout
        for run_dir in new:
            if diff:
                (run_dir / "uncommitted_changes.diff").write_text(diff)
        archive = WORK / "runs" / f"{name}.tar"
        archive.parent.mkdir(exist_ok=True)
        with tarfile.open(archive, "w") as tar:
            for run_dir in new:
                tar.add(run_dir, arcname=str(run_dir.relative_to(REPO / "notebooks")))
        summary["steps"].setdefault(name, {})["run_dirs"] = [str(d.relative_to(REPO)) for d in new]


STEP_FUNCTIONS = {"env": step_env, "pytest": step_pytest, "weights": step_weights}

if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    failed = []
    for step in STEPS:
        started = time.time()
        print(f"\n========== {step} ==========", flush=True)
        try:
            STEP_FUNCTIONS[step]() if step in STEP_FUNCTIONS else step_pipeline(step)
            status = "ok"
        except Exception:  # noqa: BLE001 - record and archive what exists
            traceback.print_exc()
            status = "failed"
            failed.append(step)
        summary["steps"].setdefault(step, {}).update(status=status, seconds=round(time.time() - started))
        (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
        if status == "failed" and step in STEP_FUNCTIONS:
            break  # every later step needs the environment, passing tests and the weights; runs are independent
    inputs = sorted((REPO / "notebooks" / "inputs").glob("*.jsonl"))
    if inputs:
        with tarfile.open(WORK / "inputs.tar", "w") as tar:
            for path in inputs:
                tar.add(path, arcname=f"inputs/{path.name}")
    print(json.dumps(summary, indent=2))
    sys.exit(1 if failed else 0)
