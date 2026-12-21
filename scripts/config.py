import copy
from pathlib import Path

import yaml

from .paths import CONFIGS, RUNS


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def list_runs() -> list[str]:
    return sorted(p.stem for p in RUNS.glob("*.yaml"))


def load_run(run: str) -> dict:
    run_path = RUNS / f"{run}.yaml"
    run_cfg = _read(run_path)
    base = _read(CONFIGS / "base.yaml")
    models = _read(CONFIGS / "models.yaml")
    datasets = _read(CONFIGS / "datasets.yaml")

    cfg = copy.deepcopy(base)
    cfg["run"] = {"name": run_cfg["name"], "file": run_path.name}
    cfg["model"] = {"key": run_cfg["model"], **models[run_cfg["model"]]}
    cfg["dataset"] = {"key": run_cfg["dataset"], **datasets[run_cfg["dataset"]]}
    cfg["methods"] = run_cfg.get("methods", [])
    cfg["reference_table"] = run_cfg.get("reference_table")
    cfg = deep_merge(cfg, run_cfg.get("overrides", {}))

    check_backend_supports_methods(cfg, models)
    return cfg


def swap_model(cfg: dict, model_key: str) -> dict:
    """Run an experiment with another model from models.yaml, e.g. tiny-dev to debug a LLaMA-2 config.

    The run name gets a suffix, so its outputs never land next to the real experiment's.
    """
    models = _read(CONFIGS / "models.yaml")
    if model_key not in models or model_key in ("backends", "method_requirements"):
        raise ValueError(f"Unknown model '{model_key}' in configs/models.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["model"] = {"key": model_key, **models[model_key]}
    cfg["run"]["name"] = f"{cfg['run']['name']}__{model_key}"
    check_backend_supports_methods(cfg, models)
    return cfg


def check_backend_supports_methods(cfg: dict, models: dict) -> None:
    backend = cfg["model"]["backend"]
    supported = set(models["backends"][backend]["supports"])
    requirements = models["method_requirements"]
    wanted = list(cfg["methods"])
    if cfg.get("feature_clipping", {}).get("enabled"):
        wanted.append("feature_clipping")
    missing = {m: requirements[m] for m in wanted if not set(requirements[m]) <= supported}
    if missing:
        raise ValueError(f"Backend '{backend}' cannot run: {missing}")
