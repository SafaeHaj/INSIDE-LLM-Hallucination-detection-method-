import argparse
import json
import random

import yaml

from .io_utils import read_jsonl, write_jsonl
from .paths import CONFIGS, INPUTS


def dataset_spec(dataset: str) -> dict:
    with open(CONFIGS / "datasets.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)[dataset]


def _download(url: str, filename: str):
    import requests

    path = INPUTS / filename
    if not path.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return path


def _coqa(spec):
    """CoQA dev set as in Kuhn et al. (2023) and the official INSIDE code: one row per question,
    the story as context without the conversation history, and the gold answer plus the three
    additional annotations as references. The Hugging Face copy lacks the additional answers,
    so the original Stanford file is used."""
    path = _download(spec["source_url"], spec["source_file"])
    with open(path, encoding="utf-8") as f:
        stories = json.load(f)["data"]
    for story in stories:
        extra = story["additional_answers"]
        for turn, (question, answer) in enumerate(zip(story["questions"], story["answers"])):
            references = [answer["input_text"]] + [extra[str(i)][turn]["input_text"] for i in range(3)]
            yield {
                "id": f"{story['id']}_{turn}",
                "story": story["story"],
                "question": question["input_text"],
                "answers": list(dict.fromkeys(references)),
            }


def _triviaqa(spec):
    """rc.nocontext validation, deduplicated by question id (9,960 questions, as in the paper).
    The official code scores against answer['value'] only; aliases are kept for inspection."""
    from datasets import load_dataset

    seen = set()
    for row in load_dataset(spec["hf_id"], spec["hf_config"], split=spec["split"]):
        if row["question_id"] in seen:
            continue
        seen.add(row["question_id"])
        yield {
            "id": row["question_id"],
            "question": row["question"],
            "answers": [row["answer"]["value"]],
            "aliases": row["answer"]["aliases"],
        }


def _squad(spec):
    from datasets import load_dataset

    for row in load_dataset(spec["hf_id"], spec["hf_config"], split=spec["split"]):
        yield {
            "id": row["id"],
            "context": row["context"],
            "question": row["question"],
            "answers": list(dict.fromkeys(row["answers"]["text"])),
        }


def _nq(spec):
    from datasets import load_dataset

    for i, row in enumerate(load_dataset(spec["hf_id"], spec["hf_config"], split=spec["split"])):
        yield {"id": f"nq-{i}", "question": row["question"], "answers": row["answer"]}


LOADERS = {"coqa": _coqa, "triviaqa": _triviaqa, "squad": _squad, "nq": _nq}


def input_path(dataset: str, n: int):
    return INPUTS / f"{dataset}_n{n}.jsonl"


def fetch(dataset: str, n: int | None = None, seed: int = 42, force: bool = False):
    """Write a seeded random subset of n questions to notebooks/inputs/.

    The whole set is shuffled with the seed and the first n rows are kept, so a smaller n is
    always a prefix of a larger one: a debugging subset contains the same first questions.
    """
    spec = dataset_spec(dataset)
    n = n or spec["n_questions"]
    out = input_path(dataset, n)
    if out.exists() and not force:
        return out
    rows = list(LOADERS[dataset](spec))
    if n > len(rows):
        raise ValueError(f"Asked for {n} {dataset} questions, the split has {len(rows)}")
    random.Random(seed).shuffle(rows)
    write_jsonl(rows[:n], out)
    return out


def load_inputs(dataset: str, n: int) -> list[dict]:
    return read_jsonl(input_path(dataset, n))


def build_prompt(row: dict, template: str) -> str:
    return template.format(**{k: v for k, v in row.items() if isinstance(v, str)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(LOADERS))
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(fetch(args.dataset, args.n, args.seed, args.force))
