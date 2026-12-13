import argparse
import random

import yaml

from .io_utils import read_jsonl, write_jsonl
from .paths import CONFIGS, INPUTS


def _coqa(split):
    for story in split:
        history = ""
        answers = story["answers"]["input_text"]
        for turn, (question, answer) in enumerate(zip(story["questions"], answers)):
            yield {
                "id": f"{story['source']}-{story['story'][:16]}-{turn}".replace(" ", "_"),
                "story": story["story"],
                "history": history,
                "question": question,
                "answers": [answer],
            }
            history += f"Q: {question}\nA: {answer}\n"


def _triviaqa(split):
    for row in split:
        yield {
            "id": row["question_id"],
            "question": row["question"],
            "answers": [row["answer"]["value"], *row["answer"]["aliases"]],
        }


def _squad(split):
    for row in split:
        yield {
            "id": row["id"],
            "context": row["context"],
            "question": row["question"],
            "answers": list(dict.fromkeys(row["answers"]["text"])),
        }


def _nq(split):
    for i, row in enumerate(split):
        yield {"id": f"nq-{i}", "question": row["question"], "answers": row["answer"]}


FORMATTERS = {"coqa": _coqa, "triviaqa": _triviaqa, "squad": _squad, "nq": _nq}


def input_path(dataset: str, n: int):
    return INPUTS / f"{dataset}_n{n}.jsonl"


def fetch(dataset: str, n: int | None = None, seed: int = 42, force: bool = False):
    with open(CONFIGS / "datasets.yaml", encoding="utf-8") as f:
        spec = yaml.safe_load(f)[dataset]
    n = n or spec["n_questions"]
    out = input_path(dataset, n)
    if out.exists() and not force:
        return out

    from datasets import load_dataset

    split = load_dataset(spec["hf_id"], spec["hf_config"], split=spec["split"])
    rows = list(FORMATTERS[dataset](split))
    random.Random(seed).shuffle(rows)
    write_jsonl(rows[:n], out)
    return out


def load_inputs(dataset: str, n: int) -> list[dict]:
    return read_jsonl(input_path(dataset, n))


def build_prompt(row: dict, template: str) -> str:
    return template.format(**{k: v for k, v in row.items() if isinstance(v, str)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(FORMATTERS))
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(fetch(args.dataset, args.n, args.seed, args.force))
