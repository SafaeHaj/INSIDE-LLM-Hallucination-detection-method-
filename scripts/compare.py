import pandas as pd

from .paths import TABLES

METHOD_NAMES = {
    "perplexity": "Perplexity",
    "ln_entropy": "LN-Entropy",
    "energy": "Energy",
    "lexical_similarity": "Lexical Similarity",
    "eigenscore": "EigenScore",
}

DATASET_NAMES = {"coqa": "CoQA", "triviaqa": "TriviaQA", "squad": "SQuAD", "nq": "NQ"}


def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def side_by_side(ours: pd.DataFrame, table: str, model: str, dataset_key: str) -> pd.DataFrame:
    ref = load_table(table)
    ref = ref[(ref["model"] == model) & (ref["dataset"] == DATASET_NAMES[dataset_key])]
    ours = ours.assign(method=ours["method"].map(METHOD_NAMES))
    return ref.merge(ours, on="method", how="outer", suffixes=("_paper", "_ours"))
