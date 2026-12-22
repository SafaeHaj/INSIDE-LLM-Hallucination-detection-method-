"""Static figures (PNG for the report, PDF for the paper). Every plotted number is also in tables/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .failure import GROUPINGS

CORRECT, WRONG = "#257de0", "#f47230"  # validated for colour-blind readers against a white surface
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SCORE_NAMES = {"eigenscore": "EigenScore", "perplexity": "Perplexity", "ln_entropy": "LN-Entropy", "energy": "Energy",
               "lexical_similarity": "Lexical similarity", "n_distinct": "Count of distinct answers",
               "n_distinct_text": "Count of distinct answers (normalised)", "n_clusters": "Count of meanings (NLI)",
               "semantic_entropy": "Semantic entropy (discrete)",
               "eigenscore_merged": "EigenScore, paraphrases merged"}
STYLE = {"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
         "axes.titlesize": 10, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "pdf.fonttype": 42}


def _save(fig, directory: Path, name: str) -> str:
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return f"{name}.png"


def _figure(width: float, height: float, title: str):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_title(title, pad=24)
    ax.tick_params(length=0)
    return fig, ax


def _legend(ax, columns: int = 2) -> None:
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=columns, frameon=False, borderaxespad=0.2, handletextpad=0.4)


def distributions(df: pd.DataFrame, label: str, title: str):
    fig, ax = _figure(5.6, 3.2, title)
    edges = np.histogram_bin_edges(df["eigenscore"], 25)
    for name, values, color in (("correct", df.loc[df[label], "eigenscore"], CORRECT),
                                ("wrong", df.loc[~df[label], "eigenscore"], WRONG)):
        if len(values):
            share = 100 * np.histogram(values, edges)[0] / len(values)
            ax.stairs(share, edges, fill=True, color=color, alpha=0.15)
            ax.stairs(share, edges, color=color, linewidth=2, label=f"{name} (n = {len(values)})")
    ax.set(xlabel="EigenScore (higher = answers disagree more)", ylabel="% of the class")
    ax.grid(axis="y")
    _legend(ax)
    return fig


def jittered(df: pd.DataFrame, x: str, xlabel: str, label: str, title: str, log: bool = False):
    fig, ax = _figure(5.6, 3.4, title)
    rng = np.random.default_rng(0)  # jitter only separates tied points on the drawing
    values = df[x].to_numpy(float)
    shifted = (values + 1) * np.exp(rng.uniform(-0.08, 0.08, len(df))) if log else values + rng.uniform(-0.28, 0.28, len(df))
    for name, mask, color, marker in (("correct", df[label].to_numpy(), CORRECT, "o"), ("wrong", ~df[label].to_numpy(), WRONG, "^")):
        ax.scatter(shifted[mask], df["eigenscore"].to_numpy()[mask], s=16, color=color, marker=marker, alpha=0.55,
                   linewidths=0, label=f"{name} (n = {mask.sum()})")
    if log:
        ax.set_xscale("log")
        ticks = [t for t in (0, 1, 2, 3, 4, 6, 10, 20, 50, 100, 250) if t <= max(values.max(), 1)]
        ax.set_xticks([t + 1 for t in ticks], [str(t) for t in ticks])
        ax.minorticks_off()
    else:
        ax.set_xticks(np.arange(1, values.max() + 1))
    ax.set(xlabel=xlabel, ylabel="EigenScore")
    ax.grid(axis="y")
    _legend(ax)
    return fig


def _forest(rows: list[dict], reference: float, reference_name: str, xlabel: str, title: str):
    """Dots with confidence intervals. Rows with a 'heading' key start a block."""
    fig, ax = _figure(6.2, 0.26 * len(rows) + 1.1, title)
    for y, row in enumerate(rows):
        if "heading" in row:
            ax.text(-0.01, y, row["heading"], transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold", fontsize=8.5)
            continue
        ax.text(-0.01, y, row["name"], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5)
        if not np.isfinite(row["value"]):
            ax.text(reference, y, "  too few correct or wrong answers", va="center", fontsize=8, color=MUTED)
            continue
        ax.plot([row["low"], row["high"]], [y, y], color=CORRECT, linewidth=2, solid_capstyle="round")
        ax.plot(row["value"], y, "o", color=CORRECT, markersize=7, markeredgecolor="white", markeredgewidth=1.2)
    ax.axvline(reference, color=MUTED, linewidth=1.5, dashes=(4, 3), zorder=0)
    ax.text(reference, -0.9, f"{reference_name} {reference:.1f}", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_yticks([])
    ax.set_ylim(len(rows) - 0.4, -0.8)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x")
    return fig


def group_forest(groups: pd.DataFrame, label: str, overall: float, title: str):
    rows, table = [], groups[groups["label"] == label]
    for column, heading in GROUPINGS.items():
        part = table[table["grouping"] == column]
        if len(part):
            rows.append({"heading": heading})
            for _, g in part.iterrows():
                rows.append({"name": f"{g['group']} (n = {g['n']})", "value": 100 * g.get("auroc", np.nan),
                             "low": 100 * g.get("ci_low", np.nan), "high": 100 * g.get("ci_high", np.nan)})
    return _forest(rows, 100 * overall, "all questions", "AUROC of EigenScore, 95 % CI", title)


def method_forest(methods: pd.DataFrame, label: str, title: str):
    table = methods[methods["label"] == label].sort_values("auroc", ascending=False)
    rows = [{"name": SCORE_NAMES.get(m["score"], m["score"]), "value": 100 * m["auroc"], "low": 100 * m["ci_low"],
             "high": 100 * m["ci_high"]} for _, m in table.iterrows()]
    return _forest(rows, 50.0, "chance", "AUROC, 95 % CI", title)


def draw_all(df: pd.DataFrame, tables: dict, cfg: dict, name: str, directory: Path) -> dict:
    """Draw every figure the data allows; returns {key: file name}."""
    directory.mkdir(parents=True, exist_ok=True)
    label, files = cfg["labels"]["primary"], {}
    with plt.rc_context(STYLE):
        files["distributions"] = _save(distributions(df, label, f"{name}: EigenScore of correct and wrong answers"), directory, "score_distributions")
        files["length"] = _save(jittered(df, "greedy_tokens", "Greedy answer length (tokens, log scale)", label,
                                         f"{name}: EigenScore and answer length", log=True), directory, "score_vs_length")
        files["distinct"] = _save(jittered(df, "n_distinct", "Number of different sampled answers", label,
                                           f"{name}: EigenScore and the count of different answers"), directory, "score_vs_distinct")
        if "n_clusters" in df:
            files["semantic"] = _save(jittered(df, "n_clusters", "Number of different meanings (NLI clusters)", label,
                                               f"{name}: representation and semantic diversity"), directory, "score_vs_meanings")
        methods = tables["methods"]
        if len(methods) and (methods["label"] == label).any():
            overall = methods[(methods["label"] == label) & (methods["score"] == "eigenscore")]["auroc"].iloc[0]
            files["methods"] = _save(method_forest(methods, label, f"{name}: EigenScore next to simpler scores"), directory, "auroc_by_method")
            files["groups"] = _save(group_forest(tables["groups"], label, overall, f"{name}: where EigenScore separates well"), directory, "auroc_by_group")
    return files
