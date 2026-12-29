"""Draw the README figure from reports/search.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

REPORTS = Path(__file__).resolve().parents[1] / "reports"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {
    "en": ("English question", "#257de0", "o"),
    "tr_translated": ("Turkish, translated first", "#00b894", "D"),
    "tr": ("Turkish question", "#f47230", "s"),
}
STEPS = {
    "bm25": "BM25\n(words)",
    "dense": "Dense\n(meaning)",
    "hybrid": "Hybrid\n(both)",
    "hybrid + rerank": "Hybrid\n+ reranker",
}


def search_figure() -> None:
    """Recall at five of every search step, for the three ways of asking."""
    report = json.loads((REPORTS / "search.json").read_text(encoding="utf-8"))
    test = report["test"]
    plt.rcParams.update({"font.family": "Segoe UI, DejaVu Sans".split(", "), "font.size": 10})
    figure, axis = plt.subplots(figsize=(8.4, 4.3), dpi=160)
    for shift, (key, (label, colour, marker)) in zip((-0.17, 0, 0.17), SERIES.items(), strict=True):
        for x, step in enumerate(STEPS):
            name = f"dense {report['embedding']}" if step == "dense" else step
            row = test[key][name]
            value, (low, high) = row["mean"]["recall@5"], row["interval"]["recall@5"]
            axis.plot([x + shift] * 2, [low, high], color=colour, lw=2, alpha=0.45, zorder=2)
            axis.plot(
                x + shift,
                value,
                marker=marker,
                ms=8.5,
                color=colour,
                mec="white",
                mew=1.5,
                ls="",
                zorder=3,
                label=label if x == 0 else None,
            )
            axis.annotate(
                f"{value:.2f}",
                (x + shift, value),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=INK,
            )
    axis.set_xticks(range(len(STEPS)), STEPS.values(), color=INK)
    axis.set(ylim=(0, 1), xlim=(-0.45, len(STEPS) - 0.45))
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.tick_params(length=0, colors=MUTED)
    axis.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    axis.spines[:].set_visible(False)
    figure.suptitle(
        "Share of needed facts among the first five passages",
        x=0.02,
        ha="left",
        fontsize=12.5,
        color=INK,
        fontweight="semibold",
    )
    axis.set_title(
        f"{test['questions']} test questions; lines are 95% intervals over questions",
        loc="left",
        fontsize=9.5,
        color=MUTED,
        x=-0.055,
    )
    figure.legend(
        loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3, frameon=False, labelcolor=INK
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    (REPORTS / "figures").mkdir(exist_ok=True)
    figure.savefig(REPORTS / "figures" / "search.png")


if __name__ == "__main__":
    search_figure()
