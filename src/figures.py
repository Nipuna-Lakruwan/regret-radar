"""Draw the report figures and the short summary the app shows. Run after evaluate.py test."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve

from evaluate import CHOSEN
from features import ROOT, load

OUT = ROOT / "reports/figures"
INK, SEA, RED, SUN, GREY = "#0b2b31", "#006d77", "#c1121f", "#e09f00", "#9aaeb1"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "savefig.dpi": 200, "savefig.bbox": "tight"})


def main():
    r = pd.read_csv(ROOT / "reports/results_test.csv")
    p = pd.read_csv(ROOT / "data/processed/predictions_test.csv")
    y = p.disappointed

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for ax, screen, title in zip(axes, ("before", "after"), ("Before the trip", "After the trip")):
        d = r[r.screen == screen].sort_values("average_precision")
        ax.barh(d.model, d.average_precision, color=[RED if m == CHOSEN[screen] else SEA for m in d.model],
                xerr=[d.average_precision - d.ap_low, d.ap_high - d.average_precision], ecolor=INK, capsize=2)
        for i, h in enumerate(d.ap_high):
            ax.text(h + .015, i, f"{d.average_precision.iloc[i]:.2f}", va="center")
        ax.axvline(y.mean(), color=GREY, ls="--", lw=1)
        ax.set(title=title, xlim=(0, 1), xlabel="Average precision, 2020 to 2023")
    fig.tight_layout(); fig.savefig(OUT / "test_models.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for name, colour, label in (("before | LightGBM", SUN, "Before trip"), ("after | Stacked ensemble", RED, "After trip"),
                                ("after | Logistic Regression", GREY, "After, baseline")):
        a, b, _ = precision_recall_curve(y, p[name])
        ax[0].plot(b[:-1], a[:-1], color=colour, label=label)
    ax[0].axhline(y.mean(), color=GREY, ls="--", lw=1)
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision and recall", ylim=(0, 1.02)); ax[0].legend(frameon=False, loc=(.02, .52))
    ax[1].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    for name, colour, label in (("before | LightGBM", SUN, "Before trip"), ("after | Stacked ensemble", RED, "After trip")):
        t, q = calibration_curve(y, p[name], n_bins=8, strategy="quantile")
        ax[1].plot(q, t, "o-", color=colour, label=label, ms=4)
    ax[1].set(xlabel="Predicted chance", ylabel="Share really disappointed", title="Are the chances honest?"); ax[1].legend(frameon=False)
    cut = r[(r.screen == "after") & (r.model == "Stacked ensemble")].cutoff.iloc[0]
    ConfusionMatrixDisplay(confusion_matrix(y, p["after | Stacked ensemble"] >= cut), display_labels=["Satisfied", "Disappointed"]).plot(
        ax=ax[2], cmap="Blues", colorbar=False)
    ax[2].set(title="After the trip", xlabel="Predicted", ylabel="Actual")
    for s in ("top", "right"): ax[2].spines[s].set_visible(True)
    fig.tight_layout(); fig.savefig(OUT / "test_detail.png"); plt.close(fig)

    df = load()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    s = pd.concat([df.groupby("place").disappointed.mean().sort_values().iloc[[*range(5), *range(-5, 0)]]])
    ax[0].barh(s.index, s, color=[SEA] * 5 + [RED] * 5); ax[0].set(title="Five best and five worst places", xlabel="Share disappointed")
    g = df.groupby("pub_year").disappointed.agg(["mean", "size"])
    ax[1].bar(g.index, g["size"], color="#b9d3d3"); ax[1].set(title="Reviews per year (bars), share disappointed (line)", ylabel="Reviews")
    ax[1].set_xticks(range(2011, 2024, 2)); ax2 = ax[1].twinx(); ax2.plot(g.index, g["mean"], "o-", color=RED); ax2.set_ylim(0, .5); ax2.spines["right"].set_visible(True)
    fig.tight_layout(); fig.savefig(OUT / "data.png"); plt.close(fig)

    one = lambda s, m: r[(r.screen == s) & (r.model == m)].iloc[0]
    a, b = one("after", "Stacked ensemble"), one("before", CHOSEN["before"])
    text = (f"On {len(p):,} reviews from 2020 to 2023 that the models never saw, the review reader found {a.recall:.0%} of "
            f"disappointed visitors, and {a.precision:.0%} of its warnings were right. Before the trip it is much harder: "
            f"it found {b.recall:.0%}, and {b.precision:.0%} of its warnings were right, against {y.mean():.0%} by chance.")
    (ROOT / "reports/summary.json").write_text(json.dumps({"text": text}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
