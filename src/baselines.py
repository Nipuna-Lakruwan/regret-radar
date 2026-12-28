"""Simple baselines for both screens of the app.

before trip: place, month, home country and the place's past record
after trip:  the words in the review

Settings and cut-offs are chosen on 2018, then checked on 2019.
The 2020-2023 test reviews are NOT used here.
Run: python src/baselines.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, NUMERIC, ROOT, full_text, group_countries, load, split


def table_input():
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                              ("num", StandardScaler(), NUMERIC)])


def text_input():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000,
                           sublinear_tf=True, strip_accents="unicode")


def logistic(c):
    return LogisticRegression(C=c, max_iter=2000)


def tree(p):
    return DecisionTreeClassifier(max_depth=p[0], min_samples_leaf=p[1], random_state=42)


TREES = [(d, leaf) for d in (3, 5, 8, 12) for leaf in (20, 50, 100)]
MODELS = [
    ("before trip", "Logistic Regression", table_input, logistic, [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]),
    ("before trip", "Decision Tree", table_input, tree, TREES),
    ("after trip", "Logistic Regression", text_input, logistic, [0.3, 1, 3, 10]),
    ("after trip", "Decision Tree", text_input, tree, TREES),
]


def best_cutoff(y, p):
    """The probability cut-off with the highest F1 for disappointed visitors."""
    prec, rec, cut = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(cut[np.argmax(f1[:-1])])


def interval(metric, y, p, rounds=500):
    """95% range from resampling the reviews."""
    rng, y, p = np.random.default_rng(42), np.asarray(y), np.asarray(p)
    vals = [metric(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(rounds))]
    return [round(float(v), 3) for v in np.percentile(vals, [2.5, 97.5])]


def score(y, p, cutoff):
    guess = (p >= cutoff).astype(int)
    return {"average_precision": average_precision_score(y, p), "ap_range": interval(average_precision_score, y, p),
            "roc_auc": roc_auc_score(y, p), "auc_range": interval(roc_auc_score, y, p),
            "precision": precision_score(y, guess, zero_division=0), "recall": recall_score(y, guess),
            "f1": f1_score(y, guess), "accuracy": accuracy_score(y, guess),
            "brier": brier_score_loss(y, p), "cutoff": cutoff}


def main():
    parts = split(load())
    parts.pop("test")  # locked: must not influence any choice made here
    train = pd.concat([parts["fit"], parts["tune"]])
    y_tune, y_valid = parts["tune"].disappointed, parts["valid"].disappointed
    rows, curves = [], {}

    always = np.zeros(len(y_valid))
    rows.append({"screen": "both", "model": "Always guess happy", "average_precision": y_valid.mean(),
                 "roc_auc": .5, "precision": 0, "recall": 0, "f1": 0, "accuracy": accuracy_score(y_valid, always)})
    rows.append({"screen": "before trip", "model": "Place's past record only",
                 **score(y_valid, parts["valid"].past_rate, best_cutoff(y_tune, parts["tune"].past_rate))})

    for screen, name, make_input, make_model, options in MODELS:
        if screen == "before trip":
            fit, tune = group_countries(parts["fit"], parts["fit"], parts["tune"])
            full, valid = group_countries(train, train, parts["valid"])
        else:
            fit, tune, full, valid = map(full_text, (parts["fit"], parts["tune"], train, parts["valid"]))
        inputs = make_input().fit(fit)  # built once, then reused for every setting
        fit_x, tune_x = inputs.transform(fit), inputs.transform(tune)
        tried = []
        for option in options:
            p = make_model(option).fit(fit_x, parts["fit"].disappointed).predict_proba(tune_x)[:, 1]
            tried.append((average_precision_score(y_tune, p), option, best_cutoff(y_tune, p)))
        _, option, cutoff = max(tried, key=lambda t: t[0])
        model = make_pipeline(make_input(), make_model(option)).fit(full, train.disappointed)
        p = model.predict_proba(valid)[:, 1]
        rows.append({"screen": screen, "model": name, **score(y_valid, p, cutoff), "setting": str(option)})
        curves[f"{name}, {screen}"] = p
        if name == "Logistic Regression":
            names, weights = model[0].get_feature_names_out(), model[1].coef_[0]
            order = np.argsort(weights)
            print(f"\n{screen}: signs of disappointment:", ", ".join(names[order[::-1][:18]]))
            print(f"{screen}: signs of a happy visit:", ", ".join(names[order[:18]]))

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports/baseline_results.csv", index=False, float_format="%.4f")
    (ROOT / "reports/split.json").write_text(json.dumps(
        {k: {"reviews": len(v), "disappointed": round(float(v.disappointed.mean()), 4)} for k, v in split(load()).items()}, indent=2))

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, p in curves.items():
        prec, rec, _ = precision_recall_curve(y_valid, p)
        ax.plot(rec, prec, label=f"{label} ({average_precision_score(y_valid, p):.2f})")
    ax.axhline(y_valid.mean(), color="grey", ls="--", label=f"Random guess ({y_valid.mean():.2f})")
    ax.set(xlabel="Recall: share of disappointed visitors found", ylabel="Precision: share of warnings that were right",
           title="Baselines on 2019 reviews", xlim=(0, 1), ylim=(0, 1))
    ax.legend(title="Average precision", fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/baselines_2019.png", dpi=150)
    print("\n", table.drop(columns=["brier", "cutoff"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
