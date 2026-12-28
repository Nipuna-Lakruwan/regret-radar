"""Compare every model on 2019, then test the chosen ones once on 2020-2023.

python src/evaluate.py valid   compare all models: learn up to 2018, score 2019
python src/evaluate.py test    locked test: learn up to 2019, score 2020-2023
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

from embed import attach
from features import ROOT, load, split
from models import (CatTable, LightTable, LightText, Meaning, PastRecord, Stack, TableBaseline,
                    TextLogistic, TextTree, fit_with_cutoff)


# Fixed after the 2019 comparison and before the test (notes/02_model_choice.md)
CHOSEN = {"before": "LightGBM", "after": "Stacked ensemble"}


def tuned(cls, group):
    """The best settings found by tune.py."""
    return cls(**json.loads(pd.read_csv(ROOT / f"reports/tuning_{group}.csv").settings[0]))


def make_models():
    light, cat = tuned(LightTable, "light_table"), tuned(CatTable, "cat_table")
    word, char = tuned(TextLogistic, "word"), tuned(TextLogistic, "char")
    ltext, meaning = tuned(LightText, "light_text"), tuned(Meaning, "meaning")
    return {
        "before": {
            "Place's past record": PastRecord(),
            "Logistic Regression": TableBaseline(kind="logistic"),
            "Decision Tree": TableBaseline(kind="tree"),
            "LightGBM": light, "CatBoost": cat,
            "Stacked ensemble": Stack({"LightGBM": light.new(), "CatBoost": cat.new(), "Record": PastRecord()}),
        },
        "after": {
            "Logistic Regression": word.new(), "Decision Tree": TextTree(),
            "LightGBM": ltext, "Language model": meaning,
            "Stack without language model": Stack({"Words": word.new(), "Word pieces": char.new(), "LightGBM": ltext.new()}),
            "Stacked ensemble": Stack({"Words": word.new(), "Word pieces": char.new(), "LightGBM": ltext.new(),
                                       "Language model": meaning.new(), "Before-trip": cat.new()}),
        },
    }


def resample(y, rounds=1000):
    rng = np.random.default_rng(42)
    return [rng.integers(0, len(y), len(y)) for _ in range(rounds)]


def measure(y, p, cutoff, picks):
    y, p = np.asarray(y), np.asarray(p)
    g = (p >= cutoff).astype(int)
    boot = np.array([average_precision_score(y[i], p[i]) for i in picks])
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"average_precision": average_precision_score(y, p), "ap_low": low, "ap_high": high,
            "roc_auc": roc_auc_score(y, p), "precision": precision_score(y, g, zero_division=0),
            "recall": recall_score(y, g), "f1": f1_score(y, g), "accuracy": accuracy_score(y, g),
            "brier": brier_score_loss(y, p), "cutoff": cutoff}, boot


def run(stage):
    parts = split(attach(load()))
    if stage == "valid":
        train, check = pd.concat([parts["fit"], parts["tune"]]), parts["valid"]
    else:
        train, check = pd.concat([parts["fit"], parts["tune"], parts["valid"]]), parts["test"]
    y, picks = check.disappointed.to_numpy(), resample(check)
    rows, saved, differences = [], {"review_id": check.review_id, "disappointed": y}, []
    fitted = {}
    for screen, models in make_models().items():
        boots = {}
        for name, model in models.items():
            t = time.time()
            m = fit_with_cutoff(model, train)
            p = m.predict(check)
            scores, boots[name] = measure(y, p, m.cutoff, picks)
            rows.append({"screen": screen, "model": name, **scores})
            saved[f"{screen} | {name}"] = p
            fitted[screen, name] = m
            print(f"{screen:7}{name:30} AP {scores['average_precision']:.3f} [{scores['ap_low']:.3f}, {scores['ap_high']:.3f}] "
                  f"AUC {scores['roc_auc']:.3f} P {scores['precision']:.3f} R {scores['recall']:.3f} F1 {scores['f1']:.3f} "
                  f"({time.time() - t:.0f}s)", flush=True)
        for name in models:
            if name != CHOSEN[screen]:
                gap = boots[CHOSEN[screen]] - boots[name]
                differences.append({"screen": screen, "chosen": CHOSEN[screen], "compared_with": name, "gain": gap.mean(),
                                    "low": np.percentile(gap, 2.5), "high": np.percentile(gap, 97.5)})
        stack = fitted[screen, "Stacked ensemble"]
        print("   weights:", dict(zip(stack.bases, stack.final.coef_[0].round(2).tolist())))
    pd.DataFrame(rows).to_csv(ROOT / f"reports/results_{stage}.csv", index=False, float_format="%.4f")
    pd.DataFrame(differences).to_csv(ROOT / f"reports/differences_{stage}.csv", index=False, float_format="%.4f")
    pd.DataFrame(saved).to_csv(ROOT / f"data/processed/predictions_{stage}.csv", index=False, float_format="%.5f")
    print(pd.DataFrame(differences).round(3).to_string(index=False))
    return fitted


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "valid")
