"""Random search for the settings of each model.

Each setting is scored three times, always forward in time:
learn before 2016 -> predict 2016, before 2017 -> 2017, before 2018 -> 2018.
Reviews from 2019 onwards are never opened here.
Run: python src/tune.py [group ...]
"""
import itertools
import json
import random
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from embed import attach
from features import ROOT, load
from models import CatTable, LightTable, LightText, Meaning, TextLogistic, forward_folds

SPACES = {
    "light_table": (LightTable, 16, dict(num_leaves=[4, 8, 16], min_child_samples=[100, 200, 400], learning_rate=[.02],
                                         n_estimators=[100, 200, 400], reg_lambda=[5, 20, 50], colsample_bytree=[.4, .6, .8])),
    "cat_table": (CatTable, 14, dict(depth=[2, 3, 4, 6], l2_leaf_reg=[3, 10, 30, 100], iterations=[75, 150, 300], learning_rate=[.03])),
    "word": (TextLogistic, 4, dict(kind=["word"], C=[1, 3, 6, 12])),
    "char": (TextLogistic, 5, dict(kind=["char"], C=[.3, .6, 1, 3, 8])),
    "meaning": (Meaning, 5, dict(C=[1, 3, 10, 30, 100])),
    "light_text": (LightText, 8, dict(num_leaves=[4, 7, 15], n_estimators=[400, 800], colsample_bytree=[.1, .3, .6], reg_lambda=[1, 5, 20])),
}


def main(groups):
    df = attach(load()) if "meaning" in groups else load()
    folds = list(forward_folds(df[df.pub_year <= 2018]))
    for group in groups:
        cls, tries, space = SPACES[group]
        combos = [dict(zip(space, v)) for v in itertools.product(*space.values())]
        random.Random(42).shuffle(combos)
        rows, start = [], time.time()
        for settings in combos[:tries]:
            s = [average_precision_score(f.disappointed, cls(**settings).fit(p).predict(f)) for p, f in folds]
            rows.append({"settings": json.dumps(settings), "ap_2016": s[0], "ap_2017": s[1], "ap_2018": s[2], "mean_ap": np.mean(s)})
        table = pd.DataFrame(rows).sort_values("mean_ap", ascending=False)
        table.to_csv(ROOT / f"reports/tuning_{group}.csv", index=False, float_format="%.4f")
        print(f"{group}: {len(rows)} settings in {time.time() - start:.0f}s, best {table.mean_ap.iloc[0]:.4f}, "
              f"worst {table.mean_ap.iloc[-1]:.4f}: {table.settings.iloc[0]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or SPACES)
