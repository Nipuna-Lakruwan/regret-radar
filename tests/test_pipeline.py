import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clean import KEEP, RAW, clean, fix_encoding
from features import HISTORY, ROOT, add_history, load, split
from models import best_cutoff, forward_folds
from radar import next_month_table, sentences


def test_encoding_is_repaired_and_good_text_is_kept():
    assert fix_encoding("cafÃ© canÂ\x92t") == "café can’t"
    assert fix_encoding("café, naïve, £5") == "café, naïve, £5"


def test_cleaning_removes_repeats_and_leaky_columns():
    df, _ = clean(pd.read_csv(RAW))
    assert not df.text.duplicated().any()
    assert list(df.columns) == KEEP
    assert not {"Sentiment", "Rating_Class"} & set(df.columns)
    assert ((df.rating <= 3) == (df.disappointed == 1)).all()


def test_split_has_no_overlap_and_runs_forward_in_time():
    df = load()
    parts = split(df)
    assert sum(map(len, parts.values())) == len(df)
    order = [parts[k] for k in ("fit", "tune", "valid", "test")]
    for older, newer in zip(order, order[1:]):
        assert older.pub_index.max() < newer.pub_index.min()


def test_history_matches_a_slow_hand_count():
    df = load()
    for r in df.sample(40, random_state=1).itertuples():
        old = df[df.pub_index < r.pub_index]
        here = old[old.place == r.place].disappointed
        prior = (old.disappointed.sum() + 1) / (len(old) + 5)
        assert abs(r.past_rate - (here.sum() + 20 * prior) / (len(here) + 20)) < 1e-9


def test_future_answers_cannot_change_history():
    df = pd.read_csv(Path(__file__).resolve().parents[1] / "data/processed/reviews_clean.csv")
    month = 2019 * 12 + 1
    changed = df.copy()
    late = changed.pub_index >= month
    changed.loc[late, "disappointed"] = 1 - changed.loc[late, "disappointed"]
    a, b = add_history(df), add_history(changed)
    upto = a.pub_index <= month
    assert (a.past_rate[upto] == b.past_rate[upto]).all()
    assert (a[HISTORY][upto] == b[HISTORY][upto]).all().all()


def test_recent_rate_matches_a_slow_count():
    df = load()
    for r in df.sample(30, random_state=2).itertuples():
        w = df[(df.place == r.place) & (df.pub_index < r.pub_index) & (df.pub_index >= r.pub_index - 24)].disappointed
        assert abs(r.recent_rate - (w.sum() + 20 * r.past_rate) / (len(w) + 20)) < 1e-9


def test_folds_always_run_forward():
    df = load()
    folds = list(forward_folds(df[df.pub_year <= 2018]))
    assert len(folds) == 3
    for past, future in folds:
        assert past.pub_index.max() < future.pub_index.min()


def test_cutoff_gives_the_best_f1():
    rng = np.random.default_rng(0)
    y = rng.random(400) < .2
    p = np.clip(y * .3 + rng.random(400) * .7, 0, 1)
    best = f1_score(y, p >= best_cutoff(y, p))
    assert all(f1_score(y, p >= c) <= best + 1e-9 for c in np.linspace(.01, .99, 99))


def test_sentences_keep_every_character():
    text = "Lovely view! The queue was long... Too long.\nWould not return"
    assert "".join(sentences(text)) == text
    assert len(sentences(text)) == 4


def test_app_table_has_every_place_and_month_once():
    grid, lands = next_month_table(pd.read_csv(ROOT / "data/processed/reviews_clean.csv"))
    assert len(grid) == 76 * 12
    assert not grid.duplicated(["place", "travel_month"]).any()
    assert all(0 < r < 1 for r in lands.values())
