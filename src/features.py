"""Date-based split, and the features known BEFORE a trip.

Every history feature only counts reviews from EARLIER months, so a review
never sees itself, its own month or the future.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL = ["place", "place_type", "district", "country_group", "travel_month"]
NUMERIC = ["past_rate", "past_count"]
SMOOTHING = 20  # a place needs about 20 past reviews before its own rate dominates

# What visitors complain about. A theme counts when any of its words appear.
THEMES = {
    "crowds": r"crowd|busy|packed|queue|too many people|overcrowd",
    "price": r"expensive|overpriced|over priced|rip.?off|waste of money|not worth|high price|costly",
    "scams and hassle": r"\bscam|hassl|\btout|beggar|harass|pushy|pester|cheat",
    "dirt and litter": r"dirty|litter|rubbish|garbage|filthy|smell|polluted|plastic",
    "poor upkeep": r"run.?down|neglect|not maintained|poorly maintained|badly maintained|needs? maintenance|broken|dilapidated|abandon",
    "animal welfare": r"\bchain|cruel|\bcaged?\b|abuse|mistreat|sad to see",
}
THEME_COLUMNS = {name: "past_" + name.split()[0] for name in THEMES}
HISTORY = ["past_rate", "recent_rate", "type_rate", "country_rate", "season_rate",
           "past_rating", "past_count"] + list(THEME_COLUMNS.values())


def load():
    return add_history(pd.read_csv(ROOT / "data/processed/reviews_clean.csv"))


def theme_flags(text):
    """One column per theme: 1 when the review mentions it."""
    low = text.str.lower()
    return pd.DataFrame({t: low.str.contains(p, regex=True).astype(int) for t, p in THEMES.items()})


def earlier(df, keys, column):
    """Sum and count of `column` for the same group in earlier months, one row per review."""
    m = df.groupby(keys + ["pub_index"])[column].agg(["sum", "size"]).reset_index()
    before = m.groupby(keys)[["sum", "size"]].cumsum() - m[["sum", "size"]]
    m["s"], m["n"] = before["sum"], before["size"]
    out = df[keys + ["pub_index"]].merge(m, on=keys + ["pub_index"], how="left", validate="many_to_one")
    return out.s.to_numpy(float), out.n.to_numpy(float)


def recent(df, months=24):
    """Disappointed and total reviews for the place in the previous `months` months."""
    m = df.groupby(["place", "pub_index"]).disappointed.agg(["sum", "size"])
    s, n = {}, {}
    for place, g in m.groupby(level=0):
        g = g.droplevel(0)
        for now in g.index:
            w = g[(g.index < now) & (g.index >= now - months)]
            s[place, now], n[place, now] = w["sum"].sum(), w["size"].sum()
    key = list(zip(df.place, df.pub_index))
    return np.array([s[k] for k in key], float), np.array([n[k] for k in key], float)


def add_history(df):
    """Attach each place's track record as it stood before the review's month.

    Groups with little history are pulled towards the overall rate at that time.
    """
    df = df.reset_index(drop=True).copy()
    everyone = df.assign(all=1)
    s, n = earlier(everyone, ["all"], "disappointed")
    prior = (s + 1) / (n + 5)  # starts at 20%

    def rate(keys, strength, base=prior, column="disappointed"):
        a, b = earlier(df, keys, column)
        return (a + strength * base) / (b + strength)

    df["past_rate"] = rate(["place"], SMOOTHING)
    df["past_count"] = np.log1p(earlier(df, ["place"], "disappointed")[1])
    s, n = recent(df)
    df["recent_rate"] = (s + SMOOTHING * df.past_rate) / (n + SMOOTHING)
    df["type_rate"] = rate(["place_type"], 50)
    df["country_rate"] = rate(["country"], 50)
    df["season_rate"] = rate(["place", "travel_month"], 15, df.past_rate.to_numpy())

    s, n = earlier(everyone, ["all"], "rating")
    mean_rating = (s + 4.2 * 5) / (n + 5)
    df["past_rating"] = rate(["place"], SMOOTHING, mean_rating, "rating")

    flags = theme_flags(df.text)
    for theme, column in THEME_COLUMNS.items():
        df["_t"] = flags[theme]
        s, n = earlier(df.assign(all=1), ["all"], "_t")
        df[column] = rate(["place"], SMOOTHING, (s + .05) / (n + 1), "_t")
    return df.drop(columns="_t")


def split(df):
    """Older reviews train the model, newer reviews check it."""
    return {
        "fit": df[df.pub_year <= 2017],     # learn while choosing settings
        "tune": df[df.pub_year == 2018],    # choose settings and the cut-off
        "valid": df[df.pub_year == 2019],   # compare models
        "test": df[df.pub_year >= 2020],    # locked until the final model is chosen
    }


def group_countries(train, *frames, minimum=100):
    """Keep countries with enough training reviews; call the rest 'Other'."""
    counts = train.country.value_counts()
    common = set(counts[counts >= minimum].index)
    return [f.assign(country_group=f.country.where(f.country.isin(common), "Other")) for f in frames]


def full_text(df):
    return df.title.fillna("") + ". " + df.text
