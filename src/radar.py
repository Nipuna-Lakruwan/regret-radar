"""Everything the app needs: build and save the final models, then answer questions with them.

Run once after the locked test: python src/radar.py
"""
import re

import joblib
import numpy as np
import pandas as pd

from features import HISTORY, ROOT, THEME_COLUMNS, THEMES, add_history, theme_flags

FILE = ROOT / "models/radar.joblib"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


GRID = "(place table)"  # stands in for a country; the data has a real "Unknown"


def next_month_table(clean):
    """History of every place, travel month and country as it stands after the last review."""
    now = int(clean.pub_index.max()) + 1
    places = clean.drop_duplicates("place")[["place", "place_type", "city", "district"]]
    blank = dict(title="", text="", rating=4, disappointed=0, pub_index=now, pub_year=now // 12, pub_month=1)
    grid = places.merge(pd.DataFrame({"travel_month": range(1, 13)}), how="cross").assign(country=GRID, **blank)
    lands = pd.DataFrame({"country": sorted(clean.country.unique())}).assign(
        **places.iloc[0].to_dict(), travel_month=1, **blank)
    full = add_history(pd.concat([clean, grid, lands], ignore_index=True))
    new = full[full.pub_index == now]
    return (new[new.country == GRID].reset_index(drop=True),
            new[new.country != GRID].set_index("country").country_rate.to_dict())


def complaints(clean):
    """Share of each place's unhappy reviews that mention each theme."""
    bad = clean[clean.disappointed == 1].reset_index(drop=True)
    flags = theme_flags(bad.text)
    flags["place"] = bad.place
    counts = flags.groupby("place").size()
    return {p: {"unhappy": int(counts[p]), **g.drop(columns="place").mean().round(3).to_dict()}
            for p, g in flags.groupby("place")}


def build():
    from embed import attach
    from evaluate import CHOSEN, make_models
    from models import fit_with_cutoff
    clean = pd.read_csv(ROOT / "data/processed/reviews_clean.csv")
    df = attach(add_history(clean))
    grid, lands = next_month_table(clean)
    recipe = make_models()
    before = fit_with_cutoff(recipe["before"][CHOSEN["before"]], df)
    after = fit_with_cutoff(recipe["after"][CHOSEN["after"]], df)
    counts = clean.country.value_counts()
    joblib.dump({
        "before": before, "after": after, "grid": grid, "lands": lands,
        "complaints": complaints(clean),
        "place_reviews": clean.place.value_counts().to_dict(),
        "place_rate": clean.groupby("place").disappointed.mean().to_dict(),
        "countries": sorted(counts[counts >= 100].index), "average": float(clean.disappointed.mean()),
        "last": f"{MONTHS[(int(clean.pub_index.max()) - 1) % 12]} {clean.pub_year.max()}",
    }, FILE, compress=3)
    print("saved", FILE.name, f"{FILE.stat().st_size / 1e6:.1f} MB")


def sentences(text):
    """Split on sentence endings and new lines, keeping every character."""
    return [s for s in re.findall(r"[^.!?\n]+[.!?\n]*\s*|[.!?\n]+\s*", text) if s.strip()]


class Radar:
    def __init__(self, encoder=None, file=FILE):
        self.__dict__.update(joblib.load(file))
        self.encoder = encoder
        self.high = self.before.cutoff

    def level(self, p):
        return "high" if p >= self.high else "medium" if p >= self.average * .75 else "low"

    def rows(self, country, **where):
        g = self.grid
        for k, v in where.items():
            g = g[g[k] == v]
        rate = self.lands.get(country)
        return g.assign(country=country, country_rate=rate if rate is not None else g.type_rate * 0 + self.average)

    def before_trip(self, place, month, country):
        year = self.rows(country, place=place).sort_values("travel_month")
        by_month = self.before.predict(year)
        p = float(by_month[month - 1])
        here = year.iloc[month - 1]
        others = self.rows(country, place_type=here.place_type, travel_month=month)
        others = others[others.place != place]
        others = others.assign(p=self.before.predict(others)).sort_values("p").head(3) if len(others) else others
        c = self.complaints.get(place, {"unhappy": 0})
        themes = sorted(((t, c.get(t, 0)) for t in THEMES), key=lambda x: -x[1])
        return {
            "place": place, "district": here.district, "type": here.place_type, "month": MONTHS[month - 1],
            "chance": p, "level": self.level(p), "average": self.average, "past": self.place_rate[place],
            "reviews": self.place_reviews[place], "by_month": [float(x) for x in by_month],
            "unhappy": c["unhappy"], "complaints": [{"theme": t, "share": s} for t, s in themes if s > 0][:4],
            "swaps": [{"place": r.place, "district": r.district, "chance": float(r.p)}
                      for r in others.itertuples() if r.p < p - .02] if len(others) else [],
        }

    def after_trip(self, text, place=None):
        parts = sentences(text)[:40]
        if place:
            base = self.rows("Unknown", place=place).iloc[[0]]
        else:
            base = self.grid.iloc[[0]].assign(place="Unknown", place_type="Unknown", district="Unknown",
                                              country="Unknown", **self.grid[HISTORY].median().to_dict())
        # the whole review, then the review with one sentence taken out at a time
        texts = [text] + (["".join(parts[:i] + parts[i + 1:]) for i in range(len(parts))] if len(parts) > 1 else [])
        rows = pd.concat([base] * len(texts), ignore_index=True).assign(text=texts, title="")
        rows["vector"] = list(self.encoder(". " + t for t in texts))
        p = self.after.predict(rows)
        effect = [float(p[0] - x) for x in p[1:]] or [float(p[0] - self.average)]
        low = text.lower()
        return {
            "chance": float(p[0]), "unhappy": bool(p[0] >= self.after.cutoff), "cutoff": self.after.cutoff,
            "sentences": [{"text": s, "effect": e} for s, e in zip(parts, effect)],
            "themes": [t for t, pattern in THEMES.items() if re.search(pattern, low)],
            "expected": float(self.before.predict(base)[0]) if place else None,
        }


if __name__ == "__main__":
    build()
