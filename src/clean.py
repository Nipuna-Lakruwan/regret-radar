"""Clean the raw reviews. Every step reports how many rows it changed.

Run: python src/clean.py
In:  data/raw/reviews.csv (never edited)
Out: data/processed/reviews_clean.csv, reports/cleaning_log.csv
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/reviews.csv"
OUT = ROOT / "data/processed/reviews_clean.csv"

# Labels in the source that do not match Sri Lanka's administrative districts.
DISTRICT_FIXES = {
    "Kalametiya Eco Bird Watching": "Hambantota",  # Tangalle is a town, not a district
    "Dambulla Cave Temple": "Matale",
    "Minneriya National Park": "Polonnaruwa",
    "Kaudulla National Park": "Polonnaruwa",
}

# Not kept, because they give away or come after the answer:
#   Rating_Class: made from Rating.  Sentiment: written by another model.
#   Helpful_Votes, Review_Delay_Days: only known after the review is posted.
#   User_Contributions: counted when the data was collected, not at review time.
KEEP = ["review_id", "place", "place_type", "city", "district", "country",
        "travel_month", "travel_year", "pub_month", "pub_year", "pub_index",
        "title", "text", "rating", "disappointed"]

BROKEN = re.compile(r"[\xc2-\xf4][\x80-\xbf]+")


def fix_encoding(s):
    """Repair text saved with the wrong encoding, e.g. 'cafÃ©' becomes 'café'."""
    def repair(m):
        try:
            return m.group().encode("latin1").decode("utf8")
        except UnicodeDecodeError:
            return m.group()
    s = BROKEN.sub(repair, s)
    # Leftover Windows control characters, e.g. \x92 is a curly apostrophe.
    return re.sub(r"[\x80-\x9f]",
                  lambda m: m.group().encode("latin1").decode("cp1252", "ignore"), s)


def tidy(s):
    return re.sub(r"\s+", " ", fix_encoding(s)).strip()


def clean(df):
    log = []

    def note(step, reason, changed):
        log.append({"step": step, "reason": reason, "rows_changed": int(changed), "rows_left": len(df)})

    df = df.reset_index().rename(columns={
        "index": "review_id", "Location_Name": "place", "Location_Type": "place_type",
        "Located_City": "city", "District": "district", "User_Country": "country",
        "Travel_Date_Month": "travel_month", "Travel_Date_Year": "travel_year",
        "Published_Date_Month": "pub_month", "Published_Date_Year": "pub_year",
        "Title": "title", "Text": "text", "Rating": "rating"})
    note("Load raw data", "Starting point", 0)

    broken = df.title.map(fix_encoding).ne(df.title) | df.text.map(fix_encoding).ne(df.text)
    before = df[["title", "text"]].copy()
    for c in ("title", "text"):
        df[c] = df[c].map(tidy)
    note("Repair broken characters", "Saved with the wrong encoding, e.g. 'cafÃ©' for 'café'", broken.sum())
    note("Tidy spacing", "Only extra spaces and line breaks removed",
         ((before != df[["title", "text"]]).any(axis=1) & ~broken).sum())

    # Months counted from year 0, so dates can be compared as whole numbers.
    df["pub_index"] = df.pub_year * 12 + df.pub_month
    bad_date = df.pub_index < df.travel_year * 12 + df.travel_month
    df = df[~bad_date]
    note("Remove impossible dates", "Published before the trip happened", bad_date.sum())

    df = df.sort_values(["pub_index", "review_id"])
    dup = df.duplicated("text")
    df = df[~dup]
    note("Remove repeated reviews", "Same text twice could appear in both training and test data", dup.sum())

    fixed = df.place.map(DISTRICT_FIXES)
    changed = fixed.notna() & (fixed != df.district)
    df["district"] = fixed.fillna(df.district)
    note("Correct districts", "Four places had the wrong district", changed.sum())

    df["disappointed"] = (df.rating <= 3).astype(int)
    note("Create target", "disappointed = 1 when the rating is 1, 2 or 3 stars", 0)
    df = df[KEEP].reset_index(drop=True)
    note("Drop unsafe columns", "Columns that reveal or follow the answer", 0)
    return df, pd.DataFrame(log)


if __name__ == "__main__":
    out, log = clean(pd.read_csv(RAW))
    out.to_csv(OUT, index=False)
    log.to_csv(ROOT / "reports/cleaning_log.csv", index=False)
    print(log.to_string(index=False))
    print(out.disappointed.agg(["size", "mean"]).round(4).to_dict())
