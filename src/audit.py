"""Look for problems in the raw reviews before changing anything."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/raw/reviews.csv")
print("shape", df.shape, "\nnulls\n", df.isna().sum()[lambda s: s > 0])
print("exact duplicate rows", df.duplicated().sum())
print("duplicate title+text", df.duplicated(["Title", "Text"]).sum())
print("duplicate text", df.duplicated(["Text"]).sum())
g = df.groupby("Text")
print("same text, different place", (g.Location_Name.nunique() > 1).sum(),
      "| same text, different rating", (g.Rating.nunique() > 1).sum())
df["bad"] = (df.Rating <= 3).astype(int)
print("disappointed", df.bad.sum(), round(df.bad.mean(), 4))
t = df.Travel_Date_Year * 12 + df.Travel_Date_Month
p = df.Published_Date_Year * 12 + df.Published_Date_Month
print("published before travel", (p < t).sum(), "| over 12 months later", (p - t > 12).sum())
print(df.groupby("Published_Date_Year").bad.agg(["size", "mean"]).round(3))
print(df.groupby("Travel_Date_Month").bad.agg(["size", "mean"]).round(3))
print(df.groupby("Location_Type").bad.agg(["size", "mean"]).round(3).sort_values("mean"))
pl = df.groupby("Location_Name").bad.agg(["size", "mean"]).round(3).sort_values("mean")
print(pl.head(6), pl.tail(12), pl["size"].describe())
print("place -> many cities/types", (df.groupby("Location_Name")[["Located_City", "Location_Type", "District"]].nunique() > 1).sum().to_dict())
print(df.groupby("District").Province.unique())
print("text chars", df.Text.str.len().describe().round(0).to_dict())
print("truncated endings", df.Text.str.strip().str.endswith(("...", "…", "More")).sum())
print("mojibake", df.Text.str.contains("Ã|â€|�").sum(), "| html", df.Text.str.contains(r"<\w+|&amp;|<br").sum())
print("non-ascii-heavy", (df.Text.map(lambda s: sum(ord(c) > 127 for c in s) / len(s)) > .2).sum())
print(df.User_Country.value_counts().head(8))
first = df.groupby("Location_Name").Published_Date_Year.min()
print("places first seen by year", first.value_counts().sort_index().to_dict())
