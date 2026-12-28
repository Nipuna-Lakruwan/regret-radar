"""Download the raw reviews (CC BY 4.0) and check they are the exact file used here."""
import hashlib
from urllib.request import urlopen

from features import ROOT

URL = ("https://huggingface.co/datasets/UOM-CSE-E23/Sri-Lankan-Tourism-Review-Incongruence/"
       "resolve/main/Processed_Reviews_with_Sentiment.csv")
SHA = "bb81a5df3003e89dafbe8211c85e1a05655b17272b5a9f66e6f96399fb57d371"

if __name__ == "__main__":
    out = ROOT / "data/raw/reviews.csv"
    data = urlopen(URL).read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise SystemExit("The online file has changed since this project was built.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print("saved", len(data), "bytes")
