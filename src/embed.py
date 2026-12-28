"""Turn review text into 768 numbers that capture meaning, using a frozen DistilBERT.

The model (distilbert-base-uncased-finetuned-sst-2-english) learned sentiment from
movie reviews. It is not trained further here, so it has never seen our ratings.
Run: python src/embed.py
"""
import time

import numpy as np
import pandas as pd

from features import ROOT, full_text

NAME = "distilbert-base-uncased-finetuned-sst-2-english"
FILE = ROOT / "data/processed/embeddings.npz"


class Encoder:
    def __init__(self, source=NAME, device=None, **kw):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(source, **kw)
        self.net = AutoModel.from_pretrained(source, **kw).to(self.device).eval()

    def __call__(self, texts, batch=32, progress=False):
        """First-token vector and average vector are added together, then scaled to length 1."""
        texts = list(texts)
        order = np.argsort([len(t) for t in texts])  # similar lengths together is faster
        out, start = np.zeros((len(texts), 768), np.float32), time.time()
        with self.torch.no_grad():
            for i in range(0, len(order), batch):
                pick = order[i:i + batch]
                x = self.tok([texts[j] for j in pick], padding=True, truncation=True, max_length=256,
                             return_tensors="pt").to(self.device)
                h = self.net(**x).last_hidden_state
                mask = x["attention_mask"].unsqueeze(-1)
                v = h[:, 0] + (h * mask).sum(1) / mask.sum(1)
                out[pick] = self.torch.nn.functional.normalize(v, dim=1).cpu().numpy()
                if progress and (i // batch) % 100 == 0:
                    print(f"{i + len(pick)}/{len(texts)} in {time.time() - start:.0f}s", flush=True)
        return out


def attach(df):
    """Add each review's numbers as a column called 'vector'."""
    saved = np.load(FILE)
    where = {r: i for i, r in enumerate(saved["review_id"])}
    vectors = saved["vectors"].astype(np.float32)
    return df.assign(vector=[vectors[where[r]] for r in df.review_id])


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data/processed/reviews_clean.csv")
    vectors = Encoder()(full_text(df), progress=True)
    np.savez_compressed(FILE, review_id=df.review_id.to_numpy(), vectors=vectors.astype(np.float16))
    print("saved", vectors.shape)
