"""Export the final models so the whole app can run inside a browser, with no server.

python src/export_web.py          numbers and page for the web version
python src/export_web.py checks   Python answers for tests/check_web.mjs to match
python src/export_web.py onnx     DistilBERT as a small 8-bit ONNX file (needs onnx and onnxruntime)
"""
import json
import sys

import numpy as np
import pandas as pd

from embed import NAME, Encoder
from features import HISTORY, ROOT, THEMES

WEB = ROOT / "web"
MODEL = WEB / "model/distilbert"
VECTORS = ROOT / "data/processed/web_vectors.npz"


def tree(node):
    """[feature, threshold, left, right] for a split, a number for a leaf."""
    if "leaf_value" in node:
        return node["leaf_value"]
    assert node["decision_type"] == "<="
    return [node["split_feature"], node["threshold"], tree(node["left_child"]), tree(node["right_child"])]


def words(vec, coef=None):
    names = vec.get_feature_names_out().tolist()
    out = {"terms": names, "idf": [float(f"{x:.7g}") for x in vec.idf_]}
    if coef is not None:
        out["coef"] = [float(f"{x:.6g}") for x in coef]
    return out


def linear(m):
    return {"coef": [float(x) for x in m.coef_[0]], "bias": float(m.intercept_[0])}


def numbers():
    from models import squash
    from radar import Radar
    r = Radar()
    a = r.after.bases
    countries = r.countries + ["Other"]
    grid = r.grid.sort_values(["place", "travel_month"]).reset_index(drop=True)
    places = grid.drop_duplicates("place")
    risk = np.stack([r.before.predict(r.rows(c).sort_values(["place", "travel_month"])).reshape(-1, 12) for c in countries], 1)
    unknown = r.grid.iloc[[0]].assign(place="Unknown", place_type="Unknown", district="Unknown", country="Unknown",
                                      **r.grid[HISTORY].median().to_dict())
    base = pd.concat([unknown] + [r.rows("Unknown", place=p).iloc[[0]] for p in places.place], ignore_index=True)
    w, c, lt = a["Words"], a["Word pieces"], a["LightGBM"]
    data = {
        "countries": countries, "average": r.average, "last": r.last, "high": r.high, "cutoff": r.after.cutoff,
        "places": [{"name": p.place, "type": p.place_type, "district": p.district, "past": r.place_rate[p.place],
                    "reviews": r.place_reviews[p.place], "complaints": r.complaints.get(p.place, {"unhappy": 0}),
                    "risk": np.round(risk[i], 5).tolist()} for i, p in enumerate(places.itertuples())],
        # row 0 is "no place given", then one row per place
        "history": base[HISTORY].astype(np.float32).astype(float).to_numpy().tolist(),
        "before_logit": squash(a["Before-trip"].predict(base)).tolist(), "expected": r.before.predict(base).tolist(),
        "themes": THEMES,
        "word": {**words(w.vec, w.m.coef_[0]), "bias": float(w.m.intercept_[0])},
        "char": {**words(c.vec, c.m.coef_[0]), "bias": float(c.m.intercept_[0])},
        "light": {**words(lt.vec), "trees": [tree(t["tree_structure"]) for t in lt.m.booster_.dump_model()["tree_info"]]},
        "meaning": linear(a["Language model"].m), "final": linear(r.after.final),
        "scores": json.loads((ROOT / "reports/summary.json").read_text()),
    }
    WEB.mkdir(exist_ok=True)
    (WEB / "radar.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print("radar.json", round((WEB / "radar.json").stat().st_size / 1e6, 1), "MB")
    page = (ROOT / "app/static/index.html").read_text()
    (WEB / "index.html").write_text(page.replace("<!--engine-->", '<script type="module" src="engine.js"></script>'))


def sample(n=150):
    return pd.read_csv(ROOT / "data/processed/reviews_clean.csv").sample(n, random_state=7)


def vectors():
    df = sample()
    np.savez(VECTORS, small=QuantEncoder()(". " + df.text), full=Encoder(device="cpu")(". " + df.text))


def checks():
    """Python's own answers for real reviews, for the JavaScript to match."""
    import subprocess
    # a separate process: LightGBM and PyTorch can lock up when they share one
    subprocess.run([sys.executable, __file__, "vectors"], check=True)
    from radar import Radar
    r, df, saved = Radar(), sample(), np.load(VECTORS)
    vectors, exact, n = saved["small"], saved["full"], len(df)
    rows = []
    for t, p, v, e in zip(df.text, df.place, vectors, exact):
        out = {}
        for name, vec in (("small", v), ("full", e)):
            row = r.rows("Unknown", place=p).iloc[[0]].assign(text=t, title="")
            row["vector"] = [vec]
            out[name] = float(r.after.predict(row)[0])
        rows.append({"text": t, "place": p, "vector": v.astype(float).round(7).tolist(), **out})
    trips = []
    for i, (p, c, m) in enumerate(zip(df.place[:40], (r.countries * 4)[:40], list(range(1, 13)) * 4)):
        trips.append({"place": p, "country": c, "month": m, "answer": r.before_trip(p, m, c)})
    (ROOT / "data/processed/web_checks.json").write_text(json.dumps({"reviews": rows, "trips": trips}))
    gap = np.abs([x["small"] - x["full"] for x in rows])
    flips = sum((x["small"] >= r.after.cutoff) != (x["full"] >= r.after.cutoff) for x in rows)
    print(f"8-bit against full DistilBERT on {n} reviews: mean gap {gap.mean():.4f}, largest {gap.max():.3f}, "
          f"different answers {flips}")


class QuantEncoder:
    """The same steps as Encoder, using the 8-bit ONNX file."""

    def __init__(self):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(NAME)
        self.net = ort.InferenceSession(str(MODEL / "onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])

    def __call__(self, texts):
        out = []
        for t in texts:
            x = self.tok(t, truncation=True, max_length=256, return_tensors="np")
            h = self.net.run(None, {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]})[0][0]
            v = h[0] + h.mean(0)
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def onnx():  # LightGBM is not imported here: it and PyTorch can crash when tracing together
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer
    (MODEL / "onnx").mkdir(parents=True, exist_ok=True)
    net = AutoModel.from_pretrained(NAME, attn_implementation="eager").eval()
    AutoTokenizer.from_pretrained(NAME).save_pretrained(MODEL)
    net.config.save_pretrained(MODEL)

    class Hidden(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, input_ids, attention_mask):
            return self.net(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    ids = torch.randint(5, 900, (2, 12))
    full = ROOT / "data/processed/distilbert.onnx"
    axes = {0: "batch", 1: "words"}
    torch.onnx.export(Hidden().eval(), (ids, torch.ones_like(ids)), str(full), input_names=["input_ids", "attention_mask"],
                      output_names=["last_hidden_state"], opset_version=14, dynamo=False,
                      dynamic_axes={"input_ids": axes, "attention_mask": axes, "last_hidden_state": axes})
    quantize_dynamic(str(full), str(MODEL / "onnx/model_quantized.onnx"), weight_type=QuantType.QInt8, per_channel=True)
    print("8-bit model", round((MODEL / "onnx/model_quantized.onnx").stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    if sys.argv[1:] == ["onnx"]:
        onnx()
    elif sys.argv[1:] == ["vectors"]:
        vectors()
    elif sys.argv[1:] == ["checks"]:
        checks()
    else:
        numbers()
