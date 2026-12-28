"""All models share one interface: fit(reviews) and predict(reviews) -> chance of disappointment."""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, HISTORY, NUMERIC, full_text

warnings.filterwarnings("ignore", message="X does not have valid feature names")
SEED = 42


class Model:
    def __init__(self, **settings):
        self.settings = settings

    def new(self):
        return type(self)(**self.settings)


class Countries:
    """Countries with fewer than 100 training reviews become 'Other'."""

    def learn(self, df):
        counts = df.country.value_counts()
        self.common = set(counts[counts >= 100].index)

    def add(self, df):
        return df.assign(country_group=df.country.where(df.country.isin(self.common), "Other"))


# ---------- before the trip ----------

class TableBaseline(Model, Countries):
    """Logistic Regression or a single Decision Tree on place, month, country and past record."""

    def fit(self, df):
        self.learn(df)
        kind = self.settings["kind"]
        model = (LogisticRegression(C=.003, max_iter=2000) if kind == "logistic"
                 else DecisionTreeClassifier(max_depth=8, min_samples_leaf=100, random_state=SEED))
        self.pipe = make_pipeline(ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC)]), model)
        self.pipe.fit(self.add(df), df.disappointed)
        return self

    def predict(self, df):
        return self.pipe.predict_proba(self.add(df))[:, 1]


class PastRecord(Model):
    """No learning: the place's own past rate."""

    def fit(self, df):
        return self

    def predict(self, df):
        return df.past_rate.to_numpy()


class LightTable(Model):
    """LightGBM on the history features."""

    def fit(self, df):
        self.m = lgb.LGBMClassifier(subsample=.7, subsample_freq=1, random_state=SEED, n_jobs=2,
                                    verbose=-1, **self.settings).fit(df[HISTORY], df.disappointed)
        return self

    def predict(self, df):
        return self.m.predict_proba(df[HISTORY])[:, 1]


class CatTable(Model, Countries):
    """CatBoost on the history features plus the raw categories."""

    def frame(self, df):
        x = self.add(df)[CATEGORICAL + HISTORY].copy()
        x[CATEGORICAL] = x[CATEGORICAL].astype(str)
        return x

    def fit(self, df):
        from catboost import CatBoostClassifier
        self.learn(df)
        self.m = CatBoostClassifier(random_seed=SEED, thread_count=2, verbose=0, allow_writing_files=False,
                                    cat_features=CATEGORICAL, **self.settings)
        self.m.fit(self.frame(df), df.disappointed)
        return self

    def predict(self, df):
        return self.m.predict_proba(self.frame(df))[:, 1]


# ---------- after the trip ----------

def vectorizer(kind):
    common = dict(min_df=5, sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    if kind == "word":
        return TfidfVectorizer(ngram_range=(1, 2), max_features=20000, **common)
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=40000, **common)


class TextLogistic(Model):
    """Logistic Regression on words (kind='word') or pieces of words (kind='char')."""

    def fit(self, df):
        self.vec = vectorizer(self.settings["kind"])
        self.m = LogisticRegression(C=self.settings["C"], max_iter=2000)
        self.m.fit(self.vec.fit_transform(full_text(df)), df.disappointed)
        return self

    def predict(self, df):
        return self.m.predict_proba(self.vec.transform(full_text(df)))[:, 1]


class TextTree(Model):
    def fit(self, df):
        self.pipe = make_pipeline(vectorizer("word"),
                                  DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=SEED))
        self.pipe.fit(full_text(df), df.disappointed)
        return self

    def predict(self, df):
        return self.pipe.predict_proba(full_text(df))[:, 1]


class LightText(Model):
    """LightGBM on the 2,000 most common words plus the place's history."""

    def matrix(self, df):
        return hstack([self.vec.transform(full_text(df)), csr_matrix(df[HISTORY].to_numpy(np.float32))]).tocsr()

    def fit(self, df):
        self.vec = TfidfVectorizer(min_df=15, max_features=2000, sublinear_tf=True,
                                   strip_accents="unicode", dtype=np.float32).fit(full_text(df))
        self.m = lgb.LGBMClassifier(learning_rate=.05, min_child_samples=30, random_state=SEED, n_jobs=2,
                                    verbose=-1, **self.settings).fit(self.matrix(df), df.disappointed)
        return self

    def predict(self, df):
        return self.m.predict_proba(self.matrix(df))[:, 1]


class Meaning(Model):
    """Logistic Regression on the DistilBERT numbers (see embed.py)."""

    def fit(self, df):
        self.m = LogisticRegression(C=self.settings["C"], max_iter=2000).fit(np.stack(df.vector), df.disappointed)
        return self

    def predict(self, df):
        return self.m.predict_proba(np.stack(df.vector))[:, 1]


# ---------- combining and choosing cut-offs ----------

def forward_folds(df, years=3):
    """Learn from the past, predict the next year; repeated for the last few years."""
    for year in sorted(df.pub_year.unique())[-years:]:
        yield df[df.pub_year < year], df[df.pub_year == year]


def best_cutoff(y, p):
    """The cut-off with the highest F1 for disappointed visitors."""
    prec, rec, cut = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(cut[np.argmax(f1[:-1])])


def squash(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


class Stack:
    """A stacking ensemble whose final step only learns from forward-in-time predictions."""

    def __init__(self, bases):
        self.bases = bases  # name -> model

    def new(self):
        return Stack({k: m.new() for k, m in self.bases.items()})

    def fit(self, df):
        x, y = [], []
        for past, future in forward_folds(df):
            x.append(np.column_stack([squash(m.new().fit(past).predict(future)) for m in self.bases.values()]))
            y.append(future.disappointed)
        x, y = np.vstack(x), pd.concat(y)
        self.final = LogisticRegression(C=.1).fit(x, y)
        self.cutoff = best_cutoff(y, self.final.predict_proba(x)[:, 1])
        for m in self.bases.values():
            m.fit(df)
        return self

    def predict(self, df):
        x = np.column_stack([squash(m.predict(df)) for m in self.bases.values()])
        return self.final.predict_proba(x)[:, 1]


def fit_with_cutoff(model, df):
    """Fit any model and choose its cut-off from forward-in-time predictions."""
    model = model.new()
    if not isinstance(model, Stack):
        pairs = [(f.disappointed, model.new().fit(p).predict(f)) for p, f in forward_folds(df)]
        model.cutoff = best_cutoff(pd.concat([y for y, _ in pairs]), np.concatenate([p for _, p in pairs]))
    return model.fit(df)
