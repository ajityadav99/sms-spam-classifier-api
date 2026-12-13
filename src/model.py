"""Model definitions and per-message explanation helpers (shared by training and the API)."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SEED = 42


def features() -> FeatureUnion:
    """Word uni/bi-grams plus character 3-5-grams.

    Character n-grams catch obfuscated spam such as "fr33", "txt NOW" or URLs
    split by spaces, which word tokens miss.
    """
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 lowercase=True, strip_accents="unicode")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                 sublinear_tf=True, lowercase=True)),
    ])


def candidate_models() -> dict[str, Pipeline]:
    return {
        "naive_bayes": Pipeline([("tfidf", features()), ("clf", MultinomialNB(alpha=0.1))]),
        "logistic_regression": Pipeline([
            ("tfidf", features()),
            ("clf", LogisticRegression(C=20, max_iter=3000, class_weight="balanced",
                                       random_state=SEED)),
        ]),
        "linear_svm": Pipeline([
            ("tfidf", features()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced",
                                                     random_state=SEED), cv=5)),
        ]),
    }


def feature_weights(pipeline: Pipeline) -> np.ndarray:
    """One weight per feature; positive pushes towards spam."""
    clf = pipeline.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        return clf.coef_[0]
    if isinstance(clf, MultinomialNB):
        return clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    if isinstance(clf, CalibratedClassifierCV):
        return np.mean([c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0)
    raise TypeError(f"Unsupported classifier {type(clf).__name__}")


def explain(pipeline: Pipeline, text: str, weights: np.ndarray, names: np.ndarray,
            top_k: int = 5) -> list[dict]:
    """Top word-level features in this message that pushed it towards spam."""
    x = pipeline.named_steps["tfidf"].transform([text]).tocoo()
    contrib = [(names[j], v * weights[j]) for j, v in zip(x.col, x.data)
               if names[j].startswith("word__")]
    contrib.sort(key=lambda t: t[1], reverse=True)
    return [{"token": n.removeprefix("word__"), "weight": round(float(w), 4)}
            for n, w in contrib[:top_k] if w > 0]
