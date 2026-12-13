"""Train, compare and save an SMS spam classifier.

Run:  python -m src.train   (downloads the data first if needed)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.download_data import DATA_PATH, main as download
from src.model import SEED, candidate_models, feature_weights

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]


def style(ax, grid_axis="y") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def load() -> pd.DataFrame:
    if not DATA_PATH.exists():
        download()
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"],
                     quoting=3, encoding="utf-8")
    df["y"] = (df.label == "spam").astype(int)
    return df


def main() -> dict:
    df = load()
    print(f"{len(df):,} messages, {df.y.mean():.1%} spam")
    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.y, test_size=0.2, stratify=df.y, random_state=SEED)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = ["average_precision", "f1", "precision", "recall"]
    cv_results = {}
    for name, model in candidate_models().items():
        s = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_results[name] = {m: round(float(np.mean(s[f"test_{m}"])), 4) for m in scoring}
        print(f"{name:20s} {cv_results[name]}")

    # PR-AUC (average precision) suits a 13%-positive problem better than accuracy
    best_name = max(cv_results, key=lambda n: (cv_results[n]["average_precision"], cv_results[n]["f1"]))
    best = candidate_models()[best_name].fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]

    # Default 0.5 threshold. Tuning it on the test set would leak, so the
    # precision-recall curve is reported instead for anyone choosing their own trade-off.
    threshold = 0.5
    pred = (proba >= threshold).astype(int)
    test = {
        "average_precision": round(float(average_precision_score(y_test, proba)), 4),
        "precision_spam": round(float(precision_score(y_test, pred)), 4),
        "recall_spam": round(float(recall_score(y_test, pred)), 4),
        "f1_spam": round(float(f1_score(y_test, pred)), 4),
        "false_positives": int(((pred == 1) & (y_test == 0)).sum()),
        "false_negatives": int(((pred == 0) & (y_test == 1)).sum()),
        "n_ham_test": int((y_test == 0).sum()),
        "n_spam_test": int((y_test == 1).sum()),
    }
    print(f"Selected {best_name}: {test}")

    # ---- Figures --------------------------------------------------------
    FIGURES.mkdir(parents=True, exist_ok=True)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(5, 4.2), dpi=150)
    ax.plot(rec, prec, color=SERIES[0], lw=2,
            label=f"{best_name.replace('_', ' ')} (AP = {test['average_precision']:.3f})")
    ax.axhline(y_test.mean(), color=INK_2, ls="--", lw=1, label="random baseline")
    ax.set_xlabel("Recall (share of spam caught)")
    ax.set_ylabel("Precision (share of flags that are spam)")
    ax.set_title("Precision-recall curve - test set")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower left")
    style(ax, grid_axis="")
    fig.tight_layout()
    fig.savefig(FIGURES / "precision_recall.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4), dpi=150)
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["ham", "spam"],
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set_title("Confusion matrix - test set")
    style(ax, grid_axis="")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png")
    plt.close(fig)

    weights = feature_weights(best)
    names = best.named_steps["tfidf"].get_feature_names_out()
    word = np.array([n.startswith("word__") for n in names])
    idx = np.where(word)[0][np.argsort(weights[word])[::-1][:15]][::-1]
    fig, ax = plt.subplots(figsize=(6, 4.8), dpi=150)
    ax.barh([names[i].removeprefix("word__") for i in idx], weights[idx], color=SERIES[0], height=0.6)
    ax.set_title("Words and phrases most indicative of spam")
    ax.set_xlabel("Model weight towards spam")
    style(ax, grid_axis="x")
    fig.tight_layout()
    fig.savefig(FIGURES / "top_spam_terms.png")
    plt.close(fig)

    # ---- Persist --------------------------------------------------------
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best, "model_name": best_name, "threshold": threshold,
                 "weights": weights, "feature_names": names, "test_metrics": test}, MODEL_PATH)
    metrics = {"selected_model": best_name, "cv": cv_results, "test": test,
               "n_train": int(len(X_train)), "n_test": int(len(X_test))}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {MODEL_PATH.relative_to(ROOT)}")
    return metrics


if __name__ == "__main__":
    main()
