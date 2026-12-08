"""Select a classifier by cross-validation and evaluate it on held-out data."""

import json
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SEED = 42
TARGET = "malignant"


def main():
    data = pd.read_csv(ROOT / "dataset.csv")
    features = data.drop(columns=TARGET)
    x_train, x_test, y_train, y_test = train_test_split(
        features, data[TARGET], test_size=0.2, stratify=data[TARGET], random_state=SEED
    )

    candidates = {
        "logistic": LogisticRegression(max_iter=3000, random_state=SEED),
        "svm": SVC(probability=True, random_state=SEED),
        "forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2),
    }
    pipelines = {
        name: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
        for name, estimator in candidates.items()
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {
        name: float(cross_val_score(pipeline, x_train, y_train, cv=folds, scoring="roc_auc").mean())
        for name, pipeline in pipelines.items()
    }
    selected = max(scores, key=scores.get)
    model = pipelines[selected].fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    report = {
        "selected_model": selected,
        "cv_roc_auc": scores,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "test_roc_auc": roc_auc_score(y_test, probabilities),
        "classification": classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    joblib.dump(model, ROOT / "model.joblib")

    matrix = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=[0, 1], display_labels=["Benign", "Malignant"], cmap="Blues"
    )
    matrix.ax_.set_title("Confusion matrix · held-out test set")
    matrix.figure_.savefig(ROOT / "confusion.png", dpi=150, bbox_inches="tight")
    plt.close(matrix.figure_)

    roc = RocCurveDisplay.from_predictions(y_test, probabilities, plot_chance_level=True)
    roc.ax_.set_title("Malignant classification · held-out ROC curve")
    roc.figure_.savefig(ROOT / "roc.png", dpi=150, bbox_inches="tight")
    plt.close(roc.figure_)
    print(f"{selected}: test accuracy {report['classification']['accuracy']:.2%}, ROC-AUC {report['test_roc_auc']:.4f}")


if __name__ == "__main__":
    main()
