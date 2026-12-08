"""Run inference on one row from the bundled benchmark dataset."""

import argparse

import joblib
import pandas as pd

from train import ROOT, TARGET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0, help="Zero-based row index.")
    args = parser.parse_args()
    data = pd.read_csv(ROOT / "dataset.csv")
    if not 0 <= args.index < len(data):
        parser.error(f"--index must be between 0 and {len(data) - 1}")

    features = data.drop(columns=TARGET).iloc[[args.index]]
    model = joblib.load(ROOT / "model.joblib")
    labels = {0: "benign", 1: "malignant"}
    actual = data[TARGET].iloc[args.index]
    predicted = model.predict(features)[0]
    probability = model.predict_proba(features)[0, 1]
    print(f"Actual: {labels[actual]} | Predicted: {labels[predicted]}")
    print(f"Model-estimated malignancy probability: {probability:.4f}")
    print("For educational benchmark use only.")


if __name__ == "__main__":
    main()
