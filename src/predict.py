"""Score customers with the selected churn model.

Run from the project root, after notebooks/02_models.ipynb has saved the trained models:
    python src/predict.py data/WA_Fn-UseC_-Telco-Customer-Churn.csv --threshold 0.5 --output predictions.csv

The input CSV needs the same columns as the original dataset; customerID and Churn are optional.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from churn_utils import MODEL_DIR, TARGET, prepare_features


def select_model(bundle):
    """The tuned model with the highest cross-validated F1, as chosen in 03_evaluation.ipynb."""
    name = max(bundle["tuned"], key=lambda n: bundle["cv_results"][n]["mean_test_f1"][bundle["best_index"][n]])
    return name, bundle["tuned"][name]


def main():
    parser = argparse.ArgumentParser(description="Predict the churn probability of each customer in a CSV file.")
    parser.add_argument("csv", type=Path, help="customer records to score")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="probability at or above which a customer is flagged (default: 0.5)")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"), help="where to write the results")
    args = parser.parse_args()

    name, model = select_model(joblib.load(MODEL_DIR / "trained_models.joblib"))

    customers = prepare_features(pd.read_csv(args.csv))
    ids = customers.pop("customerID") if "customerID" in customers else pd.Series(range(len(customers)))
    customers = customers.drop(columns=TARGET, errors="ignore")

    proba = model.predict_proba(customers)[:, 1]
    results = pd.DataFrame({
        "customerID": ids.to_numpy(),
        "churn_probability": proba.round(4),
        "flagged": (proba >= args.threshold).astype(int),
    }).sort_values("churn_probability", ascending=False)
    results.to_csv(args.output, index=False)

    print(f"Model: {name} | {len(results)} customers scored | "
          f"{results['flagged'].sum()} flagged at threshold {args.threshold} | saved to {args.output}")


if __name__ == "__main__":
    main()
