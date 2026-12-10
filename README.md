# Telco Customer Churn Prediction — CM2604 Machine Learning Coursework

Binary classification of telecom customer churn (Yes/No) using **K-Nearest Neighbours**, **Logistic Regression** and **Random Forest**, built with scikit-learn.

## Dataset
[Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 attributes (demographics, account details, subscribed services, charges, and the `Churn` label).
Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/`.

## Project structure
```
data/          raw dataset (unchanged)
notebooks/     01_eda → 02_preprocessing → 03_models → 04_evaluation
figures/       plots exported for the report
```

## How to run
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```
Run the notebooks in numerical order.

## Progress
- [ ] Task 1: Exploratory data analysis
- [ ] Task 2: Preprocessing, model implementation, hyperparameter tuning, evaluation
- [ ] Task 3: AI ethics and post-deployment strategy (in the report)
