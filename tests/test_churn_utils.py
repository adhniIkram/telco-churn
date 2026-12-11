"""Unit tests for the data preparation and preprocessing pipeline (run with: pytest)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn_utils import (ADDON_COLS, BINARY_CAT, BINARY_NUM, NOMINAL, NUMERIC, ORDINAL, TARGET,
                         build_preprocessor, load_and_prepare, split_data)


def dense(a):
    return a.toarray() if hasattr(a, "toarray") else a


@pytest.fixture(scope="module")
def df():
    return load_and_prepare()


def test_shape_and_identifier_removed(df):
    assert df.shape == (7043, 21)
    assert "customerID" not in df.columns


def test_total_charges_cleaned(df):
    assert df["TotalCharges"].dtype == float
    assert df["TotalCharges"].isna().sum() == 0
    # The 11 originally blank values belong to tenure-0 customers and are set to 0
    assert (df["tenure"] == 0).sum() == 11
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_target_is_binary(df):
    assert set(df[TARGET].unique()) == {0, 1}
    assert df[TARGET].mean() == pytest.approx(0.2654, abs=1e-3)


def test_num_addon_services(df):
    assert df["NumAddOnServices"].between(0, len(ADDON_COLS)).all()
    assert (df["NumAddOnServices"] == (df[ADDON_COLS] == "Yes").sum(axis=1)).all()


def test_feature_groups_cover_every_column_once(df):
    groups = NUMERIC + ORDINAL + BINARY_CAT + BINARY_NUM + NOMINAL
    assert len(groups) == len(set(groups))
    assert set(groups) == set(df.columns) - {TARGET}


def test_split_is_stratified_and_disjoint(df):
    X_train, X_test, y_train, y_test = split_data(df)
    assert (len(X_train), len(X_test)) == (5634, 1409)
    assert X_train.index.intersection(X_test.index).empty
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.005)


def test_preprocessor_output(df):
    X = df.drop(columns=TARGET)
    out = dense(build_preprocessor(StandardScaler()).fit_transform(X))
    assert out.shape == (len(X), 39)
    assert not np.isnan(out).any()


def test_contract_keeps_its_order(df):
    X = df.drop(columns=TARGET)
    prep = build_preprocessor().fit(X)  # unscaled, so Contract stays as codes 0/1/2
    names = list(prep.get_feature_names_out())
    codes = dense(prep.transform(X))[:, names.index("ord__Contract")]
    expected = X["Contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2}).to_numpy()
    assert (codes == expected).all()


def test_scaler_learns_from_training_data_only(df):
    X_train, X_test, _, _ = split_data(df)
    prep = build_preprocessor(StandardScaler()).fit(X_train)
    scaler = prep.named_transformers_["num"]
    assert scaler.mean_ == pytest.approx(X_train[NUMERIC].mean().to_numpy())
