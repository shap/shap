"""Tests for shap.plots._partial_dependence."""

import numpy as np
import pandas as pd
import pytest

import shap


@pytest.fixture()
def frame():
    rs = np.random.RandomState(0)
    n = 30
    return pd.DataFrame(
        {
            "int": rs.randint(0, 100, n),
            "float": rs.randn(n),
            "cat": pd.Categorical(rs.choice(["a", "b", "c"], n)),
        }
    )


@pytest.mark.parametrize(
    "ind, ice",
    [("float", True), ("float", False), ("int", True), ("int", False), (("int", "float"), False)],
)
def test_partial_dependence_preserves_dtypes_of_other_columns(frame, ind, ice):
    """Regression test for https://github.com/shap/shap/issues/3670."""
    seen = []

    def model(x):
        seen.append(x.dtypes)
        return np.zeros(len(x))

    shap.plots.partial_dependence(ind, model, frame, ice=ice, hist=False, show=False, npoints=3)

    varied = ind if isinstance(ind, tuple) else (ind,)
    assert seen
    for dtypes in seen:
        for column in frame.columns.difference(varied):
            assert dtypes[column] == frame[column].dtype


def test_partial_dependence_passes_feature_names_to_model(frame):
    names = ["a", "b", "c"]

    def model(x):
        assert list(x.columns) == names
        return np.zeros(len(x))

    shap.plots.partial_dependence(
        "b", model, frame, feature_names=names, model_expected_value=True, hist=False, show=False, npoints=3
    )


def test_partial_dependence_does_not_modify_input(frame):
    original = frame.copy()

    def model(x):
        x.iloc[:, 1] = 0.0
        return np.zeros(len(x))

    shap.plots.partial_dependence("float", model, frame, model_expected_value=True, hist=False, show=False, npoints=3)

    pd.testing.assert_frame_equal(frame, original)
