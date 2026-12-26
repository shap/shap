"""Unit tests for the Sampling explainer."""

import numpy as np
import pandas as pd
import pytest

import shap


def test_null_model_small():
    explainer = shap.SamplingExplainer(lambda x: np.zeros(x.shape[0]), np.ones((2, 4)), nsamples=100)
    shap_values = explainer.shap_values(np.ones((1, 4)))
    assert np.sum(np.abs(shap_values)) < 1e-8


def test_null_model_small_pandas_dataframe():
    explainer = shap.SamplingExplainer(lambda x: pd.DataFrame(np.zeros(x.shape[0])), np.ones((2, 4)), nsamples=100)
    shap_values = explainer.shap_values(np.ones((1, 4)))
    assert np.sum(np.abs(shap_values)) < 1e-8


def test_null_model_small_pandas_series():
    explainer = shap.SamplingExplainer(lambda x: pd.Series(np.zeros(x.shape[0])), np.ones((2, 4)), nsamples=100)
    shap_values = explainer.shap_values(np.ones((1, 4)))
    assert np.sum(np.abs(shap_values)) < 1e-8


def test_null_model_small_new():
    explainer = shap.explainers.SamplingExplainer(lambda x: np.zeros(x.shape[0]), np.ones((2, 4)), nsamples=100)
    shap_values = explainer(np.ones((1, 4)))
    assert np.sum(np.abs(shap_values.values)) < 1e-8


def test_null_model():
    explainer = shap.SamplingExplainer(lambda x: np.zeros(x.shape[0]), np.ones((2, 10)), nsamples=100)
    shap_values = explainer.shap_values(np.ones((1, 10)))
    assert np.sum(np.abs(shap_values)) < 1e-8


def test_front_page_model_agnostic():
    sklearn = pytest.importorskip("sklearn")
    train_test_split = pytest.importorskip("sklearn.model_selection").train_test_split

    # print the JS visualization code to the notebook
    shap.initjs()

    # train a SVM classifier
    X_train, X_test, Y_train, _ = train_test_split(*shap.datasets.iris(), test_size=0.2, random_state=0)
    svm = sklearn.svm.SVC(kernel="rbf", probability=True)
    svm.fit(X_train, Y_train)

    # use Kernel SHAP to explain test set predictions
    explainer = shap.SamplingExplainer(svm.predict_proba, X_train, nsamples=100)
    explainer.shap_values(X_test)


@pytest.mark.parametrize("nsamples", [0, 1, 5, -10, "bogus", np.array([1, 2])])
def test_sampling_invalid_nsamples(nsamples):
    # With 3 varying features, nsamples < 6 leaves some features with zero
    # samples and silently returned all-NaN SHAP values.
    rng = np.random.RandomState(0)
    background = rng.rand(10, 3)
    x = rng.rand(1, 3)
    explainer = shap.SamplingExplainer(lambda v: v[:, 0] * 2 + v[:, 1] - v[:, 2], background)
    with pytest.raises(ValueError, match="nsamples must be"):
        explainer(x, nsamples=nsamples)


def test_sampling_minimum_nsamples():
    rng = np.random.RandomState(0)
    background = rng.rand(10, 3)
    x = rng.rand(1, 3)
    explainer = shap.SamplingExplainer(lambda v: v[:, 0] * 2 + v[:, 1] - v[:, 2], background)
    values = explainer(x, nsamples=6).values
    assert np.all(np.isfinite(values))


def test_sampling_default_nsamples_many_features():
    # The __call__ default budget must satisfy the 2 * M minimum even when
    # more than 1000 features vary (default was a flat 2000), while an
    # explicitly supplied budget below the minimum still raises.
    background = np.zeros((2, 1001))
    x = np.ones((1, 1001))
    explainer = shap.SamplingExplainer(lambda v: v.sum(axis=1), background)
    values = explainer(x).values
    assert np.all(np.isfinite(values))
    with pytest.raises(ValueError, match="nsamples must be"):
        explainer(x, nsamples=2000)
