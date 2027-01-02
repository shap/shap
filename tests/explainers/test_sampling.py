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


@pytest.mark.parametrize("nsamples", [100, 2000])
def test_output_without_variability(nsamples):
    """One output whose effects never vary must not turn the values of every output into NaN."""
    rs = np.random.RandomState(0)
    background = rs.normal(size=(20, 3))
    x = rs.normal(size=(2, 3))

    def model(X):
        return np.column_stack([X[:, 0] * X[:, 1] + X[:, 2], np.full(len(X), 0.5)])

    explainer = shap.SamplingExplainer(model, background)
    shap_values = explainer.shap_values(x, nsamples=nsamples)

    np.testing.assert_allclose(shap_values.sum(1) + explainer.expected_value, model(x), atol=1e-6)
    np.testing.assert_allclose(shap_values[:, :, 1], 0, atol=1e-10)


def test_unchanged_feature_without_variability():
    """A feature that equals the background gets no credit, even if sampling found no variability."""
    background = np.ones((300, 3))
    background[:, :2] = np.random.RandomState(0).normal(size=(300, 2))
    background[0, 0] = 9  # the only row that changes the model output

    np.random.seed(0)
    explainer = shap.SamplingExplainer(lambda X: (X[:, 0] > 5) * 1.0, background)
    shap_values = explainer.shap_values(np.array([[0.3, 0.7, 1.0]]), nsamples=60)

    assert shap_values[0, 2] == 0


def test_small_sample_budget_with_unused_feature():
    """Balancing the second round must not take samples away from a feature that has none."""
    rs = np.random.RandomState(0)
    background = rs.normal(size=(20, 2))
    x = rs.normal(size=(1, 2))

    def model(X):
        return X[:, 1] ** 2

    np.random.seed(0)
    explainer = shap.SamplingExplainer(model, background)
    shap_values = explainer.shap_values(x, nsamples=5, min_samples_per_feature=2)

    np.testing.assert_allclose(shap_values.sum(1) + explainer.expected_value, model(x), atol=1e-6)
