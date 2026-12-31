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


def test_integer_predictions_do_not_overflow_paired_differences():
    # All predictions fit in int8, but paired differences (206, -197) do
    # not. Widening the output dtype must not change the attributions.
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    responses = {
        (0.0, 0.0): -100,
        (0.0, 1.0): -97,
        (1.0, 0.0): 106,
        (1.0, 1.0): -91,
    }

    def predict(rows, dtype):
        return np.array([responses[tuple(row)] for row in rows], dtype=dtype)

    results = {}
    for dtype in (np.int8, np.int64, np.float64):
        np.random.seed(7)
        explainer = shap.SamplingExplainer(lambda rows, dtype=dtype: predict(rows, dtype), x[[0]])
        results[dtype] = explainer.shap_values(x[[3]], nsamples=4, silent=True)[0]

    np.testing.assert_allclose(results[np.int8], [106.0, -97.0])
    np.testing.assert_allclose(results[np.int8], results[np.int64])
    np.testing.assert_allclose(results[np.int8], results[np.float64])


def test_large_integer_predictions_keep_exact_differences():
    # Casting int64 predictions to float64 before subtracting would round
    # 2**54 + 1, 2**54 and 2**54 - 1 to the same float and erase both
    # effects. The differences have to be exact first.
    def predict(rows):
        return np.int64(2**54) + rows[:, 0].astype(np.int64) - rows[:, 1].astype(np.int64)

    np.random.seed(7)
    explainer = shap.SamplingExplainer(predict, np.array([[0.0, 0.0]]))
    shap_values = explainer.shap_values(np.array([[1.0, 1.0]]), nsamples=4, silent=True)[0]
    np.testing.assert_allclose(shap_values, [1.0, -1.0])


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
