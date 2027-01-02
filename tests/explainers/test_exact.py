"""Unit tests for the Exact explainer."""

import pickle

import numpy as np
import pytest
from conftest import compare_numpy_outputs_against_baseline
from shap._cutils import compute_grey_code_row_values_st

import shap

from . import common


def test_tabular_simple_case():
    import pytest

    xgboost = pytest.importorskip("xgboost")
    sk = pytest.importorskip("sklearn")

    model = xgboost.XGBClassifier(tree_method="exact", base_score=0.5)
    X, y = sk.datasets.make_classification(n_samples=100, n_features=2, n_informative=2, n_redundant=0)

    X_train = X[:80]
    X_test = X[80:]
    y_train = y[:80]
    model.fit(X_train, y_train)
    ex = shap.explainers.ExactExplainer(model.predict_proba, X_train)
    shap_values = ex(X_test)

    pred = model.predict_proba(X_test)
    # check additivity
    np.testing.assert_allclose(shap_values.base_values + shap_values.values.sum(axis=1), pred, atol=1e-6)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_interactions():
    model, data = common.basic_xgboost_scenario(100)
    return common.test_interactions_additivity(shap.explainers.ExactExplainer, model.predict, data, data)


def test_multi_output_interactions():
    row_values = np.zeros((2, 2, 2))
    mask = np.zeros(2, dtype=bool)
    inds = np.array([0, 1], dtype=np.int64)
    outputs = np.array([[0.0, 10.0], [2.0, 20.0], [8.0, 80.0], [3.0, 30.0]])
    shapley_coeff = np.array([0.5, 0.5])
    extended_delta_indexes = np.array([2147483647, 0, 1, 0], dtype=np.int64)

    compute_grey_code_row_values_st(row_values, mask, inds, outputs, shapley_coeff, extended_delta_indexes, 2147483647)

    expected = np.array([[[0.0, 0.0], [1.5, 20.0]], [[1.5, 20.0], [0.0, 0.0]]])
    np.testing.assert_allclose(row_values, expected)


def test_interactions_match_coalition_means():
    background = np.array([[0.0, 2.0], [2.0, 0.0]])
    rows = np.array([[4.0, 3.0]])

    def model(data):
        left, right = data.T
        return left * right + 2 * left

    explanation = shap.ExactExplainer(model, background)(rows, interactions=2)
    # The empty, left-only, right-only and full coalition means are 2, 12, 5 and 20.
    np.testing.assert_array_equal(explanation.base_values, [2.0])
    np.testing.assert_array_equal(explanation.values, [[[10.0, 2.5], [2.5, 3.0]]])


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_single_output_auto_masker():
    model, data = common.basic_xgboost_scenario(100)
    return common.test_additivity(shap.explainers.ExactExplainer, model.predict, data, data)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_single_output_auto_masker_single_value():
    # This currently fails with an MemoryError, I assume due to having a different dimension than required!
    model, data = common.basic_xgboost_scenario(1)
    return common.test_additivity(shap.explainers.ExactExplainer, model.predict, data, data)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_single_output_auto_masker_minimal():
    model, data = common.basic_xgboost_scenario(2)
    return common.test_additivity(shap.explainers.ExactExplainer, model.predict, data, data)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_multi_output_auto_masker():
    model, data = common.basic_xgboost_scenario(100)
    return common.test_additivity(shap.explainers.ExactExplainer, model.predict_proba, data, data)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_single_output_partition_masker():
    model, data = common.basic_xgboost_scenario(100)
    return common.test_additivity(shap.explainers.ExactExplainer, model.predict, shap.maskers.Partition(data), data)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_multi_output_partition_masker():
    model, data = common.basic_xgboost_scenario(100)
    return common.test_additivity(
        shap.explainers.ExactExplainer, model.predict_proba, shap.maskers.Partition(data), data
    )


@pytest.mark.parametrize("multi_output", [False, True])
def test_partition_masker_with_logit_link(multi_output):
    background = np.array([[0.0, 1.0, -1.0], [1.0, 0.5, 0.0], [-0.5, 0.0, 2.0], [0.5, -1.0, 1.0]])
    rows = np.array([[1.0, 2.0, 0.5], [0.0, -1.0, -2.0]])
    clustering = np.array([[0.0, 1.0, 0.5, 2.0], [3.0, 2.0, 1.0, 3.0]])

    def model(data):
        prob = 1 / (1 + np.exp(-data @ np.array([1.0, -0.5, 0.75])))
        return np.column_stack([1 - prob, prob]) if multi_output else prob

    link = shap.links.logit
    masker = shap.maskers.Partition(background, clustering=clustering)
    explanation = shap.ExactExplainer(model, masker, link=link)(rows)

    np.testing.assert_allclose(explanation.base_values[0], link(model(background).mean(0)))
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(1), link(model(rows)))

    # the model is additive in logit space, so the clustering must not change the values
    independent = shap.ExactExplainer(model, shap.maskers.Independent(background), link=link)(rows)
    np.testing.assert_allclose(explanation.values, independent.values)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_single_output_independent_masker():
    model, data = common.basic_xgboost_scenario(100)
    return common.test_additivity(shap.explainers.ExactExplainer, model.predict, shap.maskers.Independent(data), data)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_multi_output_independent_masker():
    model, data = common.basic_xgboost_scenario(100)
    return common.test_additivity(
        shap.explainers.ExactExplainer, model.predict_proba, shap.maskers.Independent(data), data
    )


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_serialization():
    model, data = common.basic_xgboost_scenario()
    return common.test_serialization(shap.explainers.ExactExplainer, model.predict, data, data)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_serialization_no_model_or_masker():
    model, data = common.basic_xgboost_scenario()
    return common.test_serialization(
        shap.explainers.ExactExplainer,
        model.predict,
        data,
        data,
        model_saver=False,
        masker_saver=False,
        model_loader=lambda _: model.predict,
        masker_loader=lambda _: data,
    )


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_serialization_no_model_or_masker_reduced():
    import pytest

    X, y = shap.datasets.adult()
    X = X.iloc[:, :3]
    xgboost = pytest.importorskip("xgboost")
    data = X

    model = xgboost.XGBClassifier(tree_method="exact", base_score=0.5, seed=42)
    model.fit(X, y)

    return common.test_serialization(
        shap.explainers.ExactExplainer,
        model.predict,
        data,
        data,
        model_saver=False,
        masker_saver=False,
        model_loader=lambda _: model.predict,
        masker_loader=lambda _: data,
    )


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_serialization_custom_model_save():
    model, data = common.basic_xgboost_scenario()
    return common.test_serialization(
        shap.explainers.ExactExplainer, model.predict, data, data, model_saver=pickle.dump, model_loader=pickle.load
    )


def test_multi_output_with_non_varying_features():
    """Test 2D code path when some features don't vary from background.

    This reproduces a bug in compute_grey_code_row_values_2d where the inner
    loop iterates over rv.shape(0) and indexes rv(rvi, ...) instead of
    iterating over inds.shape(0) and indexing rv(inds(rvi), ...).
    The bug is invisible when all features vary (inds == [0,1,...,M-1]),
    but causes wrong results when only a subset varies.
    """
    # 4 features, multi-output model
    # Background: single sample so we can control exactly which features vary
    background = np.array([[0.0, 1.0, 2.0, 3.0]])

    # Simple linear multi-output model: returns [sum_of_features, 2*sum_of_features]
    def model(X):
        s = X.sum(axis=1)
        return np.column_stack([s, 2 * s])

    # Test sample: features 0 and 2 match the background, features 1 and 3 differ
    # So inds should be [1, 3] (only 2 of 4 features vary)
    test_x = np.array([[0.0, 5.0, 2.0, 7.0]])

    explainer = shap.explainers.ExactExplainer(model, background)
    shap_values = explainer(test_x)

    # Additivity check: base_values + sum(shap_values) == model prediction
    pred = model(test_x)
    reconstructed = shap_values.base_values + shap_values.values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, pred, atol=1e-10)

    # Non-varying features (0 and 2) should have zero SHAP values
    np.testing.assert_allclose(shap_values.values[0, 0, :], 0.0, atol=1e-10)
    np.testing.assert_allclose(shap_values.values[0, 2, :], 0.0, atol=1e-10)

    # Varying features (1 and 3) should have non-zero SHAP values
    assert np.any(np.abs(shap_values.values[0, 1, :]) > 1e-10)
    assert np.any(np.abs(shap_values.values[0, 3, :]) > 1e-10)


def test_interactions_non_varying_middle_feature():
    """Regression test for GH #5335: the ST kernel must map local pair positions through inds.

    Feature 1 equals the background value, so inds = [0, 2] and the local pair (0, 1)
    must be written to the global cells (0, 2) / (2, 0) with a positive sign.
    """

    def model(x):
        return x[:, 0] * x[:, 2]

    background = np.zeros((1, 3))
    test_x = np.array([[2.0, 0.0, 3.0]])  # feature 1 matches the background, so inds = [0, 2]

    shap_values = shap.explainers.ExactExplainer(model, background)(test_x, interactions=2)

    expected = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    np.testing.assert_allclose(shap_values.values[0], expected, atol=1e-10)

    pred = model(test_x)
    np.testing.assert_allclose(shap_values.base_values[0] + shap_values.values[0].sum(), pred, atol=1e-10)


def test_interactions_non_varying_leading_features():
    """Regression test for GH #5335: invariant leading features made the ST kernel read shapley_coeff out of bounds.

    Features 0 and 1 equal the background, so inds = [2, 3]. On the unpatched kernel the
    both-off branch runs even at set_size == M and reads one past the length-M shapley_coeff
    array, leaving denormal garbage in cells (0, 1) / (1, 0) and no value at (2, 3).
    """

    def model(x):
        return x[:, 2] * x[:, 3]

    background = np.zeros((1, 4))
    test_x = np.array([[0.0, 0.0, 2.0, 3.0]])  # features 0 and 1 match the background, so inds = [2, 3]

    shap_values = shap.explainers.ExactExplainer(model, background)(test_x, interactions=2)

    expected = np.zeros((4, 4))
    expected[2, 3] = 3.0
    expected[3, 2] = 3.0
    np.testing.assert_allclose(shap_values.values[0], expected, atol=1e-10)

    # cells outside the interaction must stay exactly zero (the OOB read wrote denormal garbage here)
    np.testing.assert_array_equal(shap_values.values[0][:2, :2], np.zeros((2, 2)))

    pred = model(test_x)
    np.testing.assert_allclose(shap_values.base_values[0] + shap_values.values[0].sum(), pred, atol=1e-10)


def test_multi_output_interactions_non_varying_feature():
    """Regression test for GH #5335 covering compute_grey_code_row_values_st_2d with inds != arange(M).

    Feature 1 equals the background, so inds = [0, 2]: output 0 is multiplicative (a 3/3
    interaction between features 0 and 2) and output 1 is linear (main effects only).
    """

    def model(x):
        return np.column_stack([x[:, 0] * x[:, 2], x[:, 0] - x[:, 2]])

    background = np.zeros((1, 3))
    test_x = np.array([[2.0, 0.0, 3.0]])  # feature 1 matches the background, so inds = [0, 2]

    shap_values = shap.explainers.ExactExplainer(model, background)(test_x, interactions=2)

    values = shap_values.values[0].reshape(3, 3, 2)  # (feature, feature, output)
    expected = np.stack(
        [
            np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
            np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -3.0]]),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(values, expected, atol=1e-10)

    pred = model(test_x)
    np.testing.assert_allclose(shap_values.base_values[0] + values.sum(axis=(0, 1)), pred[0], atol=1e-10)
