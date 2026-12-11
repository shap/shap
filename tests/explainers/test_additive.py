"""Unit tests for the AdditiveExplainer."""

import numpy as np
import pytest

import shap


def _additive_model(X):
    return 2.0 * X[:, 0] - 3.0 * X[:, 1] + 0.5 * X[:, 2] + 1.5


def test_additive_explainer_additivity():
    """AdditiveExplainer satisfies additivity for first-order additive models."""
    rng = np.random.default_rng(42)
    X_bg = rng.normal(size=(50, 3))
    X_test = rng.normal(size=(10, 3))

    masker = shap.maskers.Independent(X_bg, max_samples=50)
    explainer = shap.AdditiveExplainer(_additive_model, masker, feature_names=["a", "b", "c"])
    explanation = explainer(X_test)

    assert isinstance(explanation, shap.Explanation)
    assert explanation.values.shape == X_test.shape
    np.testing.assert_allclose(
        explanation.values.sum(axis=1) + explanation.base_values,
        _additive_model(X_test),
        atol=1e-10,
    )
    # Main effects should match values for first-order additive models
    np.testing.assert_allclose(explanation.main_effects, explanation.values, atol=1e-10)


def test_additive_explainer_accepts_raw_array_masker():
    """Passing a numpy array as masker automatically wraps it in Independent."""
    rng = np.random.default_rng(0)
    X_bg = rng.normal(size=(20, 3))
    X_test = rng.normal(size=(5, 3))

    explainer = shap.AdditiveExplainer(_additive_model, X_bg)
    explanation = explainer(X_test)

    assert explanation.values.shape == X_test.shape
    np.testing.assert_allclose(
        explanation.values.sum(axis=1) + explanation.base_values,
        _additive_model(X_test),
        atol=1e-10,
    )


def test_additive_explainer_rejects_non_independent_masker():
    """AdditiveExplainer raises AssertionError for unsupported maskers."""
    with pytest.raises(AssertionError, match="only supports the Tabular masker"):
        shap.AdditiveExplainer(_additive_model, shap.maskers.Fixed())


def test_additive_explainer_supports_model_with_masker():
    """supports_model_with_masker returns False for generic callables."""
    assert shap.AdditiveExplainer.supports_model_with_masker(_additive_model, None) is False
