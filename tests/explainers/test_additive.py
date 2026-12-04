import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

import shap

glassbox = pytest.importorskip("interpret.glassbox")


@pytest.fixture(scope="module")
def classification_data():
    return make_classification(n_samples=100, n_features=4, random_state=0)


@pytest.fixture(scope="module")
def regression_data():
    return make_regression(n_samples=100, n_features=4, random_state=0)


@pytest.mark.parametrize(
    ("interactions", "expected"),
    [("3x", shap.explainers.ExactExplainer), (0, shap.explainers.AdditiveExplainer)],
)
def test_explainer_on_ebm_classifier(classification_data, interactions, expected):
    """shap.Explainer works on EBMs with and without interaction terms (GH #4942)."""
    X, y = classification_data
    model = glassbox.ExplainableBoostingClassifier(interactions=interactions, outer_bags=1, random_state=0)
    model.fit(X, y)

    explainer = shap.Explainer(model, X)
    sv = explainer(X[:5])

    assert isinstance(explainer, expected)
    assert sv.values.shape == (5, 4)
    np.testing.assert_allclose(sv.values.sum(1) + sv.base_values, model.decision_function(X[:5]), atol=1e-6)


@pytest.mark.parametrize(
    ("interactions", "expected"),
    [("3x", shap.explainers.ExactExplainer), (0, shap.explainers.AdditiveExplainer)],
)
def test_explainer_on_ebm_regressor(regression_data, interactions, expected):
    X, y = regression_data
    model = glassbox.ExplainableBoostingRegressor(interactions=interactions, outer_bags=1, random_state=0)
    model.fit(X, y)

    explainer = shap.Explainer(model, X)
    sv = explainer(X[:5])

    assert isinstance(explainer, expected)
    assert sv.values.shape == (5, 4)
    np.testing.assert_allclose(sv.values.sum(1) + sv.base_values, model.predict(X[:5]), atol=1e-6)


def test_supports_model_with_masker_does_not_raise_on_interactions(classification_data):
    X, y = classification_data
    model = glassbox.ExplainableBoostingClassifier(interactions=2, outer_bags=1, random_state=0).fit(X, y)

    assert shap.explainers.AdditiveExplainer.supports_model_with_masker(model, None) is False


def test_explicit_algorithm_on_ebm(classification_data):
    X, y = classification_data
    model = glassbox.ExplainableBoostingClassifier(interactions=2, outer_bags=1, random_state=0).fit(X, y)

    explainer = shap.Explainer(model, X, algorithm="permutation")

    assert isinstance(explainer, shap.explainers.PermutationExplainer)
    assert explainer(X[:2]).values.shape == (2, 4)


def test_explicit_additive_rejects_non_additive_ebms(classification_data, regression_data):
    X, y = classification_data
    with_interactions = glassbox.ExplainableBoostingClassifier(interactions=2, outer_bags=1, random_state=0).fit(X, y)
    Xr, yr = regression_data
    log_link = glassbox.ExplainableBoostingRegressor(interactions=0, objective="rmse_log", outer_bags=1, random_state=0)
    log_link.fit(Xr, np.abs(yr) + 1)

    for model, data in [(with_interactions, X), (log_link, Xr)]:
        with pytest.raises(ValueError, match="interaction terms or a non-identity link"):
            shap.Explainer(model, data, algorithm="additive")


def test_explicit_additive_on_additive_ebm(regression_data):
    X, y = regression_data
    model = glassbox.ExplainableBoostingRegressor(interactions=0, outer_bags=1, random_state=0).fit(X, y)

    explainer = shap.Explainer(model, X, algorithm="additive")
    sv = explainer(X[:5])

    assert isinstance(explainer, shap.explainers.AdditiveExplainer)
    np.testing.assert_allclose(sv.values.sum(1) + sv.base_values, model.predict(X[:5]), rtol=1e-6)


def test_explainer_on_log_link_ebm_regressor(regression_data):
    """predict() isn't additive for objective="rmse_log", so the additive fast path must not be used."""
    X, y = regression_data
    model = glassbox.ExplainableBoostingRegressor(interactions=0, objective="rmse_log", outer_bags=1, random_state=0)
    model.fit(X, np.abs(y) + 1)

    explainer = shap.Explainer(model, X)
    sv = explainer(X[:5])

    assert not isinstance(explainer, shap.explainers.AdditiveExplainer)
    np.testing.assert_allclose(sv.values.sum(1) + sv.base_values, model.predict(X[:5]), rtol=1e-6)


def test_explainer_on_ebm_with_partition_masker(classification_data):
    X, y = classification_data
    model = glassbox.ExplainableBoostingClassifier(interactions=0, outer_bags=1, random_state=0).fit(X, y)

    explainer = shap.Explainer(model, shap.maskers.Partition(X))

    assert not isinstance(explainer, shap.explainers.AdditiveExplainer)
    assert explainer(X[:2]).values.shape == (2, 4)
