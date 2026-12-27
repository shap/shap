"""This file contains tests for coalition explainer."""

import numpy as np
import pandas as pd
import pytest
from conftest import compare_numpy_outputs_against_baseline

import shap
from shap.explainers._coalition import create_partition_hierarchy

from . import common


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_coalition_single_output():
    coalition_tree = {
        "Demographics": ["Sex", "Age", "Race", "Marital Status", "Education-Num"],
        "Work": ["Occupation", "Workclass", "Hours per week"],
        "Finance": ["Capital Gain", "Capital Loss"],
        "Residence": ["Country"],
    }
    model, data = common.basic_xgboost_scenario(100)
    X, _ = shap.datasets.adult()
    features = X.columns.tolist()
    masker = shap.maskers.Partition(data)
    masker.feature_names = features
    return common.test_additivity(
        shap.explainers.CoalitionExplainer, model.predict, masker, data, partition_tree=coalition_tree
    )


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_coalition_multiple_output():
    coalition_tree = {
        "Demographics": ["Sex", "Age", "Race", "Marital Status", "Education-Num"],
        "Work": ["Occupation", "Workclass", "Hours per week"],
        "Finance": ["Capital Gain", "Capital Loss"],
        "Residence": ["Country"],
    }
    model, data = common.basic_xgboost_scenario(100)
    X, _ = shap.datasets.adult()
    features = X.columns.tolist()
    masker = shap.maskers.Partition(data)
    masker.feature_names = features
    return common.test_additivity(
        shap.explainers.CoalitionExplainer, model.predict_proba, masker, data, partition_tree=coalition_tree
    )


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_coalition_exact_match():
    model, data = common.basic_xgboost_scenario(50)
    X, _ = shap.datasets.adult()
    features = X.columns.tolist()
    data = pd.DataFrame(data, columns=features)
    exact_explainer = shap.explainers.ExactExplainer(model.predict, data)
    shap_values = exact_explainer(data)

    flat_hierarchy = {}
    for name in features:
        flat_hierarchy[name] = name

    partition_masker = shap.maskers.Partition(data)
    partition_masker.feature_names = features
    partition_explainer_f = shap.CoalitionExplainer(model.predict, partition_masker, partition_tree=flat_hierarchy)
    flat_winter_values = partition_explainer_f(data)
    assert np.allclose(shap_values.values, flat_winter_values.values)
    return shap_values


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_coalition_partition_match():
    model, data = common.basic_xgboost_scenario(50)
    X, _ = shap.datasets.adult()
    features = X.columns.tolist()
    data = pd.DataFrame(data, columns=features)
    partition_tree = shap.utils.partition_tree(data)
    partition_masker = shap.maskers.Partition(data, clustering=partition_tree)
    partition_masker.feature_names = features
    partition_explainer = shap.explainers.PartitionExplainer(model.predict, partition_masker)
    binary_values = partition_explainer(data)

    hierarchy_binary = create_partition_hierarchy(partition_tree, features)

    coalition_masker = shap.maskers.Partition(data)
    partition_explainer_b = shap.CoalitionExplainer(model.predict, coalition_masker, partition_tree=hierarchy_binary)  # type: ignore[arg-type]
    binary_winter_values = partition_explainer_b(data)

    assert np.allclose(binary_values.values, binary_winter_values.values)  # type: ignore[union-attr]
    return binary_values


@pytest.mark.parametrize("multi_output", [False, True], ids=["single output", "multi output"])
@pytest.mark.parametrize("as_numpy", [False, True], ids=["pandas", "numpy"])
@pytest.mark.parametrize(
    "tree, unique_names_tree",
    [
        pytest.param(
            {"2023": {"Q1": ["a"], "Q2": ["b"]}, "2024": {"Q1": ["c"], "Q2": ["d"]}},
            {"2023": {"2023Q1": ["a"], "2023Q2": ["b"]}, "2024": {"2024Q1": ["c"], "2024Q2": ["d"]}},
            id="same subgroup names in two groups",
        ),
        pytest.param(
            {"a": ["a", "b"], "c": ["c", "d"]},
            {"group1": ["a", "b"], "group2": ["c", "d"]},
            id="group named like a feature",
        ),
    ],
)
def test_coalition_group_names_do_not_change_values(tree, unique_names_tree, as_numpy, multi_output):
    """Group names are only labels, so repeating one must not change the SHAP values."""

    def model(x):
        x = np.asarray(x)
        y = x[:, 0] * x[:, 1] + 2 * x[:, 2] + x[:, 3] * x[:, 0] + x[:, 1] * x[:, 2] * x[:, 3]
        return np.stack([y, y**2], axis=1) if multi_output else y

    df = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 4)), columns=["a", "b", "c", "d"])
    X = df.to_numpy() if as_numpy else df
    masker = shap.maskers.Partition(X)
    if as_numpy:
        masker.feature_names = list(df.columns)

    explanation = shap.CoalitionExplainer(model, masker, partition_tree=tree)(X[:5])
    expected = shap.CoalitionExplainer(model, masker, partition_tree=unique_names_tree)(X[:5])

    np.testing.assert_allclose(explanation.values, expected.values)
    np.testing.assert_allclose(explanation.values.sum(1) + explanation.base_values, model(X[:5]))
