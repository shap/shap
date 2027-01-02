"""This file contains tests for the `shap._explanation` module."""

from textwrap import dedent

import numpy as np
import pandas as pd
import pytest
from pytest import param
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier

import shap
from shap._explanation import OpHistoryItem


def test_explanation_repr():
    exp = shap.Explanation(values=np.arange(5))
    assert (
        exp.__repr__()
        == dedent(
            """
            .values =
            array([0, 1, 2, 3, 4])
            """
        ).strip()
    )

    exp = shap.Explanation(values=np.arange(5), base_values=0.5, data=np.ones(5))
    assert (
        exp.__repr__()
        == dedent(
            """
            .values =
            array([0, 1, 2, 3, 4])

            .base_values =
            0.5

            .data =
            array([1., 1., 1., 1., 1.])
            """
        ).strip()
    )


def test_explanation_hstack(random_seed):
    """Checks that `hstack` works as expected with two valid Explanation objects.
    And that it returns an Explanation object.
    """
    # generate 2 Explanation objects for stacking
    rs = np.random.RandomState(random_seed)
    base_vals = np.ones(20) * 0.123
    exp1 = shap.Explanation(
        values=rs.randn(20, 7),
        base_values=base_vals,
    )
    exp2 = shap.Explanation(
        values=rs.randn(20, 5),
        base_values=base_vals,
    )
    new_exp = exp1.hstack(exp2)

    assert isinstance(new_exp, shap.Explanation)
    assert new_exp.values.shape == (20, 12)


def test_explanation_hstack_errors(random_seed):
    """Checks that `hstack` throws errors on invalid input."""
    # generate 2 Explanation objects for stacking
    rs = np.random.RandomState(random_seed)
    base_vals = np.ones(20) * 0.123
    base_exp = shap.Explanation(
        values=rs.randn(20, 5),
        base_values=base_vals,
    )

    with pytest.raises(
        AssertionError,
        match="Can't hstack explanations with different numbers of rows",
    ):
        exp2 = shap.Explanation(
            values=rs.randn(7, 5),
            base_values=np.ones(7),
        )
        _ = base_exp.hstack(exp2)

    with pytest.raises(
        ValueError,
        match="Can't hstack explanations with different base values",
    ):
        exp2 = shap.Explanation(
            values=rs.randn(20, 5),
            base_values=np.ones(20) * 0.987,
        )
        _ = base_exp.hstack(exp2)


@pytest.mark.parametrize("N", [4, 5, 6])
def test_feature_names_slicing_for_square_arrays(random_seed, N):
    """Checks that feature names in Explanations are properly sliced with "square"
    arrays (N==k).

    For 2D arrays, there is an ambiguity in how to assign the feature names to the
    slicer index. E.g. if feature_names is a list of 5 elements, and the shap_values is
    a (5,5) array, it's ambiguous whether the axis=0 or axis=1 refers to the "feature
    columns".

    This test ensures that we give higher priority to axis=1 for the feature_names for
    square arrays. Since most of the time, the 2D shap values arrays are assembled as
    (# samples, # features).

    cf. GH #2722, GH #2699.
    """
    rs = np.random.RandomState(random_seed)
    featnames = list("abcde")

    exp = shap.Explanation(
        # an array of this shape typically arises as the shap values of N samples, k=5 features
        values=rs.rand(N, 5),
        feature_names=featnames,
        output_names=featnames,
    )
    first_sample = exp[0]
    # exp[0] used to return "a" incorrectly when N=5 here, instead of ["a","b","c","d","e"]
    assert first_sample.feature_names == first_sample.output_names == featnames
    column_e = exp[..., "e"]
    assert column_e.feature_names == "e"


def test_slicing_by_output_name_with_per_instance_output_names_keeps_feature_names():
    """Slicing by a string output name with 2D output_names keeps the feature names (GH #4982)."""
    rs = np.random.RandomState(0)
    exp = shap.Explanation(
        values=rs.randn(3, 4, 2),
        base_values=rs.randn(3, 2),
        data=rs.randn(3, 4),
        feature_names=["a", "b", "c", "d"],
        output_names=np.array([["x", "y"]] * 3),
    )
    for sliced in (exp[:, :, "y"], exp[..., "y"]):
        assert sliced.shape == (3, 4)
        assert sliced.feature_names == ["a", "b", "c", "d"]
        np.testing.assert_array_equal(sliced.values, exp.values[:, :, 1])
        np.testing.assert_array_equal(sliced.base_values, exp.base_values[:, 1])
        np.testing.assert_array_equal(sliced.data, exp.data)


def test_slicing_by_output_name_that_some_instances_do_not_have():
    """The selected rows and the instance index both refer to the original instances."""
    values = np.arange(24.0).reshape(3, 4, 2)
    names = [[f"{c}{i}" for c in "abcd"] for i in range(3)]
    exp = shap.Explanation(
        values=values,
        base_values=np.arange(6.0).reshape(3, 2),
        data=np.arange(12.0).reshape(3, 4),
        display_data=np.arange(12.0).reshape(3, 4) + 100,
        feature_names=names,
        output_names=np.array([["a", "b"], ["x", "y"], ["y", "x"]]),
        lower_bounds=values - 1,
        upper_bounds=values + 1,
    )
    expected = np.array([values[1, :, 1], values[2, :, 0]])

    sliced = exp[..., "y"]
    np.testing.assert_array_equal(sliced.values, expected)
    np.testing.assert_array_equal(sliced.lower_bounds, expected - 1)
    np.testing.assert_array_equal(sliced.upper_bounds, expected + 1)
    np.testing.assert_array_equal(sliced.data, exp.data[1:])
    np.testing.assert_array_equal(sliced.display_data, exp.display_data[1:])
    np.testing.assert_array_equal(sliced.feature_names, names[1:])

    np.testing.assert_array_equal(exp[1, :, "y"].values, expected[0])
    np.testing.assert_array_equal(exp[1, :, "y"].data, exp.data[1])
    np.testing.assert_array_equal(exp[:2, :, "y"].values, expected[:1])
    with pytest.raises(IndexError, match="no output named 'y'"):
        exp[0, :, "y"]


def test_slicing_by_output_name_with_scalar_base_values_and_instance_names():
    """A scalar base value is kept, and an instance name still selects its instance."""
    values = np.arange(24.0).reshape(3, 4, 2)
    exp = shap.Explanation(
        values=values,
        base_values=0.5,
        feature_names=list("abcd"),
        instance_names=["r0", "r1", "r2"],
        output_names=np.array([["a", "b"], ["x", "y"], ["y", "x"]]),
    )
    sliced = exp[..., "y"]
    np.testing.assert_array_equal(sliced.values, [values[1, :, 1], values[2, :, 0]])
    assert sliced.base_values == 0.5
    np.testing.assert_array_equal(exp["r2", :, "y"].values, values[2, :, 0])
    with pytest.raises(IndexError, match="no output named 'y'"):
        exp["r0", :, "y"]


def test_slicing_by_output_name_with_dataframe_data_and_clustering_per_instance():
    """Data frames and clusterings with an instance axis are cut to the matching instances."""
    values = np.arange(24.0).reshape(3, 4, 2)
    clustering = np.arange(36.0).reshape(3, 3, 4)
    data = pd.DataFrame(np.arange(12.0).reshape(3, 4), columns=list("abcd"))
    exp = shap.Explanation(
        values=values,
        data=data,
        feature_names=list("abcd"),
        output_names=np.array([["a", "b"], ["x", "y"], ["y", "x"]]),
        clustering=clustering,
    )
    sliced = exp[..., "y"]
    np.testing.assert_array_equal(sliced.values, [values[1, :, 1], values[2, :, 0]])
    np.testing.assert_array_equal(sliced.data, data.to_numpy()[1:])
    np.testing.assert_array_equal(sliced.clustering, clustering[1:])
    assert sliced.base_values is None


def test_subtracting_an_explanation_from_a_number_subtracts_in_that_order():
    """``x - exp`` computes x minus the explanation, not exp minus x."""
    exp = shap.Explanation(
        values=np.array([[1.0, 2.0], [3.0, 4.0]]),
        base_values=np.array([0.5, 1.5]),
        data=np.array([[10.0, 20.0], [30.0, 40.0]]),
    )
    result = 10 - exp
    np.testing.assert_array_equal(result.values, [[9.0, 8.0], [7.0, 6.0]])
    np.testing.assert_array_equal(result.base_values, [9.5, 8.5])
    np.testing.assert_array_equal(result.data, [[0.0, -10.0], [-20.0, -30.0]])
    np.testing.assert_array_equal((exp - 10).values, -result.values)
    assert result.op_history[-1].name == "__rsub__"


def test_populating_op_history():
    """Tests whether the Explanation.op_history attribute is populated properly after operations have been applied."""
    values = np.arange(-18, 17).reshape(7, 5)

    # apply some operations
    exp = shap.Explanation(values=values).abs.sample(5, random_state=0).flip[..., :3].mean(axis=0)
    exp += 2
    expected_op_names = [
        "abs",
        "sample",
        "flip",
        "__getitem__",
        "mean",
        "__add__",
    ]

    op_history = exp.op_history
    # sanity check for op_history
    assert len(op_history) == 6
    assert all(isinstance(op, OpHistoryItem) for op in op_history)
    assert [op.name for op in op_history] == expected_op_names

    # check that operations have been applied and produce the correct output
    assert np.allclose(exp.values, [10.8, 11.0, 11.6])


@pytest.mark.parametrize(
    "inp",
    [
        param(None, id="None"),
        param([1, 2, 3], id="list[int]"),
        param({"a": 10}, id="dict[int]"),
    ],
)
def test_cohorts_invalid_input(inp):
    with pytest.raises(TypeError):
        _ = shap.Cohorts(test_grp=inp)

    with pytest.raises(TypeError):
        ch = shap.Cohorts()
        ch.cohorts = inp


def test_cohorts_magic_methods(random_seed):
    rs = np.random.RandomState(random_seed)
    e_size = (1_000, 5)
    exp = shap.Explanation(
        values=rs.uniform(low=-1, high=1, size=e_size),
        data=rs.normal(loc=1, scale=3, size=e_size),
        feature_names=list("abcde"),
    )

    exp_neg = exp[exp[:, "a"].data < 0]
    exp_pos = exp[exp[:, "a"].data >= 0]
    ch = shap.Cohorts(col_a_neg=exp_neg, col_a_pos=exp_pos)

    # normal attribute access AND method access -> should be dispatched to Explanation objects
    new_ch = ch.abs.mean(axis=0)
    assert isinstance(new_ch, shap.Cohorts)
    assert np.allclose(
        new_ch.cohorts["col_a_neg"].values,
        exp_neg.abs.mean(axis=0).values,
    )
    assert np.allclose(
        new_ch.cohorts["col_a_pos"].values,
        exp_pos.abs.mean(axis=0).values,
    )

    # getitem access -> should be dispatched to Explanation objects
    new_ch = ch[..., "a"]
    assert isinstance(new_ch, shap.Cohorts)
    assert np.allclose(
        new_ch.cohorts["col_a_neg"].values,
        exp_neg[..., "a"].values,
    )
    assert np.allclose(
        new_ch.cohorts["col_a_pos"].values,
        exp_pos[..., "a"].values,
    )


def test_cohorts_magic_methods_errors():
    """We don't support dispatching __call__ to the Explanation objects in Cohorts.
    The only valid use case for cohorts.__call__() is for invoking Explanation methods (see above test).
    """
    ch = shap.Cohorts()
    with pytest.raises(ValueError, match=r"No methods"):
        ch(axis=0)


def test_cohorts_multi_class():
    # Load dataset
    data = load_wine()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    Y = data.target
    model = RandomForestClassifier(random_state=42)
    model.fit(X, Y)

    explainer = shap.TreeExplainer(model)

    shap_values = explainer(X[:100])

    with pytest.raises(ValueError, match="Cohorts cannot be calculated on multiple outputs at once."):
        shap_values.cohorts(2)

    cohorts = shap_values[..., 0].cohorts(2)
    isinstance(cohorts, shap.Cohorts)


def test_cohorts_generation_with_one_feature():
    exp = shap.Explanation(
        values=np.random.uniform(low=-1, high=1, size=(500, 1)),
        data=np.random.normal(loc=1, scale=3, size=(500, 1)),
        feature_names=list("a"),
    )
    cohorts = exp.cohorts(3)
    assert isinstance(cohorts, shap.Cohorts)
    assert len(cohorts.cohorts) == 3


def test_explanation_slices_pandas_data():
    """Indexing must slice DataFrame data the same way as the values (GH #5330)."""
    df = pd.DataFrame({"a": [10, 20, 30], "b": [1, 2, 3]})
    exp = shap.Explanation(
        values=np.arange(6.0).reshape(3, 2),
        base_values=np.zeros(3),
        data=df,
        feature_names=list(df.columns),
    )

    row = exp[2]
    assert isinstance(row.data, pd.Series)
    pd.testing.assert_series_equal(row.data, df.iloc[2])
    pd.testing.assert_series_equal(exp[np.int64(2)].data, df.iloc[2])

    pd.testing.assert_frame_equal(exp[1:3].data, df.iloc[1:3])
    pd.testing.assert_frame_equal(exp[[0, 2]].data, df.iloc[[0, 2]])

    pd.testing.assert_series_equal(exp[:, 0].data, df["a"])
    pd.testing.assert_series_equal(exp[:, "b"].data, df["b"])
    assert exp[2, 1].data == 3
