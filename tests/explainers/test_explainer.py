"""Tests for Explainer class."""

import numpy as np
import pandas as pd
import pytest
import sklearn

import shap
from shap.explainers._explainer import _aligned_column_order


def test_explainer_to_permutationexplainer():
    """Checks that Explainer maps to PermutationExplainer as expected."""
    X_train, X_test, y_train, _ = sklearn.model_selection.train_test_split(
        *shap.datasets.adult(), test_size=0.1, random_state=0
    )
    lr = sklearn.linear_model.LogisticRegression(solver="liblinear")
    lr.fit(X_train, y_train)

    explainer = shap.Explainer(lr.predict_proba, masker=X_train)
    assert isinstance(explainer, shap.PermutationExplainer)

    # ensures a proper error message is raised if a masker is not provided (GH #3310)
    with pytest.raises(
        ValueError,
        match=r"masker cannot be None",
    ):
        explainer = shap.Explainer(lr.predict_proba)
        _ = explainer(X_test)


def test_wrapping_for_text_to_text_teacher_forcing_model():
    """This tests using the Explainer class to auto wrap a masker in a text to text scenario."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    def f(x):
        pass

    name = "hf-internal-testing/tiny-random-BartForCausalLM"
    tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    model = transformers.AutoModelForCausalLM.from_pretrained(name)
    wrapped_model = shap.models.TeacherForcing(f, similarity_model=model, similarity_tokenizer=tokenizer)
    masker = shap.maskers.Text(tokenizer, mask_token="...")

    explainer = shap.Explainer(wrapped_model, masker, seed=1)

    assert shap.utils.safe_isinstance(explainer.masker, "shap.maskers.OutputComposite")


def test_transformers_label_to_id_mapping_enforces_ints():
    """This tests that when we construct our TransformersPipeline, we enforce that label2id values are ints."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    pipe = transformers.pipeline("text-classification", name)

    # Make the model label2id mapping have str values
    # to test that our TransformersPipeline converts them to int
    pipe.model.config.label2id = {k: str(v) for k, v in pipe.model.config.label2id.items()}

    # Finish constructing the Explainer
    explainer = shap.Explainer(pipe, seed=1)

    # Check that the label2id values are all ints after construction
    assert isinstance(explainer.model, shap.models.TransformersPipeline)
    assert all(isinstance(v, int) for v in explainer.model.label2id.values())


def test_wrapping_for_topk_lm_model():
    """This tests using the Explainer class to auto wrap a masker in a language modelling scenario."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    name = "hf-internal-testing/tiny-random-BartForCausalLM"
    tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    model = transformers.AutoModelForCausalLM.from_pretrained(name)
    wrapped_model = shap.models.TopKLM(model, tokenizer)
    masker = shap.maskers.Text(tokenizer, mask_token="...")

    explainer = shap.Explainer(wrapped_model, masker, seed=1)

    assert shap.utils.safe_isinstance(explainer.masker, "shap.maskers.FixedComposite")


def test_explainer_xgboost():
    """Check the explainer class wraps a TreeExplainer as expected"""
    # train an XGBoost model
    xgboost = pytest.importorskip("xgboost")
    X, y = shap.datasets.california(n_points=500)
    model = xgboost.XGBRegressor().fit(X, y)

    # explain the model's predictions
    explainer = shap.Explainer(model)
    explanation = explainer(X)

    # check the properties of Explanation object
    assert explanation.values.shape == (*X.shape,)  # type: ignore[union-attr]
    assert explanation.base_values.shape == (len(X),)  # type: ignore[union-attr]


def test_explainer_dataframe_column_order():
    """Shuffled input columns must give the same explanation, by feature name."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    y = 2 * X["a"] + X["b"]  # c has no effect
    model = sklearn.linear_model.LinearRegression().fit(X, y)
    explainer = shap.Explainer(model, X)

    row = X.iloc[:1]
    normal = explainer(row)
    shuffled = explainer(row[["c", "a", "b"]])

    assert shuffled.feature_names == normal.feature_names
    np.testing.assert_allclose(shuffled.values, normal.values)
    np.testing.assert_allclose(shuffled.base_values, normal.base_values)


def test_explainer_dataframe_duplicate_column_order():
    """Reordered duplicate labels must not expand the input frame."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "a", "b"])
    y = 2 * X.iloc[:, 0] + X.iloc[:, 1] + X.iloc[:, 2]
    model = sklearn.linear_model.LinearRegression().fit(X.to_numpy(), y)
    explainer = shap.Explainer(model, X)

    row = X.iloc[:1]
    normal = explainer(row)
    shuffled = explainer(row.iloc[:, [2, 0, 1]])

    assert shuffled.feature_names == normal.feature_names
    np.testing.assert_allclose(shuffled.values, normal.values)
    np.testing.assert_allclose(shuffled.base_values, normal.base_values)


def test_explainer_dataframe_numeric_and_missing_column_labels():
    """Numerically equal and missing labels must align without KeyError."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    for background_columns, input_columns in [
        ([0, 1], [1.0, 0.0]),
        ([float("nan"), "b"], ["b", float("nan")]),
        ([None, "b"], ["b", None]),
        ([pd.NA, "b"], ["b", pd.NA]),
        ([pd.NaT, "b"], ["b", pd.NaT]),
        ([("a", 1), ("b", 2)], [("b", 2), ("a", 1)]),
    ]:
        X = pd.DataFrame(rng.normal(size=(100, 2)), columns=background_columns)
        y = 2 * X.iloc[:, 0] + X.iloc[:, 1]
        model = sklearn.linear_model.LinearRegression().fit(X.to_numpy(), y)
        explainer = shap.Explainer(model, X)

        row = X.iloc[:1]
        normal = explainer(row)
        shuffled = explainer(row.iloc[:, [1, 0]].set_axis(input_columns, axis=1))

        np.testing.assert_allclose(shuffled.values, normal.values)
        np.testing.assert_allclose(shuffled.base_values, normal.base_values)


class _StrSub(str):
    pass


class _Unhashable:
    __hash__ = None


_U = _Unhashable()


@pytest.mark.parametrize(
    "inp, bg, expected",
    [
        ([1, 0], [False, True], None),
        ([True, False], [0, 1], None),
        ([np.int64(1), np.int64(0)], [np.False_, np.True_], None),
        ([1.0, 0.0], [False, True], None),
        ([True, False], [False, True], [1, 0]),
        ([np.True_, np.False_], [False, True], [1, 0]),
        ([1.0, 0.0], [0, 1], [1, 0]),
        ([0, False], [False, 0], [1, 0]),
        ([True, 1, True], [1, True, True], [1, 0, 2]),
        (["b", _StrSub("a")], ["a", "b"], [1, 0]),
        ([_U, "a"], ["a", _U], [1, 0]),
        ([np.nan, None, pd.NA, pd.NaT], [pd.NaT, pd.NA, None, np.nan], [3, 2, 1, 0]),
        ([None], [np.nan], None),
    ],
)
def test_aligned_column_order_label_types(inp, bg, expected):
    assert _aligned_column_order(inp, bg) == expected
