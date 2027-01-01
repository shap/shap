"""Tests for Explainer class."""

import numpy as np
import pytest
import sklearn

import shap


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


@pytest.mark.parametrize("main_effects", [False, True])
def test_main_effects_argument_is_respected(main_effects):
    """The main_effects flag should reach every row, and the results should be returned (GH #5366)."""
    rs = np.random.RandomState(0)
    background = rs.randn(1, 5)
    X = rs.randn(3, 5)
    w = rs.randn(5)
    n_model_rows = 0

    def model(x):
        nonlocal n_model_rows
        n_model_rows += len(x)
        return x @ w

    explainer = shap.PermutationExplainer(model, background, seed=0)
    explainer(X[:1], max_evals=11, main_effects=main_effects, silent=True)
    rows_for_one_sample = n_model_rows

    n_model_rows = 0
    explanation = explainer(X, max_evals=11, main_effects=main_effects, silent=True)
    assert isinstance(explanation, shap.Explanation)
    assert n_model_rows == len(X) * rows_for_one_sample

    if main_effects:
        assert np.allclose(explanation.main_effects, w * (X - background))
    else:
        assert explanation.main_effects is None


@pytest.mark.parametrize("explainer_class", [shap.PermutationExplainer, shap.ExactExplainer])
@pytest.mark.parametrize("background_first", [False, True])
def test_main_effects_with_a_row_equal_to_the_background(explainer_class, background_first):
    """A row where nothing varies has zero main effects, also when batched with other rows."""
    rs = np.random.RandomState(0)
    background = rs.randn(1, 5)
    w = rs.randn(5)
    rows = [background[0], background[0] + 1]
    X = np.array(rows if background_first else rows[::-1])

    explainer = explainer_class(lambda x: x @ w, background)
    explanation = explainer(X, main_effects=True, silent=True)
    assert isinstance(explanation.main_effects, np.ndarray)
    assert np.allclose(explanation.main_effects, w * (X - background))


@pytest.mark.parametrize("main_effects", [False, True])
def test_additive_explainer_main_effects_flag(main_effects):
    """The Additive explainer returns main effects only when they are asked for."""
    rs = np.random.RandomState(0)
    background = rs.randn(20, 3)
    X = rs.randn(4, 3)
    w = rs.randn(3)

    explainer = shap.explainers.Additive(lambda x: x @ w, shap.maskers.Independent(background))
    explanation = explainer(X, main_effects=main_effects)

    if main_effects:
        assert np.allclose(explanation.main_effects, explanation.values)
    else:
        assert explanation.main_effects is None
