"""This file contains tests for the FixedComposite masker."""

import tempfile

import numpy as np
import pytest

import shap


@pytest.mark.skip(
    reason="fails on travis and I don't know why yet...Ryan might need to take a look since this API will change soon anyway"
)
def test_fixed_composite_masker_call():
    """Test to make sure the FixedComposite masker works when masking everything."""
    AutoTokenizer = pytest.importorskip("transformers").AutoTokenizer

    args = ("This is a test statement for fixed composite masker",)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    masker = shap.maskers.Text(tokenizer)
    mask = np.zeros(masker.shape(*args)[1], dtype=bool)

    fixed_composite_masker = shap.maskers.FixedComposite(masker)

    expected_fixed_composite_masked_output = (
        np.array([""]),
        np.array(["This is a test statement for fixed composite masker"]),
    )
    fixed_composite_masked_output = fixed_composite_masker(mask, *args)

    assert fixed_composite_masked_output == expected_fixed_composite_masked_output


def test_serialization_fixedcomposite_masker():
    """Make sure fixedcomposite serialization works."""
    AutoTokenizer = pytest.importorskip("transformers").AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-cased", use_fast=False)
    underlying_masker = shap.maskers.Text(tokenizer)
    original_masker = shap.maskers.FixedComposite(underlying_masker)

    with tempfile.TemporaryFile() as temp_serialization_file:
        original_masker.save(temp_serialization_file)

        temp_serialization_file.seek(0)

        # deserialize masker
        new_masker = shap.maskers.FixedComposite.load(temp_serialization_file)

    test_text = "I ate a Cannoli"
    test_input_mask = np.array([True, False, True, True, False, True, True, True])

    original_masked_output = original_masker(test_input_mask, test_text)
    new_masked_output = new_masker(test_input_mask, test_text)

    assert original_masked_output == new_masked_output


@pytest.mark.parametrize("background_rows", [1, 3])
@pytest.mark.parametrize("batch_size", [1, 10])
@pytest.mark.parametrize("return_tuple", [False, True])
def test_fixed_composite_permutation_background_rows(background_rows, batch_size, return_tuple):
    """Original inputs stay aligned with masked rows, including invariant-row filtering."""
    background = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])[:background_rows]
    inputs = np.array([[10.0, 20.0], [0.0, 1.0]])
    weights = np.array([2.0, -3.0])

    class ArrayMasker(shap.maskers.Independent):
        def __call__(self, mask, x):
            return super().__call__(mask, x)[0]

    underlying = shap.maskers.Independent(background) if return_tuple else ArrayMasker(background)
    masker = shap.maskers.FixedComposite(underlying)

    def model(masked, original):
        assert masked.shape == original.shape
        return (masked - original) @ weights

    explanation = shap.Explainer(model, masker, algorithm="permutation", seed=0)(
        inputs, max_evals=5, batch_size=batch_size
    )
    expected_values = (inputs - background.mean(axis=0)) * weights
    np.testing.assert_allclose(explanation.values, expected_values)
    np.testing.assert_allclose(explanation.base_values, -expected_values.sum(axis=1))
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1), 0)


@pytest.mark.parametrize("background_rows", [1, 3])
def test_fixed_composite_repeats_original_rows(background_rows):
    """Each masked background row has a matching original input row."""
    background = np.arange(6.0).reshape(3, 2)[:background_rows]
    original = np.array([10.0, 20.0])
    masker = shap.maskers.FixedComposite(shap.maskers.Independent(background))
    masked, unmasked = masker(np.array([False, True]), original)
    np.testing.assert_array_equal(masked[:, 0], background[:, 0])
    np.testing.assert_array_equal(masked[:, 1], original[1])
    np.testing.assert_array_equal(unmasked, np.repeat(original[None, :], background_rows, axis=0))


@pytest.mark.parametrize("batch_size", [1, 10])
@pytest.mark.parametrize("output_width", [1, 3])
def test_output_composite_preserves_per_mask_outputs(batch_size, output_width):
    """Invariant-row filtering preserves auxiliary outputs that are not background-row aligned."""
    background = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    inputs = np.array([[0.0, 1.0]])
    weights = np.array([2.0, -3.0])
    masker = shap.maskers.OutputComposite(
        shap.maskers.Independent(background), lambda x: x.sum() + np.arange(output_width)
    )

    def model(masked, generated):
        assert generated.ndim == 1
        vectors = generated.reshape(-1, output_width)
        np.testing.assert_array_equal(vectors, np.tile(np.arange(1, output_width + 1), (len(vectors), 1)))
        return masked @ weights

    explanation = shap.Explainer(model, masker, algorithm="permutation", seed=0)(
        inputs, max_evals=5, batch_size=batch_size
    )
    np.testing.assert_allclose(explanation.values, (inputs - background.mean(axis=0)) * weights)
    np.testing.assert_allclose(explanation.base_values, background.mean(axis=0) @ weights)
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1), inputs @ weights)


@pytest.mark.parametrize("batch_size", [1, 10])
@pytest.mark.parametrize("output_width", [1, 3])
@pytest.mark.parametrize("wrappers", ["FO", "OF", "FOF", "FFOO"])
def test_nested_composites_preserve_output_rows(batch_size, output_width, wrappers):
    """Nested wrappers distinguish background rows from complete per-mask vectors."""
    background = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    inputs = background[:1]
    weights = np.array([2.0, -3.0])
    masker = shap.maskers.Independent(background)
    kinds = []
    for wrapper in reversed(wrappers):
        if wrapper == "F":
            masker = shap.maskers.FixedComposite(masker)
        else:
            # Exercise tuple-valued generated outputs as well as unequal row counts.
            masker = shap.maskers.OutputComposite(
                masker, lambda x: (x.sum() + np.arange(output_width), np.array([x.sum()]))
            )
        kinds.extend(["original"] if wrapper == "F" else ["vector", "scalar"])

    def model(masked, *auxiliary):
        for kind, value in zip(kinds, auxiliary, strict=True):
            if kind == "original":
                np.testing.assert_array_equal(value, np.tile(inputs, (len(masked), 1)))
            else:
                width = output_width if kind == "vector" else 1
                vectors = value.reshape(-1, width)
                np.testing.assert_array_equal(vectors, np.tile(np.arange(1, width + 1), (len(vectors), 1)))
        return masked @ weights

    explanation = shap.Explainer(model, masker, algorithm="permutation", seed=0)(
        inputs, max_evals=5, batch_size=batch_size
    )
    np.testing.assert_allclose(explanation.values, (inputs - background.mean(axis=0)) * weights)
    np.testing.assert_allclose(explanation.base_values, background.mean(axis=0) @ weights)
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1), inputs @ weights)
