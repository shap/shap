import numpy as np
import pytest

import shap
from shap.utils._exceptions import InvalidMaskerError


class BackgroundMasker(shap.maskers.Masker):
    """Minimal custom masker implementing the public multi-input protocol."""

    def __init__(self, data):
        self.data = data
        self.shape = data.shape

    def __call__(self, mask, x):
        return (np.where(mask, x, self.data),)

    def mask_shapes(self, x):
        return [x.shape]


@pytest.mark.parametrize("background_rows", [(1, 3), (3, 1), (3, 3), (1, 1)])
def test_composite_broadcast_rows_in_permutation_explainer(background_rows):
    backgrounds = [np.arange(rows * 2).reshape(rows, 2) for rows in background_rows]
    masker = shap.maskers.Composite(*(BackgroundMasker(data) for data in backgrounds))
    x = np.array([[10.0, 20.0]])
    y = np.array([[30.0, 40.0]])

    def model(a, b):
        return np.asarray(a).sum(axis=1) + 2 * np.asarray(b).sum(axis=1)

    # The shape must agree with the already-supported broadcast in masking.
    masked_inputs = masker(np.zeros(4, dtype=bool), x[0], y[0])
    rows = max(background_rows)
    assert [np.shape(value) for value in masked_inputs] == [(rows, 2), (rows, 2)]

    explainer = shap.Explainer(
        model,
        masker,
        algorithm="permutation",
        feature_names=[["a", "b"], ["c", "d"]],
        seed=0,
    )
    results = explainer(x, y, max_evals=9)
    assert masker.shape(x[0], y[0]) == (rows, 4)
    expected_base = backgrounds[0].mean(axis=0).sum() + 2 * backgrounds[1].mean(axis=0).sum()
    np.testing.assert_allclose(results[0].values, x - backgrounds[0].mean(axis=0))
    np.testing.assert_allclose(results[1].values, 2 * (y - backgrounds[1].mean(axis=0)))
    for result in results:
        np.testing.assert_allclose(result.base_values, expected_base)
    np.testing.assert_allclose(
        results[0].values.sum(axis=1) + results[1].values.sum(axis=1) + results[0].base_values,
        model(x, y),
    )


@pytest.mark.parametrize("fixed_first", [True, False])
def test_composite_shape_with_fixed_input(fixed_first):
    background = shap.maskers.Independent(np.zeros((3, 2)))
    maskers = [shap.maskers.Fixed(), background] if fixed_first else [background, shap.maskers.Fixed()]
    args = ("fixed", np.ones(2)) if fixed_first else (np.ones(2), "fixed")
    assert shap.maskers.Composite(*maskers).shape(*args) == (3, 2)


def test_composite_rejects_incompatible_background_rows():
    masker = shap.maskers.Composite(
        shap.maskers.Independent(np.zeros((3, 2))),
        shap.maskers.Independent(np.zeros((5, 2))),
    )
    args = (np.ones(2), np.ones(2))
    with pytest.raises(InvalidMaskerError, match="compatible number of background rows"):
        masker(np.ones(4, dtype=bool), *args)
    with pytest.raises((AssertionError, InvalidMaskerError)):
        masker.shape(*args)
