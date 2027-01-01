import warnings

import numpy as np
import pytest

from shap.links import logit


def test_logit_extreme_probabilities_are_finite():
    """GH4045: probabilities of exactly 0 or 1 must not give inf/nan."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(logit(0.0))
        assert np.isfinite(logit(1.0))
        result = logit(np.array([0.0, 0.5, 1.0]))
    assert np.all(np.isfinite(result))
    assert result[1] == 0.0
    # symmetric clipping bounds
    assert result[0] == pytest.approx(-result[2], rel=1e-6)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_logit_extreme_probabilities_are_finite_for_float_dtypes(dtype):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = logit(np.array([0, 1], dtype=dtype))
    assert np.all(np.isfinite(result))


def test_logit_interior_values_unchanged():
    probabilities = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    expected = np.log(probabilities / (1 - probabilities))
    np.testing.assert_allclose(logit(probabilities), expected)
    assert logit(0.5) == 0.0
