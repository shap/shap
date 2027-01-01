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


def test_logit_clip_policy_is_dtype_independent():
    """Near-boundary float32 predictions must clip identically to float64.

    MaskedModel applies the link to raw model outputs on the linearized
    path but to float64-promoted outputs on the non-linearized path, so a
    dtype-dependent clip bound (e.g. float32 eps for 1e-9, giving about
    -15.94 instead of -20.72) would break additivity against
    ``logit(model(x))`` for an unmasked sample.
    """
    probabilities32 = np.array([1e-9, 1e-7, 0.5, 1 - 1e-7], dtype=np.float32)
    np.testing.assert_array_equal(logit(probabilities32), logit(probabilities32.astype(np.float64)))
    # 1e-9 is above the fixed 1e-10 clip bound, so it is not clipped away
    assert logit(probabilities32)[0] == pytest.approx(np.log(1e-9), rel=1e-6)
