"""Tests for shap.utils._exceptions."""

import pytest

from shap.utils import _exceptions


@pytest.mark.parametrize(
    "name, base",
    [
        ("DimensionError", Exception),
        ("InvalidAction", Exception),
        ("ConvergenceError", Exception),
        ("ExplainerError", Exception),
        ("InvalidMaskerError", ValueError),
        ("InvalidAlgorithmError", ValueError),
        ("InvalidFeaturePerturbationError", ValueError),
        ("InvalidModelError", ValueError),
        ("InvalidClusteringError", ValueError),
        ("InvalidStyleOptionError", ValueError),
    ],
)
def test_exception_base_class(name, base):
    """User code relies on these bases, for example ``except ValueError``."""
    assert getattr(_exceptions, name).__bases__ == (base,)
