from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import expit


def identity(x: npt.NDArray[Any] | float) -> npt.NDArray[Any] | float:
    """A no-op link function."""
    return x


def _identity_inverse(x: npt.NDArray[Any] | float) -> npt.NDArray[Any] | float:
    return x


identity.inverse = _identity_inverse  # type: ignore[attr-defined]


def logit(x: npt.NDArray[Any] | float) -> npt.NDArray[Any] | float:
    """A logit link function useful for going from probability units to log-odds units.

    Probabilities are clipped away from 0 and 1 so that models outputting
    exactly 0 or 1 (or values indistinguishable from them in the input
    dtype) produce finite log-odds instead of ``inf``/``nan`` SHAP values.
    """
    values = np.asanyarray(x)
    # 1 - 1e-10 is not representable in float32/float16, so the clip bound
    # must also respect the input dtype's machine epsilon.
    eps = 1e-10
    if np.issubdtype(values.dtype, np.floating):
        eps = max(eps, float(np.finfo(values.dtype).eps))
    clipped = np.clip(values, eps, 1 - eps)
    result = np.log(clipped / (1 - clipped))
    if np.ndim(x) == 0:
        return float(result)
    return result


def _logit_inverse(x: npt.NDArray[Any] | float) -> npt.NDArray[Any] | float:
    return expit(x)


logit.inverse = _logit_inverse  # type: ignore[attr-defined]
