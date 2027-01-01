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
    exactly 0 or 1 produce finite log-odds instead of ``inf``/``nan`` SHAP values.
    """
    # Promote to float64 before clipping so the same fixed epsilon applies
    # regardless of the input dtype. MaskedModel applies the link to raw
    # model outputs on the linearized path but to float64-promoted outputs
    # on the non-linearized path; a dtype-dependent clip bound would make
    # the two paths disagree for near-boundary float32/float16 predictions
    # (e.g. 1e-9), breaking additivity against logit(model(x)).
    eps = 1e-10
    clipped = np.clip(np.asanyarray(x, dtype=np.float64), eps, 1 - eps)
    result = np.log(clipped / (1 - clipped))
    if np.ndim(x) == 0:
        return float(result)
    return result


def _logit_inverse(x: npt.NDArray[Any] | float) -> npt.NDArray[Any] | float:
    return expit(x)


logit.inverse = _logit_inverse  # type: ignore[attr-defined]
