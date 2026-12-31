from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from .. import Cohorts, Explanation
from ..utils._exceptions import DimensionError
from . import colors
from ._labels import labels


def _extract_cohort_values(
    item: Explanation | npt.NDArray[np.floating[Any]],
) -> tuple[npt.NDArray[np.floating[Any]], list[str] | None]:
    """Extract a 2D SHAP value matrix and optional feature names from a cohort item."""
    if isinstance(item, Explanation):
        values = np.asarray(item.values, dtype=float)
        raw_names = item.feature_names
        feature_names: list[str] | None = None
        if raw_names is not None:
            feature_names = [str(name) for name in raw_names]
    elif isinstance(item, np.ndarray):
        values = np.asarray(item, dtype=float)
        feature_names = None
    else:
        raise TypeError(f"Expected a shap.Explanation or numpy.ndarray for cohort values, got {type(item).__name__}.")

    if values.ndim != 2:
        raise DimensionError(
            f"Cohort SHAP values must be a 2D array (# samples x # features), got shape {values.shape}."
        )
    if values.shape[0] == 0:
        raise ValueError("Each cohort must contain at least one sample.")
    if values.shape[1] == 0:
        raise ValueError("Each cohort must contain at least one feature.")

    return values, feature_names


def _resolve_two_cohorts(
    cohorts: Explanation
    | Cohorts
    | Mapping[str, Explanation | npt.NDArray[np.floating[Any]]]
    | npt.NDArray[np.floating[Any]],
    comparison: Explanation | npt.NDArray[np.floating[Any]] | None,
) -> tuple[
    str,
    npt.NDArray[np.floating[Any]],
    str,
    npt.NDArray[np.floating[Any]],
    list[str] | None,
]:
    """Normalize input formats into (ref_name, ref_vals, comp_name, comp_vals, feature_names)."""
    ref_item: Explanation | npt.NDArray[np.floating[Any]]
    comp_item: Explanation | npt.NDArray[np.floating[Any]]

    if isinstance(cohorts, Cohorts):
        if comparison is not None:
            raise ValueError("Do not pass 'comparison' when 'cohorts' is a shap.Cohorts object.")
        cohort_items = list(cohorts.cohorts.items())
        if len(cohort_items) != 2:
            raise ValueError(f"cohort_difference requires exactly 2 cohorts, got {len(cohort_items)}.")
        (ref_name, ref_item), (comp_name, comp_item) = cohort_items
    elif isinstance(cohorts, Mapping):
        if comparison is not None:
            raise ValueError("Do not pass 'comparison' when 'cohorts' is a dictionary.")
        mapping_items = list(cohorts.items())
        if len(mapping_items) != 2:
            raise ValueError(f"cohort_difference requires exactly 2 cohorts, got {len(mapping_items)}.")
        (ref_name, ref_item), (comp_name, comp_item) = mapping_items
        ref_name = str(ref_name)
        comp_name = str(comp_name)
    elif isinstance(cohorts, (Explanation, np.ndarray)):
        if comparison is None:
            raise ValueError(
                "A 'comparison' cohort must be provided when passing an Explanation or numpy.ndarray as the first argument."
            )
        ref_name = "Reference"
        comp_name = "Comparison"
        ref_item = cohorts
        comp_item = comparison
    else:
        raise TypeError(
            "cohorts must be a shap.Cohorts, a dict of 2 cohorts, or a shap.Explanation / numpy.ndarray "
            f"(with comparison), got {type(cohorts).__name__}."
        )

    ref_vals, ref_names = _extract_cohort_values(ref_item)
    comp_vals, comp_names = _extract_cohort_values(comp_item)

    if ref_vals.shape[1] != comp_vals.shape[1]:
        raise DimensionError(
            f"Cohorts must have the same number of features, got {ref_vals.shape[1]} and {comp_vals.shape[1]}."
        )

    feature_names = comp_names if comp_names is not None else ref_names
    return ref_name, ref_vals, comp_name, comp_vals, feature_names


def _bootstrap_mean_diff_ci(
    ref_vals: npt.NDArray[np.floating[Any]],
    comp_vals: npt.NDArray[np.floating[Any]],
    n_bootstrap: int,
    ci: float,
    random_state: int | np.random.Generator | None,
) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]:
    """Compute percentile bootstrap confidence intervals for (comp_vals.mean(0) - ref_vals.mean(0))."""
    rng = np.random.default_rng(random_state)
    n_ref = ref_vals.shape[0]
    n_comp = comp_vals.shape[0]
    n_features = ref_vals.shape[1]

    boot_diffs = np.empty((n_bootstrap, n_features), dtype=float)
    for i in range(n_bootstrap):
        ref_idx = rng.integers(0, n_ref, size=n_ref)
        comp_idx = rng.integers(0, n_comp, size=n_comp)
        boot_diffs[i] = comp_vals[comp_idx].mean(axis=0) - ref_vals[ref_idx].mean(axis=0)

    alpha = (1.0 - ci) / 2.0
    lower = np.percentile(boot_diffs, 100.0 * alpha, axis=0)
    upper = np.percentile(boot_diffs, 100.0 * (1.0 - alpha), axis=0)
    return lower, upper


def cohort_difference(
    cohorts: (
        Explanation
        | Cohorts
        | Mapping[str, Explanation | npt.NDArray[np.floating[Any]]]
        | npt.NDArray[np.floating[Any]]
    ),
    comparison: Explanation | npt.NDArray[np.floating[Any]] | None = None,
    *,
    feature_names: Sequence[str] | None = None,
    max_display: int | None = 10,
    sort_by: Literal["abs", "magnitude", "signed", "none"] | None = "abs",
    n_bootstrap: int = 500,
    ci: float = 0.95,
    random_state: int | np.random.Generator | None = None,
    xlabel: str | None = None,
    ax: matplotlib.axes.Axes | None = None,
    show: bool = True,
) -> matplotlib.axes.Axes | None:
    """Plot feature-level signed mean SHAP differences between two cohorts with bootstrap confidence intervals.

    Computes ``comparison.mean(0) - reference.mean(0)`` per feature along with percentile
    bootstrap confidence intervals. Useful for monitoring explanation drift over time
    (before vs. after deployment) and analyzing fairness across groups.

    Parameters
    ----------
    cohorts : shap.Cohorts, dict, shap.Explanation, or numpy.ndarray
        Either a :class:`.Cohorts` object or dictionary containing **exactly two** cohorts
        (ordered as ``(reference, comparison)``), or the reference cohort
        (:class:`.Explanation` or 2D ``numpy.ndarray``) when ``comparison`` is also passed.
    comparison : shap.Explanation or numpy.ndarray, optional
        The comparison cohort when ``cohorts`` is passed as a single
        :class:`.Explanation` or 2D ``numpy.ndarray``.
    feature_names : sequence of str, optional
        Feature names to display on the y-axis. Overrides names stored in
        :class:`.Explanation` objects when provided.
    max_display : int or None, default 10
        Maximum number of top-ranked features to display. Pass ``None`` to display all features.
    sort_by : {"abs", "magnitude", "signed", "none"} or None, default "abs"
        How to rank features before truncation:
        - ``"abs"`` or ``"magnitude"``: descending by ``|mean_diff|``.
        - ``"signed"``: descending by signed ``mean_diff``.
        - ``"none"`` or ``None``: preserve original feature order.
    n_bootstrap : int, default 500
        Number of bootstrap resamples used to estimate confidence intervals.
    ci : float, default 0.95
        Confidence level in ``(0, 1)`` for the bootstrap interval.
    random_state : int, numpy.random.Generator, or None, optional
        Random seed or generator for reproducible bootstrap resampling.
    xlabel : str, optional
        Label for the x-axis. Defaults to ``"Mean SHAP difference (<comparison> - <reference>)"``.
    ax : matplotlib.axes.Axes, optional
        Axes object to draw the plot onto; otherwise creates a new figure and axes.
    show : bool, default True
        Whether to call ``matplotlib.pyplot.show()`` before returning. When ``False``,
        returns the :class:`matplotlib.axes.Axes` object for further customization.

    Returns
    -------
    matplotlib.axes.Axes or None
        Returns the :class:`~matplotlib.axes.Axes` when ``show=False``, otherwise ``None``.

    """
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}.")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be strictly between 0 and 1, got {ci}.")
    if sort_by not in ("abs", "magnitude", "signed", "none", None):
        raise ValueError(f"sort_by must be 'abs', 'magnitude', 'signed', 'none', or None, got {sort_by!r}.")
    if max_display is not None and max_display < 1:
        raise ValueError(f"max_display must be >= 1 or None, got {max_display}.")

    ref_name, ref_vals, comp_name, comp_vals, inferred_names = _resolve_two_cohorts(cohorts, comparison)
    n_features = ref_vals.shape[1]

    if feature_names is not None:
        if len(feature_names) != n_features:
            raise DimensionError(
                f"feature_names length ({len(feature_names)}) must match number of features ({n_features})."
            )
        resolved_names = [str(name) for name in feature_names]
    elif inferred_names is not None:
        resolved_names = inferred_names
    else:
        resolved_names = [labels["FEATURE"] % str(i) for i in range(n_features)]

    diff = comp_vals.mean(axis=0) - ref_vals.mean(axis=0)
    ci_low, ci_high = _bootstrap_mean_diff_ci(ref_vals, comp_vals, n_bootstrap, ci, random_state)

    if sort_by in ("abs", "magnitude"):
        inds = np.argsort(-np.abs(diff)).astype(int)
    elif sort_by == "signed":
        inds = np.argsort(-diff).astype(int)
    else:
        inds = np.arange(n_features, dtype=int)

    if max_display is not None:
        inds = inds[:max_display]

    created_ax = ax is None
    if ax is None:
        figsize = (7.2, max(2.0, 0.5 * len(inds) + 1.2))
        _, ax = plt.subplots(figsize=figsize)
    else:
        show = False

    ticks = np.arange(len(inds) - 1, -1, -1)
    selected_diff = diff[inds]
    xerr_low = np.maximum(0.0, selected_diff - ci_low[inds])
    xerr_high = np.maximum(0.0, ci_high[inds] - selected_diff)
    bar_colors = [colors.red_rgb if val >= 0 else colors.blue_rgb for val in selected_diff]

    ax.axvline(0.0, color="#999999", linewidth=0.8, zorder=1)
    ax.barh(
        ticks,
        selected_diff,
        color=bar_colors,
        xerr=np.vstack([xerr_low, xerr_high]),
        capsize=3,
        error_kw={"ecolor": "#444444", "elinewidth": 1.1},
        zorder=2,
    )

    for y_pos in ticks:
        ax.axhline(y=float(y_pos), color="#cccccc", lw=0.5, dashes=(1, 5), zorder=0)

    ax.xaxis.set_ticks_position("bottom")
    ax.yaxis.set_ticks_position("none")
    ax.set_yticks(ticks)
    ax.set_yticklabels([resolved_names[i] for i in inds], fontsize=11)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(labelsize=10)
    ax.set_xlabel(
        xlabel if xlabel is not None else f"Mean SHAP difference ({comp_name} - {ref_name})",
        fontsize=12,
    )

    if created_ax:
        plt.tight_layout()

    if show:
        plt.show()
        return None
    return ax
