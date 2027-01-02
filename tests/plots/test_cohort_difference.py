"""Unit tests for the cohort_difference plot."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

import shap
from shap.utils._exceptions import DimensionError

matplotlib.use("Agg")


def _make_two_explanations(seed=0):
    rng = np.random.default_rng(seed)
    ref_vals = rng.normal(loc=0.0, scale=0.2, size=(40, 4))
    comp_vals = rng.normal(loc=0.0, scale=0.2, size=(45, 4))
    # Inject clear shifts: f2 (+1.5), f0 (-0.8), f1 (+0.3), f3 (~0.0)
    comp_vals[:, 2] += 1.5
    comp_vals[:, 0] -= 0.8
    comp_vals[:, 1] += 0.3

    names = ["f0", "f1", "f2", "f3"]
    ref = shap.Explanation(values=ref_vals, data=np.zeros_like(ref_vals), feature_names=names)
    comp = shap.Explanation(values=comp_vals, data=np.zeros_like(comp_vals), feature_names=names)
    return ref, comp


def test_cohort_difference_two_explanations():
    """Plots signed mean difference (comparison - reference) for two Explanation objects."""
    ref, comp = _make_two_explanations()
    ax = shap.plots.cohort_difference(ref, comp, n_bootstrap=100, random_state=42, show=False)

    assert ax is not None
    # Sorted descending by |diff|: f2 (+1.5), f0 (-0.8), f1 (+0.3), f3 (~0.0)
    yticklabels = [lbl.get_text() for lbl in ax.get_yticklabels()]
    assert yticklabels == ["f2", "f0", "f1", "f3"]

    expected_diff = comp.values.mean(axis=0) - ref.values.mean(axis=0)
    plotted_widths = [patch.get_width() for patch in ax.patches if isinstance(patch, Rectangle)]
    np.testing.assert_allclose(plotted_widths, expected_diff[[2, 0, 1, 3]])
    assert "Comparison - Reference" in ax.get_xlabel()
    plt.close("all")


def test_cohort_difference_cohorts_object():
    """Supports shap.Cohorts containing exactly two cohorts."""
    ref, comp = _make_two_explanations(seed=1)
    cohorts = shap.Cohorts(Before=ref, After=comp)

    ax = shap.plots.cohort_difference(cohorts, n_bootstrap=50, random_state=0, show=False)
    assert ax is not None
    assert "After - Before" in ax.get_xlabel()
    plt.close("all")


def test_cohort_difference_dict_input_and_max_display():
    """Supports dict input of two cohorts and max_display truncation."""
    ref, comp = _make_two_explanations(seed=2)
    cohort_dict = {"Group A": ref, "Group B": comp}

    ax = shap.plots.cohort_difference(cohort_dict, max_display=2, sort_by="magnitude", n_bootstrap=50, show=False)
    assert ax is not None
    yticklabels = [lbl.get_text() for lbl in ax.get_yticklabels()]
    assert yticklabels == ["f2", "f0"]
    assert len(ax.patches) == 2
    assert "Group B - Group A" in ax.get_xlabel()
    plt.close("all")


def test_cohort_difference_sort_modes():
    """Supports signed and unsorted ordering modes."""
    ref, comp = _make_two_explanations(seed=3)

    ax_signed = shap.plots.cohort_difference(ref, comp, sort_by="signed", n_bootstrap=50, show=False)
    assert ax_signed is not None
    assert [lbl.get_text() for lbl in ax_signed.get_yticklabels()] == ["f2", "f1", "f3", "f0"]
    plt.close("all")

    ax_none = shap.plots.cohort_difference(ref, comp, sort_by="none", n_bootstrap=50, show=False)
    assert ax_none is not None
    assert [lbl.get_text() for lbl in ax_none.get_yticklabels()] == ["f0", "f1", "f2", "f3"]
    plt.close("all")


def test_cohort_difference_numpy_and_custom_ax():
    """Supports raw 2D numpy arrays, custom feature_names, and custom matplotlib Axes."""
    rng = np.random.default_rng(4)
    ref_arr = rng.normal(size=(25, 3))
    comp_arr = rng.normal(loc=0.5, size=(30, 3))

    _, custom_ax = plt.subplots()
    ret_ax = shap.plots.cohort_difference(
        ref_arr,
        comp_arr,
        feature_names=["x0", "x1", "x2"],
        xlabel="Custom shift",
        ax=custom_ax,
        n_bootstrap=50,
        random_state=7,
    )
    assert ret_ax is custom_ax
    assert custom_ax.get_xlabel() == "Custom shift"
    plt.close("all")


def test_cohort_difference_bootstrap_reproducibility():
    """Bootstrap confidence intervals are reproducible given the same random_state."""
    ref, comp = _make_two_explanations(seed=5)

    ax1 = shap.plots.cohort_difference(ref, comp, n_bootstrap=100, ci=0.9, random_state=123, show=False)
    assert ax1 is not None
    assert isinstance(ax1.collections[0], LineCollection)
    segs1 = ax1.collections[0].get_segments()
    plt.close("all")

    ax2 = shap.plots.cohort_difference(ref, comp, n_bootstrap=100, ci=0.9, random_state=123, show=False)
    assert ax2 is not None
    assert isinstance(ax2.collections[0], LineCollection)
    segs2 = ax2.collections[0].get_segments()
    plt.close("all")

    assert len(segs1) == len(segs2) == 4
    for s1, s2 in zip(segs1, segs2):
        np.testing.assert_allclose(s1, s2)


def test_cohort_difference_validation_errors():
    """Invalid inputs raise clear ValueError, TypeError, or DimensionError."""
    ref, comp = _make_two_explanations(seed=6)

    with pytest.raises(ValueError, match="comparison"):
        shap.plots.cohort_difference(ref, show=False)

    with pytest.raises(ValueError, match="exactly 2 cohorts"):
        shap.plots.cohort_difference({"only_one": ref}, show=False)

    with pytest.raises(ValueError, match="exactly 2 cohorts"):
        shap.plots.cohort_difference(shap.Cohorts(a=ref, b=comp, c=ref), show=False)

    with pytest.raises(DimensionError, match="same number of features"):
        shap.plots.cohort_difference(ref, np.zeros((10, 2)), show=False)

    with pytest.raises(ValueError, match="n_bootstrap"):
        shap.plots.cohort_difference(ref, comp, n_bootstrap=0, show=False)

    with pytest.raises(ValueError, match="ci must be"):
        shap.plots.cohort_difference(ref, comp, ci=1.0, show=False)

    with pytest.raises(ValueError, match="sort_by"):
        shap.plots.cohort_difference(ref, comp, sort_by="invalid", show=False)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="cohorts must be"):
        shap.plots.cohort_difference([1, 2, 3], show=False)  # type: ignore[arg-type]
