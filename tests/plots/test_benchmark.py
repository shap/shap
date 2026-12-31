"""This file contains tests for the benchmark plot."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import shap
from shap.benchmark import BenchmarkResult


def test_benchmark_empty_list_raises():
    """Check that a ValueError is raised when the list of benchmark results is empty."""
    with pytest.raises(ValueError, match="must not be empty"):
        shap.plots.benchmark([], show=False)


def _make_curve_result(metric: str, method: str, offset: float = 0.0) -> BenchmarkResult:
    x = np.linspace(0, 1, 5)
    y = np.linspace(0, 1, 5) + offset
    std = np.full(5, 0.05)
    return BenchmarkResult(metric, method, curve_x=x, curve_y=y, curve_y_std=std)


@pytest.mark.parametrize(
    "results",
    [
        # Single BenchmarkResult
        _make_curve_result("keep positive", "method_a"),
        # List with single metric and curves
        [
            _make_curve_result("keep positive", "method_a", 0.0),
            _make_curve_result("keep positive", "method_b", 0.2),
        ],
        # List with single metric and no curves (bar plot)
        [
            BenchmarkResult("compute time", "method_a", value=0.5),
            BenchmarkResult("compute time", "method_b", value=1.2),
        ],
        # List with multiple metrics
        [
            BenchmarkResult("keep positive", "method_a", value=0.8),
            BenchmarkResult("keep positive", "method_b", value=0.4),
            BenchmarkResult("remove positive", "method_a", value=0.2),
            BenchmarkResult("remove positive", "method_b", value=0.6),
        ],
    ],
    ids=["single-result", "single-metric-curves", "single-metric-bars", "multi-metric"],
)
def test_benchmark_ax_subplot(results):
    """Passing a custom ax draws onto that exact subplot, returns it, and preserves figsize."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    size_before = tuple(fig.get_size_inches())

    ret = shap.plots.benchmark(results, show=False, ax=ax1)

    assert ret is ax1
    assert tuple(fig.get_size_inches()) == size_before
    assert ax1.lines or ax1.patches
    assert not ax2.lines and not ax2.patches and not ax2.collections and not ax2.texts
    plt.close("all")


def test_benchmark_default_ax_returns_axes():
    """With ax=None and show=False, benchmark draws on the current axes and returns it."""
    fig = plt.figure()
    ax = fig.gca()

    ret = shap.plots.benchmark(_make_curve_result("keep positive", "method_a"), show=False)

    assert ret is ax
    assert ax.lines
    plt.close("all")
