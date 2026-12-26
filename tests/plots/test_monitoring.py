"""This file contains tests for the monitoring plot."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import shap


def test_monitoring_ax_subplot():
    """Passing a custom ax draws onto that exact subplot, returns it, and preserves figsize."""
    rs = np.random.RandomState(0)
    shap_values = rs.randn(200, 4)
    # Introduce a clear distribution shift so the dashed vertical line branch is exercised too
    shap_values[100:, 0] += 3.0
    features = rs.randn(200, 4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    size_before = tuple(fig.get_size_inches())

    ret = shap.plots.monitoring(0, shap_values, features, show=False, ax=ax1)

    assert ret is ax1
    assert tuple(fig.get_size_inches()) == size_before
    assert ax1.collections and ax1.lines
    assert not ax2.lines and not ax2.patches and not ax2.collections and not ax2.texts
    plt.close("all")


def test_monitoring_default_ax_returns_axes():
    """With ax=None and show=False, monitoring draws on the current axes and returns it."""
    rs = np.random.RandomState(0)
    shap_values = rs.randn(200, 4)
    features = rs.randn(200, 4)
    fig = plt.figure()
    ax = fig.gca()

    ret = shap.plots.monitoring(0, shap_values, features, show=False)

    assert ret is ax
    assert tuple(fig.get_size_inches()) == pytest.approx((10, 3))
    plt.close("all")
