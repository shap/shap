"""This file contains tests for the embedding plot."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import shap


def test_embedding_ax_subplot():
    """Passing a custom ax draws onto that exact subplot, returns it, and preserves figsize."""
    rs = np.random.RandomState(0)
    shap_values = rs.randn(30, 5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    size_before = tuple(fig.get_size_inches())

    ret = shap.plots.embedding(0, shap_values, show=False, ax=ax1)

    assert ret is ax1
    assert tuple(fig.get_size_inches()) == size_before
    assert ax1.collections
    assert not ax2.lines and not ax2.patches and not ax2.collections and not ax2.texts
    plt.close("all")


def test_embedding_custom_method_and_sum():
    """Embedding supports precomputed 2D coordinates and ind='sum()' on a custom ax."""
    rs = np.random.RandomState(0)
    shap_values = rs.randn(25, 4)
    coords = rs.randn(25, 2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ret = shap.plots.embedding("sum()", shap_values, method=coords, show=False, ax=ax1)

    assert ret is ax1
    assert ax1.collections
    assert not ax2.collections
    plt.close("all")


def test_embedding_default_ax_returns_axes():
    """With ax=None and show=False, embedding draws on the current axes and returns it."""
    rs = np.random.RandomState(0)
    shap_values = rs.randn(30, 5)
    fig = plt.figure()
    ax = fig.gca()

    ret = shap.plots.embedding(0, shap_values, show=False)

    assert ret is ax
    assert tuple(fig.get_size_inches()) == pytest.approx((7.5, 5))
    plt.close("all")
