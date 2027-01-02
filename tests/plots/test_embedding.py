"""Unit tests for the embedding plot."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import shap

matplotlib.use("Agg")


def test_embedding_pca_int_index():
    """Embedding plot with PCA and integer feature index runs without error."""
    rng = np.random.default_rng(0)
    shap_values = rng.normal(size=(30, 5))

    shap.plots.embedding(0, shap_values, show=False)
    fig = plt.gcf()
    assert len(fig.axes) == 2  # main scatter axis + colorbar axis
    assert "Feature 0" in fig.axes[1].get_ylabel()
    plt.close("all")


def test_embedding_feature_name_and_sum():
    """Embedding plot supports string feature names, rank(), and sum()."""
    rng = np.random.default_rng(1)
    shap_values = rng.normal(size=(25, 4))
    feature_names = ["age", "income", "score", "balance"]

    shap.plots.embedding("income", shap_values, feature_names=feature_names, show=False)
    assert "income" in plt.gcf().axes[1].get_ylabel()
    plt.close("all")

    shap.plots.embedding("rank(0)", shap_values, feature_names=feature_names, show=False)
    assert len(plt.gcf().axes) == 2
    plt.close("all")

    shap.plots.embedding("sum()", shap_values, feature_names=feature_names, show=False)
    assert "sum(SHAP values)" in plt.gcf().axes[1].get_ylabel()
    plt.close("all")


def test_embedding_custom_2d_array_and_alpha():
    """Embedding plot accepts a precomputed 2D embedding array and custom alpha."""
    rng = np.random.default_rng(2)
    shap_values = rng.normal(size=(20, 3))
    custom_emb = rng.normal(size=(20, 2))

    shap.plots.embedding(1, shap_values, method=custom_emb, alpha=0.5, show=False)
    ax = plt.gcf().axes[0]
    collections = ax.collections
    assert len(collections) == 1
    assert collections[0].get_alpha() == 0.5
    np.testing.assert_allclose(collections[0].get_offsets(), custom_emb)
    plt.close("all")
