import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import shap

# The following tests use shap.dependence_plot,
# which currently points to shap.plots._scatter.dependence_legacy


def test_random_dependence():
    """Make sure a dependence plot does not crash."""
    shap.dependence_plot(0, np.random.randn(20, 5), np.random.randn(20, 5), show=False)


def test_random_dependence_no_interaction():
    """Make sure a dependence plot does not crash when we are not showing interactions."""
    shap.dependence_plot(0, np.random.randn(20, 5), np.random.randn(20, 5), show=False, interaction_index=None)


def test_dependence_use_line_collection_bug():
    """Make sure a dependence plot does not crash."""
    # GH 3368
    sklearn = pytest.importorskip("sklearn")

    X, y = shap.datasets.california(n_points=10)

    X2 = shap.utils.sample(X, 2)

    model = sklearn.linear_model.LinearRegression()
    model.fit(X, y)

    explainer = shap.Explainer(model.predict, X2)
    shap_values = explainer(X2)
    shap.partial_dependence_plot(
        "MedInc",
        model.predict,
        X2,
        model_expected_value=True,
        feature_expected_value=True,
        ice=False,
        shap_values=shap_values[:1, :],  # type: ignore[call-overload]
        show=False,
    )


def test_partial_dependence_plot_custom_ax_subplot_grid():
    """Each feature is drawn on its own axes when ``ax`` is passed (GH 3206)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(50, 4)), columns=["a", "b", "c", "d"])

    def model(df):
        values = df.values if hasattr(df, "values") else df
        return values[:, 0] + 2 * values[:, 1] - values[:, 2] + 0.5 * values[:, 3]

    fig, axes = plt.subplots(2, 2)
    for ax, feature in zip(axes.flat, X.columns, strict=True):
        shap.partial_dependence_plot(
            feature,
            model,
            X,
            model_expected_value=True,
            feature_expected_value=True,
            ice=False,
            show=False,
            ax=ax,
        )

    for ax, feature in zip(axes.flat, X.columns, strict=True):
        assert ax.get_xlabel() == feature
        # partial dependence line plus expected-value reference lines
        assert len(ax.get_lines()) >= 3
    plt.close(fig)
