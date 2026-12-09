"""Unit tests for the monitoring plot."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import shap
from shap.plots._monitoring import truncate_text

matplotlib.use("Agg")


def test_truncate_text():
    """truncate_text shortens long strings and preserves short ones."""
    assert truncate_text("short_name", 30) == "short_name"
    long_name = "a" * 40
    truncated = truncate_text(long_name, 30)
    assert "..." in truncated
    assert len(truncated) < len(long_name)


def test_monitoring_numpy_with_drift():
    """Monitoring plot renders scatter and drift line when distribution shifts."""
    rng = np.random.default_rng(0)
    n_samples = 150
    n_features = 4
    features = rng.normal(size=(n_samples, n_features))
    shap_values = rng.normal(scale=0.1, size=(n_samples, n_features))
    # Introduce a clear distribution shift in feature 0 after sample 75
    shap_values[75:, 0] += 5.0

    shap.plots.monitoring(0, shap_values, features, show=False)
    fig = plt.gcf()
    assert len(fig.axes) == 2  # scatter axis + colorbar axis
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Sample index"
    assert "Feature 0" in ax.get_ylabel()
    # A significant drift should trigger a vertical dashed line
    assert len(ax.lines) == 1
    plt.close("all")


def test_monitoring_dataframe_and_long_feature_name():
    """Monitoring plot accepts DataFrames and truncates long feature names."""
    rng = np.random.default_rng(1)
    n_samples = 120
    col_names = ["very_long_feature_name_exceeding_thirty_characters", "f1", "f2"]
    df = pd.DataFrame(rng.normal(size=(n_samples, 3)), columns=col_names)
    shap_values = rng.normal(size=(n_samples, 3))

    shap.plots.monitoring(0, shap_values, df, show=False)
    fig = plt.gcf()
    assert "..." in fig.axes[0].get_ylabel()
    assert "..." in fig.axes[1].get_ylabel()
    plt.close("all")
