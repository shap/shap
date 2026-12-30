import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.container import BarContainer

import shap


@pytest.mark.mpl_image_compare
def test_group_difference(explainer):
    """Check that the group_difference plot is unchanged."""
    np.random.seed(0)

    shap_values = explainer(explainer.data).values
    group_mask = np.random.randint(2, size=shap_values.shape[0])
    feature_names = explainer.data_feature_names
    fig, ax = plt.subplots()
    shap.plots.group_difference(shap_values, group_mask, feature_names, show=False, ax=ax)
    plt.tight_layout()
    return fig


def test_group_difference_error_bars_with_small_group():
    """Random regroupings that leave a small group empty should not remove the error bars."""
    rng = np.random.default_rng(0)
    np.random.seed(0)
    shap_values = rng.normal(size=(300, 2))
    group_mask = np.zeros(300, dtype=bool)
    group_mask[:3] = True

    _, ax = plt.subplots()
    shap.plots.group_difference(shap_values, group_mask, show=False, ax=ax)

    (bars,) = (c for c in ax.containers if isinstance(c, BarContainer))
    segments = bars.errorbar.lines[2][0].get_segments()
    assert [len(segment) for segment in segments] == [2, 2]
    assert np.isfinite(segments).all()
    plt.close()
