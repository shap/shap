import matplotlib.pyplot as plt
import numpy as np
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


@pytest.mark.parametrize("expected_val", [0, 0.0, 0.5, np.float64(-0.25), 2**64])
def test_partial_dependence_numeric_model_expected_value(expected_val):
    """Numeric `model_expected_value` should draw E[f(x)] at that value without shap_values."""
    X = np.random.default_rng(0).normal(size=(20, 3))
    fig, ax = shap.partial_dependence_plot(
        0,
        lambda x: x[:, 0],
        X,
        model_expected_value=expected_val,
        ice=False,
        show=False,
    )
    try:
        ax4 = fig.axes[-1]
        assert list(ax4.get_yticks()) == [pytest.approx(float(expected_val))]
        assert [lbl.get_text() for lbl in ax4.get_yticklabels()] == ["E[f(x)]"]
        assert ax4.get_ylim() == pytest.approx(ax.get_ylim())
        assert np.allclose(ax.lines[-1].get_ydata(), float(expected_val))
    finally:
        plt.close(fig)


def test_partial_dependence_numeric_model_expected_value_overrides_shap_values():
    """Explicit numeric `model_expected_value` should not be overwritten by shap_values.base_values."""
    X = np.random.default_rng(0).normal(size=(10, 2))
    exp = shap.Explanation(
        values=np.zeros((1, 2)),
        base_values=10.0,
        data=X[:1],
    )
    fig, ax = shap.partial_dependence_plot(
        0,
        lambda x: x[:, 0],
        X,
        model_expected_value=0.5,
        shap_values=exp,
        ice=False,
        show=False,
    )
    try:
        ax4 = fig.axes[-1]
        assert list(ax4.get_yticks()) == [pytest.approx(0.5)]
        assert ax4.get_ylim() == pytest.approx(ax.get_ylim())
        dashed_lines = [line for line in ax.lines if line.get_linestyle() == "--"]
        assert len(dashed_lines) == 1
        assert np.allclose(dashed_lines[0].get_ydata(), 0.5)
    finally:
        plt.close(fig)

    # Default model_expected_value=False should still fall back to shap_values.base_values.
    fig_default, ax_default = shap.partial_dependence_plot(
        0,
        lambda x: x[:, 0],
        X,
        shap_values=exp,
        ice=False,
        show=False,
    )
    try:
        ax4_default = fig_default.axes[-1]
        assert list(ax4_default.get_yticks()) == [pytest.approx(10.0)]
        assert ax4_default.get_ylim() == pytest.approx(ax_default.get_ylim())
    finally:
        plt.close(fig_default)


def test_partial_dependence_invalid_model_expected_value():
    """Invalid non-bool/non-numeric or NaN `model_expected_value` should raise a clear error."""
    X = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(TypeError, match="must be a bool or numeric scalar"):
        shap.partial_dependence_plot(0, lambda x: x[:, 0], X, model_expected_value="0.5", ice=False, show=False)
    plt.close("all")

    with pytest.raises(ValueError, match="cannot be NaN"):
        shap.partial_dependence_plot(0, lambda x: x[:, 0], X, model_expected_value=float("nan"), ice=False, show=False)
    plt.close("all")
