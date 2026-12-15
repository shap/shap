from contextlib import nullcontext as does_not_raise

import matplotlib.pyplot as plt
import numpy as np
import pytest
from pytest import param

import shap


@pytest.fixture
def data_explainer_shap_values():
    RandomForestRegressor = pytest.importorskip("sklearn.ensemble").RandomForestRegressor

    # train model
    X, y = shap.datasets.california(n_points=500)
    model = RandomForestRegressor(n_estimators=100, random_state=0)
    model.fit(X, y)

    # explain the model's predictions using SHAP values
    explainer = shap.TreeExplainer(model)
    return X, explainer, explainer.shap_values(X)


@pytest.mark.parametrize(
    "cmap, exp_ctx",
    [
        # Valid cmaps
        param("coolwarm", does_not_raise(), id="valid-str"),
        param(["#000000", "#ffffff"], does_not_raise(), id="valid-list[str]"),
        # Invalid cmaps
        param(
            777,
            pytest.raises(TypeError, match="Plot color map must be string or list!"),
            id="invalid-dtype1",
        ),
        param(
            [],
            pytest.raises(ValueError, match="Color map must be at least two colors"),
            id="invalid-insufficient-colors1",
        ),
        param(
            ["#8834BB"],
            pytest.raises(ValueError, match="Color map must be at least two colors"),
            id="invalid-insufficient-colors2",
        ),
        param(
            ["#883488", "#Gg8888"],
            pytest.raises(ValueError, match=r"Invalid color .+ found in cmap"),
            id="invalid-hexcolor-in-list1",
        ),
        param(
            ["#883488", "#1111119"],
            pytest.raises(ValueError, match=r"Invalid color .+ found in cmap"),
            id="invalid-hexcolor-in-list2",
        ),
    ],
)
def test_verify_valid_cmap(cmap, exp_ctx):
    from shap.plots._force import verify_valid_cmap

    with exp_ctx:
        verify_valid_cmap(cmap)


def test_random_force_plot_mpl_with_data(data_explainer_shap_values):
    """Test if force plot with matplotlib works."""
    X, explainer, shap_values = data_explainer_shap_values

    # visualize the first prediction's explanation
    shap.force_plot(explainer.expected_value, shap_values[0, :], X.iloc[0, :], matplotlib=True, show=False)
    with pytest.raises(TypeError, match="force plot now requires the base value as the first parameter"):
        shap.force_plot([1, 1], shap_values, X.iloc[0, :], show=False)
    plt.close("all")


def test_random_force_plot_mpl_text_rotation_with_data(data_explainer_shap_values):
    """Test if force plot with matplotlib works when supplied with text_rotation."""
    X, explainer, shap_values = data_explainer_shap_values

    # visualize the first prediction's explanation
    shap.force_plot(
        explainer.expected_value, shap_values[0, :], X.iloc[0, :], matplotlib=True, text_rotation=30, show=False
    )
    plt.close("all")


@pytest.mark.mpl_image_compare(tolerance=3)
def test_force_plot_negative_sign():
    np.random.seed(0)
    base = 100
    contribution = np.r_[-np.random.rand(5)]
    names = [f"minus_{i}" for i in range(5)]

    shap.force_plot(
        base,
        contribution,
        names,
        matplotlib=True,
        show=False,
    )
    return plt.gcf()


@pytest.mark.mpl_image_compare(tolerance=3)
def test_force_plot_positive_sign():
    np.random.seed(0)
    base = 100
    contribution = np.r_[np.random.rand(5)]
    names = [f"plus_{i}" for i in range(5)]

    shap.force_plot(
        base,
        contribution,
        names,
        matplotlib=True,
        show=False,
    )
    return plt.gcf()


def test_flipud_reverses_clust_order():
    """Regression test for GH-4342: np.flipud(clustOrder) was a no-op."""
    from shap.plots._force import AdditiveExplanation, AdditiveForceArrayVisualizer
    from shap.utils._legacy import DenseData, IdentityLink, Instance, Model

    feature_names = ["f0", "f1"]
    base_value = 0.0
    link = IdentityLink()
    data = DenseData(np.zeros((1, 2)), feature_names)
    model = Model(lambda x: x, ["f(x)"])

    def _make_exp(effects):
        effects = np.array(effects, dtype=float)
        out_value = base_value + effects.sum()
        instance = Instance(np.ones((1, len(feature_names))), np.zeros(len(feature_names)))
        return AdditiveExplanation(base_value, out_value, effects, None, instance, link, model, data)

    # Sample 0: low total  (sum = 1.0)
    # Sample 1: high total (sum = 10.0)
    exp_low = _make_exp([0.5, 0.5])
    exp_high = _make_exp([5.0, 5.0])

    viz = AdditiveForceArrayVisualizer([exp_low, exp_high])

    sim_low = viz.data["explanations"][0]["simIndex"]
    sim_high = viz.data["explanations"][1]["simIndex"]

    assert sim_high < sim_low, (
        f"Higher-prediction sample should come first (lower simIndex), "
        f"got simIndex_high={sim_high}, simIndex_low={sim_low}"
    )


def test_force_matplotlib_ax_subplot():
    """Passing a custom ax with matplotlib=True draws onto that subplot, returns it, and preserves figsize."""
    rs = np.random.RandomState(0)
    base = 0.5
    contribution = rs.randn(5)
    names = [f"f{i}" for i in range(5)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    size_before = tuple(fig.get_size_inches())

    ret = shap.plots.force(base, contribution, names, matplotlib=True, show=False, ax=ax1)

    assert ret is ax1
    assert tuple(fig.get_size_inches()) == size_before
    assert ax1.patches and ax1.texts and ax1.images
    assert not ax2.lines and not ax2.patches and not ax2.collections and not ax2.texts and not ax2.images
    plt.close("all")


def test_force_matplotlib_ax_logit_link():
    """Force plot with link='logit' applies logit scale on the supplied axes only."""
    rs = np.random.RandomState(1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    ret = shap.plots.force(
        0.1,
        rs.randn(4) * 0.2,
        [f"f{i}" for i in range(4)],
        link="logit",
        matplotlib=True,
        show=False,
        ax=ax1,
    )

    assert ret is ax1
    assert ax1.get_xscale() == "logit"
    assert ax2.get_xscale() == "linear"
    plt.close("all")


def test_force_matplotlib_default_ax_returns_new_figure():
    """With ax=None and show=False, each force(matplotlib=True) call draws on a new figure and returns it."""
    names = ["a", "b"]
    values = np.array([-0.5, 0.2])

    first = shap.plots.force(0.5, values, names, matplotlib=True, figsize=(16, 3), show=False)
    second = shap.plots.force(0.5, values, names, matplotlib=True, show=False)

    assert isinstance(first, plt.Figure)
    assert isinstance(second, plt.Figure)
    assert first is not second
    assert tuple(first.get_size_inches()) == pytest.approx((16, 3))
    plt.close("all")


@pytest.mark.parametrize("scale", ["log", "logit"])
def test_force_matplotlib_ax_resets_scale(scale):
    """A supplied axes with a non-linear x scale is reset for an identity link force plot."""
    fig, ax = plt.subplots()
    ax.set_xscale(scale)

    shap.plots.force(-1.0, np.array([-0.5, 0.2]), ["a", "b"], matplotlib=True, show=False, ax=ax)

    assert ax.get_xscale() == "linear"
    plt.close("all")


def test_force_ax_without_matplotlib_raises():
    """Passing ax when matplotlib=False raises a clear ValueError."""
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="only supported when `matplotlib=True`"):
        shap.plots.force(0.5, np.array([0.1, -0.2]), ["a", "b"], matplotlib=False, ax=ax)
    plt.close("all")
