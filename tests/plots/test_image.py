import matplotlib.pyplot as plt
import numpy as np
import pytest

import shap


def set_reproducible_mpl_rcparams() -> None:
    """Set some matplotlib rcParams to ensure consistency between versions.

    In matplotlib 3.10, the default value of "image.interpolation_stage" changed from "data" to "auto"
    which can lead to slightly different results.

    Careful: the @pytest.mark.mpl_image_compare decorator will override rcParams,
    so this change must be done *after* the fixtures are called.
    """
    plt.rcParams["image.interpolation"] = "bilinear"
    plt.rcParams["image.interpolation_stage"] = "data"


@pytest.fixture
def imagenet50_example() -> tuple[np.ndarray, np.ndarray]:
    # Return a subset of the imagenet50 dataset, normalised for plotting
    images, labels = shap.datasets.imagenet50()
    images = images / 255
    return images, labels


@pytest.fixture
def explanation_multi_example(imagenet50_example) -> shap.Explanation:
    # Return an explanation example
    images, _ = imagenet50_example
    n_images = 2
    n_classes = 4

    images = images[:n_images]
    shap_values_single = (images - images.mean()) / images.max(keepdims=True)
    assert shap_values_single.shape == images.shape

    # Just repeat the same SHAP values for each class
    shap_values_multi = np.stack([shap_values_single for _ in range(n_classes)], axis=-1)
    assert shap_values_multi.shape[-1] == n_classes

    explanation = shap.Explanation(values=shap_values_multi, data=images, output_names=[x for x in range(n_classes)])
    return explanation


@pytest.mark.mpl_image_compare
def test_image_single(imagenet50_example):
    set_reproducible_mpl_rcparams()
    images, _ = imagenet50_example
    images = images[0]
    shap_values = (images - images.mean()) / images.max(keepdims=True)
    explanation = shap.Explanation(values=shap_values, data=images)
    shap.image_plot(explanation, show=False)
    return plt.gcf()


@pytest.mark.mpl_image_compare
def test_image_multi_no_labels(explanation_multi_example):
    """Multiple images, multiple classes, labels taken from explanation object"""
    set_reproducible_mpl_rcparams()
    shap.image_plot(explanation_multi_example, show=False)
    return plt.gcf()


@pytest.mark.mpl_image_compare
def test_image_multi(explanation_multi_example):
    """Multiple images, multiple classes, a common set of labels for all rows"""
    set_reproducible_mpl_rcparams()
    *_, n_classes = explanation_multi_example.shape
    labels = [f"Class {x + 1}" for x in range(n_classes)]
    shap.image_plot(explanation_multi_example, labels=labels, show=False)
    return plt.gcf()


@pytest.mark.mpl_image_compare
def test_image_multi_labels_per_row_list(explanation_multi_example):
    """Multiple images, multiple classes, a set of labels per row as list of lists"""
    set_reproducible_mpl_rcparams()
    n_images, *_, n_classes = explanation_multi_example.shape
    labels = [[f"Class {x + 1 + y * n_classes}" for x in range(n_classes)] for y in range(n_images)]
    shap.image_plot(explanation_multi_example, labels=labels, show=False)
    return plt.gcf()


@pytest.mark.mpl_image_compare
def test_image_multi_labels_per_row_ndarray(explanation_multi_example):
    """Multiple images, multiple classes, a set of labels per row as np.array"""
    set_reproducible_mpl_rcparams()
    n_images, *_, n_classes = explanation_multi_example.shape
    labels = np.array([[f"Class {x + 1 + y * n_classes}" for x in range(n_classes)] for y in range(n_images)])
    shap.image_plot(explanation_multi_example, labels=labels, show=False)
    return plt.gcf()


def test_random_single_image():
    """Just make sure the image_plot function doesn't crash."""
    shap.image_plot(np.random.randn(3, 20, 20), np.random.randn(3, 20, 20), show=False)


def test_random_multi_image():
    """Just make sure the image_plot function doesn't crash."""
    shap.image_plot([np.random.randn(3, 20, 20) for i in range(3)], np.random.randn(3, 20, 20), show=False)


def test_image_to_text_single():
    """Just make sure image_to_text doesn't crash."""
    test_data = np.ones((50, 50, 3)) * 50
    test_values = np.random.rand(50, 50, 3, 4)
    test_output_names = np.array(["token_" + str(i) for i in range(4)])

    shap_values_test = shap.Explanation(
        values=test_values,
        data=test_data,
        output_names=test_output_names,
    )
    shap.plots.image_to_text(shap_values_test, show=False)
    plt.close("all")


def test_image_to_text_max_display():
    """Check that max_display limits the number of token subplots."""
    test_data = np.ones((20, 20, 3)) * 50
    test_values = np.random.rand(20, 20, 3, 8)
    test_output_names = np.array(["tok_" + str(i) for i in range(8)])

    shap_values_test = shap.Explanation(
        values=test_values,
        data=test_data,
        output_names=test_output_names,
    )
    shap.plots.image_to_text(shap_values_test, max_display=3, show=False)
    fig = plt.gcf()
    axes = fig.get_axes()
    # 1 input image + 3 token heatmaps + 1 colorbar
    assert len(axes) >= 4
    plt.close("all")


def test_image_to_text_requires_explanation():
    """image_to_text should raise TypeError for non-Explanation input."""
    with pytest.raises(TypeError, match="Explanation"):
        shap.plots.image_to_text(np.random.randn(20, 20, 3, 4))  # type: ignore[arg-type]


def test_image_to_text_grayscale():
    """Just make sure image_to_text works with a single-channel image."""
    test_data = np.ones((20, 20, 1)) * 128
    test_values = np.random.rand(20, 20, 1, 3)
    test_output_names = np.array(["w" + str(i) for i in range(3)])

    shap_values_test = shap.Explanation(
        values=test_values,
        data=test_data,
        output_names=test_output_names,
    )
    shap.plots.image_to_text(shap_values_test, show=False)
    plt.close("all")


@pytest.mark.mpl_image_compare
def test_image_to_text(imagenet50_example):
    """Single image, three output tokens with tokenizer prefixes in their names"""
    set_reproducible_mpl_rcparams()
    images, _ = imagenet50_example
    # downsample to keep the baseline image small
    image = images[0, ::8, ::8]
    shap_values_single = (image - image.mean()) / image.max(keepdims=True)
    shap_values = np.stack([shap_values_single, -shap_values_single, shap_values_single[::-1]], axis=-1)
    explanation = shap.Explanation(
        values=shap_values,
        data=image,
        output_names=np.array(["▁a", "Ġdog", " ##s"]),
    )
    shap.plots.image_to_text(explanation, show=False)
    return plt.gcf()


def test_image_to_text_batch():
    """A batch of explanations should give one figure per instance."""
    test_data = np.ones((2, 20, 20, 3)) * 50
    test_values = np.random.rand(2, 20, 20, 3, 3)
    test_output_names = np.array(["tok_" + str(i) for i in range(3)])
    shap_values_test = shap.Explanation(
        values=test_values,
        data=test_data,
        output_names=test_output_names,
    )
    plt.close("all")
    shap.plots.image_to_text(shap_values_test, show=False)
    assert len(plt.get_fignums()) == 2
    plt.close("all")


def test_image_to_text_vmax_and_token_labels():
    """vmax should set the color scale and tokenizer prefixes should be stripped from the titles."""
    test_data = np.ones((20, 20, 3)) * 50
    test_values = np.random.rand(20, 20, 3, 3)
    shap_values_test = shap.Explanation(
        values=test_values,
        data=test_data,
        output_names=np.array(["▁a", "Ġdog", " ##s"]),
    )
    shap.plots.image_to_text(shap_values_test, vmax=0.5, show=False)
    token_axes = plt.gcf().axes[1:4]
    assert [ax.get_title() for ax in token_axes] == ["a", "dog", "s"]
    assert all(ax.images[-1].get_clim() == (-0.5, 0.5) for ax in token_axes)
    plt.close("all")
