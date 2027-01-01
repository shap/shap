import numpy as np
import pytest

from shap.utils import hclust, partition_tree_shuffle
from shap.utils._exceptions import DimensionError


@pytest.mark.parametrize("linkage", ["single", "complete", "average"])
def test_hclust_runs(linkage):
    # GH #3290
    pytest.importorskip("xgboost")
    X = np.column_stack((np.arange(1, 10), np.arange(100, 1000, step=100)))
    y = np.where(X[:, 0] > 5, 1, 0)

    # just check if clustered ran successfully (using xgboost_distances_r2)
    clustered = hclust(X, y, linkage=linkage, random_state=0)
    assert isinstance(clustered, np.ndarray)
    assert clustered.shape == (1, 4)

    # Check clustering runs if y=None (using scipy metrics)
    clustered = hclust(X, linkage=linkage, random_state=0)
    assert isinstance(clustered, np.ndarray)
    assert clustered.shape == (1, 4)


@pytest.mark.parametrize(
    "X",
    [
        np.arange(1, 10),
        list(range(1, 10)),
    ],
)
def test_hclust_errors_on_input_shapes(X):
    # hclust only accepts 2-d arrays for X
    with pytest.raises(DimensionError):
        hclust(X, random_state=0)


def test_hclust_errors_on_unknown_linkages():
    X = np.column_stack((np.arange(1, 10), np.arange(100, 1000, step=100)))
    with pytest.raises(ValueError, match=r"Unknown linkage type:"):
        hclust(X, linkage="random-string", random_state=0)  # type: ignore


def test_partition_tree_shuffle_respects_tree_and_mask():
    partition_tree = np.array(
        [
            [0, 1, 0, 2],
            [2, 3, 0, 2],
            [4, 5, 0, 4],
        ],
        dtype=np.float64,
    )
    index_mask = np.array([True, False, True, True])
    indexes = np.empty(index_mask.sum(), dtype=np.int64)

    np.random.seed(0)
    partition_tree_shuffle(indexes, index_mask, partition_tree)

    assert set(indexes) == {0, 2, 3}
    assert abs(np.where(indexes == 2)[0][0] - np.where(indexes == 3)[0][0]) == 1


def test_hclust_abs_correlation_groups_anti_correlated_features():
    """Regression test for https://github.com/shap/shap/issues/4134."""
    rs = np.random.RandomState(0)
    base = rs.randn(200)
    # features 0 and 1 are near identical, 2 is their mirror image, 3 is independent noise
    X = np.column_stack([base, base + rs.randn(200) * 1e-6, -base, rs.randn(200)])

    by_abs = hclust(X, metric="abs_correlation", random_state=0)
    by_corr = hclust(X, metric="correlation", random_state=0)

    # column 2 of a linkage matrix holds the merge distances
    np.testing.assert_allclose(by_abs[:2, 2], 0, atol=1e-6)
    assert by_corr[1, 2] > 0.5  # plain correlation keeps the mirrored feature apart
