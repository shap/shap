"""This file contains tests for the Tabular maskers."""

import logging
import tempfile

import numpy as np
import pandas as pd
import pytest

import shap


def test_delta_masking_with_multiple_numeric_dtypes():
    """Test that delta masking preserves the NumPy implementation's behavior across numeric dtypes."""
    delta_masks = np.array([shap.utils.MaskedModel.delta_mask_noop_value, 0, -2, 2], dtype=np.int32)
    expected_masked_inputs = np.array(
        [
            [1, 10, 40],
            [2, 20, 50],
            [3, 10, 40],
            [3, 20, 50],
            [3, 30, 60],
            [3, 30, 60],
        ],
        dtype=float,
    )
    expected_varying_rows = np.ones((3, 2), dtype=bool)

    for dtype in (np.int8, np.uint16, np.int64, np.float32, np.float64):
        data = np.array([[1, 10, 40], [2, 20, 50]], dtype=dtype)
        x = np.array([3, 30, 60], dtype=dtype)

        (masked_inputs,), varying_rows = shap.maskers.Independent(data)(delta_masks, x)

        np.testing.assert_array_equal(masked_inputs, expected_masked_inputs)
        np.testing.assert_array_equal(varying_rows, expected_varying_rows)


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint8, bool])
@pytest.mark.parametrize("as_dataframe", [False, True])
@pytest.mark.parametrize("algorithm", ["exact", "permutation"])
def test_integer_background_does_not_truncate_float_inputs(dtype, as_dataframe, algorithm):
    """Float inputs must not be truncated to the dtype of an integer or boolean background (GH #5384)."""
    background = np.array([[0, 0], [1, 1], [1, 0]], dtype=dtype)
    x = np.array([[1.7, 2.6]])

    def model(X):
        return np.asarray(X, dtype=float).sum(axis=1)

    if as_dataframe:
        background = pd.DataFrame(background, columns=["a", "b"])
        x = pd.DataFrame(x, columns=["a", "b"])

    explanation = shap.Explainer(model, background, algorithm=algorithm, seed=0)(x)
    assert isinstance(explanation, shap.Explanation)

    expected = np.asarray(x, dtype=float) - np.asarray(background, dtype=float).mean(axis=0)
    np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_values, model(x))
    np.testing.assert_allclose(np.asarray(explanation.values, dtype=float), expected)


@pytest.mark.parametrize("background_dtype", [bool, np.int8, np.float16])
def test_float16_inputs_are_promoted_to_a_supported_dtype(background_dtype):
    """float16 has no delta masking kernel, so float16 inputs are masked as float32."""
    background = np.array([[0, 0], [1, 1]], dtype=background_dtype)
    x = np.array([0.5, 1.5], dtype=np.float16)
    masker = shap.maskers.Independent(background)

    delta_masks = np.array([shap.utils.MaskedModel.delta_mask_noop_value, 0], dtype=np.int64)
    (masked,), _ = masker(delta_masks, x)

    assert masker.data.dtype == np.float32
    np.testing.assert_array_equal(masked[2:], [[0.5, 0], [0.5, 1]])


def test_integer_background_keeps_integer_inputs_exact():
    """An integer background with integer inputs keeps its dtype, so large values are not rounded through float64."""
    big = 2**53 + 1  # not representable as float64
    background = np.array([[big, 0]], dtype=np.int64)
    x = np.array([0, 1], dtype=np.int64)
    masker = shap.maskers.Independent(background)

    (masked,) = masker(np.array([False, True]), x)
    assert masked.dtype == np.int64
    assert masked[0, 0] == big
    assert masker.data.dtype == np.int64


def test_serialization_independent_masker_dataframe():
    """Test the serialization of an Independent masker based on a data frame."""
    X, _ = shap.datasets.california(n_points=500)

    # initialize independent masker
    original_independent_masker = shap.maskers.Independent(X)

    with tempfile.TemporaryFile() as temp_serialization_file:
        # serialize independent masker
        original_independent_masker.save(temp_serialization_file)

        temp_serialization_file.seek(0)

        # deserialize masker
        new_independent_masker = shap.maskers.Independent.load(temp_serialization_file)

    mask = np.ones(X.shape[1]).astype(int)
    mask[0] = 0
    mask[4] = 0

    # comparing masked values
    assert np.array_equal(
        original_independent_masker(mask, X[:1].values[0])[1], new_independent_masker(mask, X[:1].values[0])[1]
    )


def test_serialization_independent_masker_numpy():
    """Test the serialization of an Independent masker based on a numpy array."""
    X, _ = shap.datasets.california(n_points=500)
    X = X.values

    # initialize independent masker
    original_independent_masker = shap.maskers.Independent(X)

    with tempfile.TemporaryFile() as temp_serialization_file:
        # serialize independent masker
        original_independent_masker.save(temp_serialization_file)

        temp_serialization_file.seek(0)

        # deserialize masker
        new_independent_masker = shap.maskers.Masker.load(temp_serialization_file)

    mask = np.ones(X.shape[1]).astype(int)
    mask[0] = 0
    mask[4] = 0

    # comparing masked values
    assert np.array_equal(original_independent_masker(mask, X[0])[0], new_independent_masker(mask, X[0])[0])


def test_serialization_partion_masker_dataframe():
    """Test the serialization of a Partition masker based on a DataFrame."""
    X, _ = shap.datasets.california(n_points=500)

    # initialize partition masker
    original_partition_masker = shap.maskers.Partition(X)

    with tempfile.TemporaryFile() as temp_serialization_file:
        # serialize partition masker
        original_partition_masker.save(temp_serialization_file)

        temp_serialization_file.seek(0)

        # deserialize masker
        new_partition_masker = shap.maskers.Partition.load(temp_serialization_file)

    mask = np.ones(X.shape[1]).astype(int)
    mask[0] = 0
    mask[4] = 0

    # comparing masked values
    assert np.array_equal(
        original_partition_masker(mask, X[:1].values[0])[1], new_partition_masker(mask, X[:1].values[0])[1]
    )


def test_serialization_partion_masker_numpy():
    """Test the serialization of a Partition masker based on a numpy array."""
    X, _ = shap.datasets.california(n_points=500)
    X = X.values

    # initialize partition masker
    original_partition_masker = shap.maskers.Partition(X)

    with tempfile.TemporaryFile() as temp_serialization_file:
        # serialize partition masker
        original_partition_masker.save(temp_serialization_file)

        temp_serialization_file.seek(0)

        # deserialize masker
        new_partition_masker = shap.maskers.Masker.load(temp_serialization_file)

    mask = np.ones(X.shape[1]).astype(int)
    mask[0] = 0
    mask[4] = 0

    # comparing masked values
    assert np.array_equal(original_partition_masker(mask, X[0])[0], new_partition_masker(mask, X[0])[0])


def test_independent_masker_with_dataframe_init():
    """Test that Independent masker can be initialized with DataFrame."""
    import pandas as pd

    df = pd.DataFrame(
        {"a": [0.0, 1.0, 2.0, 3.0, 4.0], "b": [5.0, 6.0, 7.0, 8.0, 9.0], "c": [10.0, 11.0, 12.0, 13.0, 14.0]}
    )

    masker = shap.maskers.Independent(df)

    # Should preserve feature names
    assert hasattr(masker, "feature_names")
    assert list(masker.feature_names) == ["a", "b", "c"]
    assert masker.shape == (5, 3)


def test_independent_masker_with_dict_mean_cov():
    """Test Independent masker with dictionary containing mean and cov."""
    data_dict = {"mean": np.array([1.5, 2.5, 3.5]), "cov": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])}

    masker = shap.maskers.Independent(data_dict)

    # Should have mean and cov attributes
    assert hasattr(masker, "mean")
    assert hasattr(masker, "cov")
    assert np.allclose(masker.mean, data_dict["mean"])
    assert np.allclose(masker.cov, data_dict["cov"])

    # Should work for masking
    result = masker(True, np.array([5, 6, 7]))
    assert isinstance(result, tuple)


def test_independent_masker_with_sampling():
    """Test Independent masker with large dataset that triggers sampling."""
    # Create data larger than max_samples
    large_data = np.random.randn(150, 5)

    masker = shap.maskers.Independent(large_data, max_samples=50)

    # Should have sampled down to max_samples
    assert masker.data.shape[0] == 50
    assert masker.data.shape[1] == 5


def test_independent_masker_with_no_clustering():
    """Test Independent masker without clustering."""
    data = np.random.randn(10, 3)

    # Independent masker doesn't take clustering parameter
    masker = shap.maskers.Independent(data)

    # Should have None clustering since Independent doesn't use it
    assert masker.clustering is None


def test_independent_masker_dimension_error():
    """Test that dimension mismatch raises appropriate error."""
    import pytest

    data = np.array([[0, 0, 0], [1, 1, 1]])

    masker = shap.maskers.Independent(data)

    # Try to mask with wrong dimension
    with pytest.raises(shap.utils._exceptions.DimensionError):
        masker(np.array([True, False]), np.array([1, 2]))  # Only 2 features instead of 3


def test_independent_masker_invariants_dimension_error():
    """Test invariants method with wrong input shape."""
    import pytest

    data = np.array([[0, 0, 0], [1, 1, 1]])

    masker = shap.maskers.Independent(data)

    # Call invariants with wrong shape
    with pytest.raises(shap.utils._exceptions.DimensionError):
        masker.invariants(np.array([1, 2]))  # Only 2 features instead of 3


def test_independent_masker_invariants():
    """Test invariants method for detecting unchanging features."""
    data = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]])

    masker = shap.maskers.Independent(data)

    # Test with matching data
    x = np.array([0, 1, 2])
    invariants = masker.invariants(x)

    # All features should be invariant (match all background samples)
    assert invariants.shape == (3, 3)
    assert np.all(invariants)


def test_partition_masker_with_dataframe_init():
    """Test Partition masker can be initialized with DataFrame."""
    import pandas as pd

    df = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [3.0, 4.0, 5.0], "z": [6.0, 7.0, 8.0]})

    # Use clustering=None to avoid clustering issues with small DataFrame
    masker = shap.maskers.Partition(df, clustering=None)

    # Should preserve feature names and shape
    assert hasattr(masker, "feature_names")
    assert masker.shape == (3, 3)


def test_independent_masker_no_clustering_or_partition():
    """Test Independent masker without clustering or partition."""
    data = np.random.randn(10, 3)

    masker = shap.maskers.Independent(data)

    # Both should be None
    assert masker.clustering is None
    assert masker.partition is None


def test_independent_masker_with_small_data():
    """Test Independent masker with data smaller than max_samples."""
    # Create small data that doesn't trigger sampling
    small_data = np.random.randn(5, 3)

    masker = shap.maskers.Independent(small_data, max_samples=100)

    # Should keep all data
    assert masker.data.shape[0] == 5
    assert masker.data.shape[1] == 3


def test_subsampling_warning_when_data_exceeds_max_samples(caplog):
    """Test that a warning is logged when background data is subsampled."""
    data = np.random.randn(200, 5)

    with caplog.at_level(logging.WARNING, logger="shap"):
        shap.maskers.Independent(data, max_samples=50)

    assert len(caplog.records) == 1
    assert "200" in caplog.records[0].message
    assert "max_samples=50" in caplog.records[0].message
