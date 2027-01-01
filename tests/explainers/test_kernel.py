import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
import sklearn
from conftest import compare_numpy_outputs_against_baseline

import shap

from . import common


def sigm(x):
    return np.exp(x) / (1 + np.exp(x))


def test_null_model_small():
    """Test a small null model."""
    explainer = shap.KernelExplainer(lambda x: np.zeros(x.shape[0]), np.ones((2, 4)), nsamples=100)
    e = explainer.explain(np.ones((1, 4)))
    assert np.sum(np.abs(e)) < 1e-8


def test_null_model():
    """Test a larger null model."""
    explainer = shap.KernelExplainer(lambda x: np.zeros(x.shape[0]), np.ones((2, 10)), nsamples=100)
    e = explainer.explain(np.ones((1, 10)))
    assert np.sum(np.abs(e)) < 1e-8


def test_front_page_model_agnostic():
    """Test the ReadMe kernel expainer example."""
    # print the JS visualization code to the notebook
    shap.initjs()

    # train a SVM classifier
    X_train, X_test, Y_train, _ = sklearn.model_selection.train_test_split(
        *shap.datasets.iris(), test_size=0.1, random_state=0
    )
    svm = sklearn.svm.SVC(kernel="rbf", probability=True)
    svm.fit(X_train, Y_train)

    # use Kernel SHAP to explain test set predictions
    explainer = shap.KernelExplainer(svm.predict_proba, X_train, nsamples=100, link="logit")
    shap_values = explainer.shap_values(X_test)

    # plot the SHAP values for the Setosa output of the first instance
    # this is a multi output model so we index to get the zero-th output (Setosa)
    shap.force_plot(explainer.expected_value[0], shap_values[0, :, 0], X_test.iloc[0, :], link="logit")  # type: ignore[index]


def test_front_page_model_agnostic_rank():
    """Test the rank regularized explanation of the ReadMe example."""
    # print the JS visualization code to the notebook
    shap.initjs()

    # train a SVM classifier
    X_train, X_test, Y_train, _ = sklearn.model_selection.train_test_split(
        *shap.datasets.iris(), test_size=0.1, random_state=0
    )
    svm = sklearn.svm.SVC(kernel="rbf", probability=True)
    svm.fit(X_train, Y_train)

    # use Kernel SHAP to explain test set predictions
    explainer = shap.KernelExplainer(svm.predict_proba, X_train, nsamples=100, link="logit", l1_reg="rank(3)")
    shap_values = explainer.shap_values(X_test)

    # plot the SHAP values for the Setosa output of the first instance
    shap.force_plot(explainer.expected_value[0], shap_values[0, :, 0], X_test.iloc[0, :], link="logit")  # type: ignore[index]


def test_kernel_shap_with_call_method():
    """Test the __call__ method of the Kernel class"""
    # print the JS visualization code to the notebook
    shap.initjs()

    # train a SVM classifier
    X_train, X_test, Y_train, _ = sklearn.model_selection.train_test_split(
        *shap.datasets.iris(), test_size=0.1, random_state=0
    )
    svm = sklearn.svm.SVC(kernel="rbf", probability=True)
    svm.fit(X_train, Y_train)

    # use Kernel SHAP to explain test set predictions
    explainer = shap.KernelExplainer(svm.predict_proba, X_train, nsamples=100, link="logit")
    shap_values = explainer(X_test)

    # plot the SHAP values for the Versicolour output of the first instance
    shap.force_plot(shap_values[0, :, 1])

    outputs = svm.predict_proba(X_test)
    # Call sigm since we use logit link
    np.testing.assert_allclose(sigm(shap_values.values.sum(1) + explainer.expected_value), outputs)

    shap_values = explainer.shap_values(X_test)  # type: ignore[assignment]
    np.testing.assert_allclose(sigm(shap_values.sum(1) + explainer.expected_value), outputs)


def test_kernel_shap_with_dataframe(random_seed):
    """Test with a Pandas DataFrame."""
    rs = np.random.RandomState(random_seed)

    df_X = pd.DataFrame(rs.random((10, 3)), columns=list("abc"))
    df_X.index = pd.date_range("2018-01-01", periods=10, freq="D", tz="UTC")

    df_y = df_X.eval("a - 2 * b + 3 * c")
    df_y = df_y + rs.normal(0.0, 0.1, df_y.shape)

    linear_model = sklearn.linear_model.LinearRegression()
    linear_model.fit(df_X, df_y)

    explainer = shap.KernelExplainer(linear_model.predict, df_X, keep_index=True)
    _ = explainer.shap_values(df_X)


def test_kernel_shap_with_dataframe_explanation(random_seed):
    """Test with a Pandas DataFrame with Explanation API.

    The Explanation.data is supposed to be a numpy array in many parts of the code,
    e.g., scatter plot will fail if it is not converted from pandas df to ndarray.

    cf. GH #1625
    """
    rs = np.random.RandomState(random_seed)

    df_X = pd.DataFrame(rs.random((10, 3)), columns=list("abc"))
    df_y = df_X.eval("a - 2 * b + 3 * c")
    df_y = df_y + rs.normal(0.0, 0.1, df_y.shape)

    linear_model = sklearn.linear_model.LinearRegression()
    linear_model.fit(df_X, df_y)

    explainer = shap.KernelExplainer(linear_model.predict, df_X, keep_index=True)
    explanation = explainer(df_X)

    # this shouldn't throw an error
    shap.plots.scatter(explanation[:, "a"], show=False)


@pytest.mark.parametrize("keep_index", [False, True])
@pytest.mark.parametrize("multi_output", [False, True])
def test_kernel_dataframe_reordered_columns(keep_index, multi_output):
    """Features of X are matched to the background data by name, not position.

    cf. GH #3958
    """
    background = pd.DataFrame(np.random.RandomState(0).normal(size=(20, 3)), columns=list("abc"))
    X = pd.DataFrame([[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]], columns=list("abc"))
    X_reordered = X[["c", "a", "b"]]

    def model(x):
        values = x.to_numpy() if isinstance(x, pd.DataFrame) else x
        output = 5.0 * values[:, 1]  # only depends on "b"
        return np.column_stack((output, -output)) if multi_output else output

    explainer = shap.KernelExplainer(model, background, keep_index=keep_index)
    expected = explainer.shap_values(X, silent=True)[:, [2, 0, 1]]

    np.testing.assert_allclose(explainer.shap_values(X_reordered, silent=True), expected)

    explanation = explainer(X_reordered, silent=True)
    assert explanation.feature_names == ["c", "a", "b"]
    np.testing.assert_allclose(explanation.values, expected)
    np.testing.assert_allclose(explanation.data, X_reordered.to_numpy())


@pytest.mark.parametrize("feature_names", [["b", "a", "c"], ["A", "B", "C"]])
def test_kernel_feature_names_out_of_order(feature_names):
    """Alignment uses background columns independently of display feature_names.

    cf. GH #3958
    """
    background = pd.DataFrame(np.random.RandomState(0).normal(size=(20, 3)), columns=list("abc"))
    X = pd.DataFrame([[1.0, 2.0, 3.0]], columns=list("abc"))

    def model(x):
        return 5.0 * x[:, 1]

    expected = shap.KernelExplainer(model, background).shap_values(X, silent=True)
    explainer = shap.KernelExplainer(model, background, feature_names=feature_names)

    np.testing.assert_allclose(explainer.shap_values(X, silent=True), expected)
    explanation = explainer(X[["c", "a", "b"]], silent=True)
    np.testing.assert_allclose(explanation.values, expected[:, [2, 0, 1]])
    assert explanation.feature_names == ["c", "a", "b"]
    np.testing.assert_array_equal(explanation.data, X[["c", "a", "b"]].to_numpy())


@pytest.mark.parametrize("input_columns", ["ab", "xy", "abd", "abcd"])
def test_kernel_dataframe_mismatched_columns(input_columns):
    """Reject missing, replaced, or extra columns before explaining the input."""
    background = pd.DataFrame(np.ones((2, 3)), columns=list("abc"))
    explainer = shap.KernelExplainer(lambda x: x[:, 0], background)

    with pytest.raises(ValueError, match="same column names"):
        explainer.shap_values(pd.DataFrame(np.ones((1, len(input_columns))), columns=list(input_columns)))


def test_kernel_dataframe_duplicate_background_columns():
    background = pd.DataFrame(np.ones((2, 3)), columns=list("aab"))

    def model(x):
        pytest.fail("Duplicate background columns must be rejected before calling the model")

    with pytest.raises(ValueError, match="Background data must have unique column names"):
        shap.KernelExplainer(model, background)


@pytest.mark.parametrize("dataframe_background", [False, True])
@pytest.mark.parametrize("input_columns", ["aab", "abcc"])
def test_kernel_dataframe_duplicate_input_columns(dataframe_background, input_columns):
    background = np.ones((2, 3))
    if dataframe_background:
        background = pd.DataFrame(background, columns=list("abc"))
    explainer = shap.KernelExplainer(lambda x: x[:, 0], background)
    X = pd.DataFrame(np.ones((1, len(input_columns))), columns=list(input_columns))

    with pytest.raises(ValueError, match="X must have unique column names"):
        explainer.shap_values(X)


def test_kernel_shap_with_a1a_sparse_zero_background():
    """Test with a sparse matrix for the background."""
    X, y = shap.datasets.a1a()
    x_train, x_test, y_train, _ = sklearn.model_selection.train_test_split(X, y, test_size=0.01, random_state=0)
    linear_model = sklearn.linear_model.LinearRegression()
    linear_model.fit(x_train, y_train)

    _, cols = x_train.shape
    shape = 1, cols
    background = scipy.sparse.csr_matrix(shape, dtype=x_train.dtype)
    explainer = shap.KernelExplainer(linear_model.predict, background)
    explainer.shap_values(x_test)


def test_kernel_shap_with_a1a_sparse_nonzero_background():
    """Check with a sparse non zero background matrix."""
    np.set_printoptions(threshold=100000)

    X, y = shap.datasets.a1a()
    x_train, x_test, y_train, _ = sklearn.model_selection.train_test_split(X, y, test_size=0.01, random_state=0)
    linear_model = sklearn.linear_model.LinearRegression()
    linear_model.fit(x_train, y_train)
    # Calculate median of background data
    median_dense = sklearn.utils.sparsefuncs.csc_median_axis_0(x_train.tocsc())
    median = scipy.sparse.csr_matrix(median_dense)
    explainer = shap.KernelExplainer(linear_model.predict, median)
    shap_values = explainer.shap_values(x_test)

    def dense_to_sparse_predict(data):
        sparse_data = scipy.sparse.csr_matrix(data)
        return linear_model.predict(sparse_data)

    explainer_dense = shap.KernelExplainer(dense_to_sparse_predict, median_dense.reshape((1, len(median_dense))))
    x_test_dense = x_test.toarray()
    shap_values_dense = explainer_dense.shap_values(x_test_dense)
    # Validate sparse and dense result is the same
    assert np.allclose(shap_values, shap_values_dense, rtol=1e-02, atol=1e-01)


def test_kernel_shap_with_high_dim_sparse():
    """Verifies we can run on very sparse data produced from feature hashing."""
    # Skip test for Python versions below 3.9.17 and 3.10.12
    python_version = sys.version_info
    if python_version.major == 3 and python_version.minor == 9 and (python_version.micro < 17):
        pytest.skip(
            "Skipping test for Python 3.9 versions below 3.9.17. Loading the dataset will run into a tarfile error otherwise due to the missing filter keyword. See https://docs.python.org/3.9/library/tarfile.html#tarfile.TarFile.extractall"
        )
    elif python_version.major == 3 and python_version.minor == 10 and (python_version.micro < 12):
        pytest.skip(
            "Skipping test for Python 3.10 versions below 3.10.12. Loading the dataset will run into a tarfile error otherwise due to missing filter keyword. See https://docs.python.org/3.10/library/tarfile.html#tarfile.TarFile.extractall"
        )

    remove = ("headers", "footers", "quotes")
    categories = [
        "alt.atheism",
        "talk.religion.misc",
        "comp.graphics",
        "sci.space",
    ]
    ngroups = sklearn.datasets.fetch_20newsgroups(
        subset="train", categories=categories, shuffle=True, random_state=42, remove=remove
    )
    x_train, x_test, y_train, _ = sklearn.model_selection.train_test_split(
        ngroups.data, ngroups.target, test_size=0.01, random_state=42
    )
    vectorizer = sklearn.feature_extraction.text.HashingVectorizer(
        stop_words="english", alternate_sign=False, n_features=2**16
    )
    x_train = vectorizer.transform(x_train)
    x_test = vectorizer.transform(x_test)
    # Fit a linear regression model
    linear_model = sklearn.linear_model.LinearRegression()
    linear_model.fit(x_train, y_train)
    _, cols = x_train.shape
    shape = 1, cols
    background = scipy.sparse.csr_matrix(shape, dtype=x_train.dtype)
    explainer = shap.KernelExplainer(linear_model.predict, background)
    _ = explainer.shap_values(x_test)


def test_kernel_sparse_vs_dense_multirow_background():
    """Mix sparse and dense matrix values."""
    # train a logistic regression classifier
    X_train, X_test, Y_train, _ = sklearn.model_selection.train_test_split(
        *shap.datasets.iris(), test_size=0.1, random_state=0
    )
    lr = sklearn.linear_model.LogisticRegression(solver="lbfgs")
    lr.fit(X_train, Y_train)

    # use Kernel SHAP to explain test set predictions with dense data
    explainer = shap.KernelExplainer(lr.predict_proba, X_train, nsamples=100, link="logit", l1_reg="rank(3)")
    shap_values = explainer.shap_values(X_test)

    X_sparse_train = scipy.sparse.csr_matrix(X_train)
    X_sparse_test = scipy.sparse.csr_matrix(X_test)

    lr_sparse = sklearn.linear_model.LogisticRegression(solver="lbfgs")
    lr_sparse.fit(X_sparse_train, Y_train)

    # use Kernel SHAP again but with sparse data
    sparse_explainer = shap.KernelExplainer(
        lr.predict_proba, X_sparse_train, nsamples=100, link="logit", l1_reg="rank(3)"
    )
    sparse_shap_values = sparse_explainer.shap_values(X_sparse_test)

    assert np.allclose(shap_values, sparse_shap_values, rtol=1e-05, atol=1e-05)

    # Use sparse evaluation examples with dense background
    sparse_sv_dense_bg = explainer.shap_values(X_sparse_test)
    assert np.allclose(shap_values, sparse_sv_dense_bg, rtol=1e-05, atol=1e-05)


def test_linear(random_seed):
    """Tests that KernelExplainer returns the correct result when the model is linear.

    (as per corollary 1 of https://arxiv.org/abs/1705.07874)
    """
    rs = np.random.RandomState(random_seed)
    x = rs.normal(size=(200, 3), scale=1)

    # a linear model
    def f(x):
        return x[:, 0] + 2.0 * x[:, 1]

    explainer = shap.KernelExplainer(f, x)
    explanation = explainer(x, l1_reg="num_features(2)", silent=True)
    phi = explanation.values
    assert phi.shape == x.shape

    # corollary 1
    expected = (x - x.mean(0)) * np.array([1.0, 2.0, 0.0])

    np.testing.assert_allclose(expected, phi, rtol=1e-3)


def test_non_numeric():
    """Test using non-numeric data."""
    # create dummy data
    X = np.array([["A", "0", "0"], ["A", "1", "0"], ["B", "0", "0"], ["B", "1", "0"], ["A", "1", "0"]])
    y = np.array([0, 1, 2, 3, 4])

    # build and train the pipeline
    pipeline = sklearn.pipeline.Pipeline(
        [("oneHotEncoder", sklearn.preprocessing.OneHotEncoder()), ("linear", sklearn.linear_model.LinearRegression())]
    )
    pipeline.fit(X, y)

    # use KernelExplainer
    explainer = shap.KernelExplainer(pipeline.predict, X, nsamples=100)
    shap_values = explainer.explain(X[0, :].reshape(1, -1))

    assert np.abs(explainer.expected_value + shap_values.sum(0) - pipeline.predict(X[0, :].reshape(1, -1))[0]) < 1e-4
    assert shap_values[2] == 0

    # tests for shap.KernelExplainer.not_equal
    assert shap.KernelExplainer.not_equal(0, 0) == shap.KernelExplainer.not_equal("0", "0")
    assert shap.KernelExplainer.not_equal(0, 1) == shap.KernelExplainer.not_equal("0", "1")
    assert shap.KernelExplainer.not_equal(0, np.nan) == shap.KernelExplainer.not_equal("0", np.nan)
    assert shap.KernelExplainer.not_equal(0, np.nan) == shap.KernelExplainer.not_equal("0", None)
    assert shap.KernelExplainer.not_equal(np.nan, 0) == shap.KernelExplainer.not_equal(np.nan, "0")
    assert shap.KernelExplainer.not_equal(np.nan, 0) == shap.KernelExplainer.not_equal(None, "0")
    assert shap.KernelExplainer.not_equal("ab", "bc")
    assert not shap.KernelExplainer.not_equal("ab", "ab")
    assert shap.KernelExplainer.not_equal(pd.Timestamp("2017-01-01T12"), pd.Timestamp("2017-01-01T13"))
    assert not shap.KernelExplainer.not_equal(pd.Timestamp("2017-01-01T12"), pd.Timestamp("2017-01-01T12"))
    assert shap.KernelExplainer.not_equal(pd.Timestamp("2017-01-01T12"), pd.Timestamp("2017-01-01T13"))
    assert shap.KernelExplainer.not_equal(pd.Period("4Q2005"), pd.Period("3Q2005"))
    assert not shap.KernelExplainer.not_equal(pd.Period("4Q2005"), pd.Period("4Q2005"))
    # numbers within np.allclose's default tolerances still differ
    assert shap.KernelExplainer.not_equal(1.7e9, 1.7e9 + 1)
    assert shap.KernelExplainer.not_equal(np.array([5e-9]), np.array([[5e-9], [6e-9]]))
    assert not shap.KernelExplainer.not_equal(np.array([5e-9, np.nan]), np.array([[5e-9, np.nan]]))
    # integers above 2**53, which float64 cannot tell apart
    assert shap.KernelExplainer.not_equal(2**53 + 1, 2**53)
    assert shap.KernelExplainer.not_equal(np.array([2**53 + 1]), np.array([[2**53]]))
    assert shap.KernelExplainer.not_equal(np.array([2**53 + 1]), np.array([[float(2**53)]]))
    assert not shap.KernelExplainer.not_equal(np.array([2**53]), np.array([[float(2**53)]]))


def test_kernel_duplicate_sparse_entries_do_not_hide_an_empty_row():
    """Two stored values in the first row must not count as two nonzero rows."""
    background = scipy.sparse.csr_matrix(([1.0, 1.0], [0, 0], [0, 2, 2]), shape=(2, 1))
    x = scipy.sparse.lil_matrix([[2.0]])

    def model(data):
        return np.asarray(data.sum(axis=1)).ravel()

    explainer = shap.KernelExplainer(model, background)
    np.testing.assert_array_equal(explainer.varying_groups(x), [0])
    # The prediction is 2 and the mean of the two background predictions is 1.
    np.testing.assert_allclose(explainer.shap_values(x), [[1.0]])
    np.testing.assert_array_equal(background.indptr, [0, 2, 2])
    np.testing.assert_array_equal(background.data, [1.0, 1.0])


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("x_value", [1.5, 1 - 5e-9])
def test_kernel_integer_background_keeps_float_instance_values(sparse, x_value):
    """The values of a float instance are not truncated to the dtype of an integer background."""
    background = np.array([[1, 1]], dtype=np.int64)
    x = np.array([[x_value, x_value]])
    if sparse:
        background, x = scipy.sparse.csr_matrix(background), scipy.sparse.csr_matrix(x)

    def model(data):
        return np.asarray(data @ np.array([1e9, 0.0])).ravel()

    shap_values = shap.KernelExplainer(model, background).shap_values(x, l1_reg=0)
    np.testing.assert_allclose(shap_values, [[1e9 * (x_value - 1), 0]], atol=1e-3)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("integer_background", [True, False])
def test_kernel_large_integer_values_survive_dtype_promotion(sparse, integer_background):
    """Promoting int64 and float64 to float64 must not round integers above 2**53.

    The synthetic rows mix background and instance values. With a float64 buffer the
    background value 2**53 + 1 below was stored as 2**53, so the model saw an even
    first feature in every synthetic row while the expected value used the original
    odd value, and the irrelevant second feature was given half the effect.
    """
    large = np.array([[2**53 + 1, 0]], dtype=np.int64)
    small = np.array([[0.0, 1.0]])
    background, x = (large, small) if integer_background else (small, large)
    if sparse:
        background, x = scipy.sparse.csr_matrix(background), scipy.sparse.csr_matrix(x)

    def model(data):
        if scipy.sparse.issparse(data):
            data = data.toarray()
        return np.array([int(row[0]) % 2 for row in np.asarray(data)], dtype=float)

    shap_values = shap.KernelExplainer(model, background).shap_values(x, l1_reg=0)
    # Only the first feature affects the model, and it flips its parity
    expected = [[-1.0, 0.0]] if integer_background else [[1.0, 0.0]]
    np.testing.assert_allclose(shap_values, expected)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("integer_background", [True, False])
def test_kernel_mixed_integer_float_keeps_result_dtype_when_exact(sparse, integer_background):
    """Mixed int64 and float64 inputs that float64 represents exactly keep float64 rows.

    Promoting every such mix to extended precision fed models a dtype they
    never saw in the background or the instance; np.linalg.det, for example,
    rejects float128. Sparse inputs also stopped being sparse on platforms
    where longdouble is no wider than float64.
    """
    background = np.array([[1, 0, 0, 1]], dtype=np.int64 if integer_background else float)
    x = np.array([[2, 0, 0, 2]], dtype=float if integer_background else np.int64)
    if sparse:
        background, x = scipy.sparse.csr_matrix(background), scipy.sparse.csr_matrix(x)

    seen = []

    def model(data):
        seen.append((scipy.sparse.issparse(data), np.dtype(data.dtype)))
        dense = data.toarray() if scipy.sparse.issparse(data) else np.asarray(data)
        return np.linalg.det(dense.reshape(-1, 2, 2))

    shap_values = shap.KernelExplainer(model, background).shap_values(x, l1_reg=0)
    # det goes from 1 to 4, and the two varying features contribute equally
    np.testing.assert_allclose(shap_values, [[1.5, 0, 0, 1.5]])
    assert seen
    assert all(is_sparse == sparse for is_sparse, _ in seen)
    assert all(dtype in (np.dtype(np.int64), np.dtype(np.float64)) for _, dtype in seen)


def test_kernel_sparse_integer_background_stays_sparse_when_exact():
    """A wide sparse int64 background with a float instance does not densify.

    The dense object fallback tiled the whole background, so memory scaled
    with nsamples * rows * columns instead of the stored entries, even when
    every integer value was small enough for float64.
    """
    background = scipy.sparse.csr_matrix(([1, 1], [0, 99_999], [0] + [2] * 10), shape=(10, 100_000), dtype=np.int64)
    x = scipy.sparse.csr_matrix(([2.0, 2.0], [0, 99_999], [0, 2]), shape=(1, 100_000))

    seen = []

    def model(data):
        seen.append((scipy.sparse.issparse(data), np.dtype(data.dtype)))
        return np.asarray(data.sum(axis=1)).ravel()

    explainer = shap.KernelExplainer(model, background)
    shap_values = explainer.shap_values(x, l1_reg=0)
    # The background mean is 0.2 and the instance sums to 4, split equally
    # between the two varying features
    expected = np.zeros((1, 100_000))
    expected[0, [0, 99_999]] = 1.9
    np.testing.assert_allclose(shap_values, expected)
    assert scipy.sparse.issparse(explainer.synth_data)
    assert explainer.synth_data.dtype == np.float64
    # Two samples over ten background rows, with two varying columns
    assert explainer.synth_data.nnz <= 40
    assert seen
    assert all(is_sparse for is_sparse, _ in seen)
    assert all(dtype in (np.dtype(np.int64), np.dtype(np.float64)) for _, dtype in seen)


def test_kernel_explainer_with_tensors():
    # GH 3492
    tf = pytest.importorskip("tensorflow")
    tf.compat.v1.disable_eager_execution()

    X, _ = sklearn.datasets.make_classification(100, 6)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(10, input_shape=(6,), activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy")
    explainer = shap.KernelExplainer(model, X)
    explainer.shap_values(X[:1])


def test_kernel_multiclass_single_row():
    """Check a multi-input scenario."""
    X, y = shap.datasets.iris()

    lr = sklearn.linear_model.LogisticRegression(solver="lbfgs")
    lr.fit(X, y)
    pred = lr.predict_proba(X.iloc[[0], :])

    explainer = shap.KernelExplainer(lr.predict_proba, X)
    shap_values = explainer(X.iloc[0, :])
    np.testing.assert_allclose(shap_values.values.sum(0) + explainer.expected_value, pred.squeeze(), atol=1e-04)


def test_kernel_multiclass_multiple_rows():
    """Check a multi-input scenario."""
    X, y = shap.datasets.iris()

    lr = sklearn.linear_model.LogisticRegression(solver="lbfgs")
    lr.fit(X, y)
    pred = lr.predict_proba(X.iloc[[0, 1], :])

    explainer = shap.KernelExplainer(lr.predict_proba, X)
    shap_values = explainer(X.iloc[[0, 1], :])
    np.testing.assert_allclose(shap_values.values.sum(1) + explainer.expected_value, pred, atol=1e-04)


@pytest.mark.parametrize("nsamples", [3, 5, 10, 100])
def test_kernel_logits_zeros_ones_probs(nsamples):
    # GH 3912
    iris = sklearn.datasets.load_iris(as_frame=True)
    X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
        iris.data, iris.target, test_size=0.1, random_state=42
    )
    background_data = X_train.sample(10, random_state=42)

    rf = sklearn.ensemble.RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)

    X_test_sampled = X_test[:nsamples]

    explainer = shap.KernelExplainer(
        model=rf.predict_proba,
        data=background_data,
        keep_index=True,
        link="logit",
    )
    shap_values = explainer(X_test_sampled)
    pred = rf.predict_proba(X_test_sampled)

    np.testing.assert_allclose(sigm(shap_values.values.sum(1) + explainer.expected_value), pred, atol=1e-04)


@pytest.mark.parametrize("dt", [bool, object])
def test_explainer_non_number_dtype(dt):
    seed = 45479
    rng = np.random.default_rng(seed)
    X = rng.choice([True, False], size=(15, 8)).astype(dt)
    y = rng.choice([True, False], size=(15,)).astype(float)
    rf = sklearn.ensemble.RandomForestClassifier(random_state=seed)
    rf.fit(X, y)
    explainer = shap.KernelExplainer(model=rf.predict_proba, data=X, random_state=seed)
    shap_values = explainer(X)
    np.testing.assert_allclose(shap_values.values.max(), 0.26548, rtol=1e-2)


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_serialization():
    model, data = common.basic_sklearn_scenario()
    return common.test_serialization(shap.explainers.KernelExplainer, model.predict, data, data)
