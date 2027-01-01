import numpy as np
import pandas as pd
import pytest

import shap
from shap.benchmark import SequentialMasker


def test_dataframe_argument_error_message():
    with pytest.raises(TypeError, match="DataFrame arguments don't iterate correctly"):
        SequentialMasker("keep", "positive", None, None, pd.DataFrame({"a": [1, 2]}))


@pytest.mark.parametrize(
    ("mask_type", "sort_order"), [("keep", "positive"), ("remove", "positive"), ("keep", "negative")]
)
def test_text_inputs_with_different_numbers_of_tokens(mask_type, sort_order):
    """Each text gives a curve of a different length; they must be interpolated, not stacked into one array."""
    texts = ["good movie", "a really very good and long movie overall", "bad film"]
    masker = shap.maskers.Text(r"\W+")

    def model(x):
        return np.array([s.split().count("good") / max(1, len(s.split())) for s in x], dtype=float)

    rng = np.random.default_rng(0)
    attributions = np.empty(len(texts), dtype=object)
    for i, text in enumerate(texts):
        attributions[i] = rng.normal(size=masker.shape(text)[1])

    result = SequentialMasker(mask_type, sort_order, masker, model, texts)(attributions, "random")

    assert result.metric == f"{mask_type} {sort_order}"
    assert result.curve_x.shape == result.curve_y.shape == (100,)
    assert np.isfinite(result.curve_y).all()
    assert np.isfinite(result.value)
