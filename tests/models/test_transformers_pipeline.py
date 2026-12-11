"""Unit tests for the TransformersPipeline model wrapper."""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.special

from shap.models import TransformersPipeline


def _make_dummy_pipeline(multi_label=True):
    config = SimpleNamespace(
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
    )
    model = SimpleNamespace(config=config)

    def pipeline(strings):
        results = []
        for s in strings:
            score_pos = 0.8 if "good" in s else 0.2
            score_neg = 1.0 - score_pos
            if multi_label:
                results.append(
                    [
                        {"label": "NEGATIVE", "score": score_neg},
                        {"label": "POSITIVE", "score": score_pos},
                    ]
                )
            else:
                results.append({"label": "POSITIVE", "score": score_pos})
        return results

    pipeline.model = model
    return pipeline


def test_transformers_pipeline_init_and_call():
    """TransformersPipeline formats pipeline dict outputs into a 2D numpy array."""
    pipe = _make_dummy_pipeline(multi_label=True)
    wrapped = TransformersPipeline(pipe, rescale_to_logits=False)

    assert wrapped.output_shape == (2,)
    assert wrapped.output_names == ["NEGATIVE", "POSITIVE"]

    out = wrapped(["this is good", "this is bad"])
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out, [[0.2, 0.8], [0.8, 0.2]])


def test_transformers_pipeline_single_dict_and_logit_rescaling():
    """TransformersPipeline handles single-dict items and logit rescaling."""
    pipe = _make_dummy_pipeline(multi_label=False)
    wrapped = TransformersPipeline(pipe, rescale_to_logits=True)

    out = wrapped(["good movie"])
    assert out.shape == (1, 2)
    assert out[0, 0] == 0.0
    assert np.isclose(out[0, 1], scipy.special.logit(0.8))


def test_transformers_pipeline_rejects_single_string():
    """Passing a single string instead of a list raises AssertionError."""
    pipe = _make_dummy_pipeline()
    wrapped = TransformersPipeline(pipe)

    with pytest.raises(AssertionError, match="expects a list of strings"):
        wrapped("single string")
