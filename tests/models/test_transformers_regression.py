from types import SimpleNamespace

import numpy as np

from shap.models import TransformersPipeline


class RegressionPipeline:
    def __init__(self):
        config = SimpleNamespace(label2id={"LABEL_0": 0}, id2label={0: "LABEL_0"})
        self.model = SimpleNamespace(config=config)

    def __call__(self, texts):
        scores = {"low": -2.5, "high": 7.0}
        return [{"label": "LABEL_0", "score": scores[text]} for text in texts]


def test_transformers_pipeline_preserves_regression_scores():
    model = TransformersPipeline(RegressionPipeline())
    np.testing.assert_allclose(model(["low", "high"]), [[-2.5], [7.0]])
