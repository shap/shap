import numpy as np


def _check_additivity(explainer, model_output_values, output_phis, model_output_ranks):
    TOLERANCE = 1e-2

    assert len(explainer.expected_value) == model_output_values.shape[1], (
        "Length of expected values and model outputs does not match."
    )

    predictions = np.asarray(model_output_values)
    expected_values = np.asarray(explainer.expected_value)
    rows = np.arange(predictions.shape[0])

    # A rank can refer to a different output for each sample.
    for columns, phis in zip(model_output_ranks.T, output_phis, strict=True):
        diffs = predictions[rows, columns] - expected_values[columns]
        if not explainer.multi_input:
            phis = [phis]
        for phi in phis:
            diffs = diffs - phi.sum(axis=tuple(range(1, phi.ndim)))

        maxdiff = np.abs(diffs).max()

        assert maxdiff < TOLERANCE, (
            "The SHAP explanations do not sum up to the model's output! This is either because of a "
            "rounding error or because an operator in your computation graph was not fully supported. If "
            "the sum difference of %f is significant compared to the scale of your model outputs, please post "
            f"as a github issue, with a reproducible example so we can debug it. Used framework: {explainer.framework} - Max. diff: {maxdiff} - Tolerance: {TOLERANCE}"
        )
