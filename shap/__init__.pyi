import typing

from . import (
    actions,
    datasets,
    explainers,
    links,
    maskers,
    models,
    plots,
    utils,
)
from ._explanation import Cohorts, Explanation
from .actions._optimizer import ActionOptimizer
from .explainers import other
from .explainers._additive import AdditiveExplainer
from .explainers._coalition import CoalitionExplainer
from .explainers._deep import DeepExplainer
from .explainers._exact import ExactExplainer
from .explainers._explainer import Explainer
from .explainers._gradient import GradientExplainer
from .explainers._kernel import KernelExplainer
from .explainers._linear import LinearExplainer
from .explainers._partition import PartitionExplainer
from .explainers._permutation import PermutationExplainer
from .explainers._sampling import SamplingExplainer
from .explainers._tree import TreeExplainer
from .plots._legacy import (
    bar_plot,
    decision_plot,
    dependence_plot,
    embedding_plot,
    force_plot,
    getjs,
    group_difference_plot,
    heatmap_plot,
    image_plot,
    initjs,
    monitoring_plot,
    multioutput_decision_plot,
    partial_dependence_plot,
    save_html,
    summary_plot,
    text_plot,
    violin_plot,
    waterfall_plot,
)
from .utils import approximate_interactions, sample
from .utils._legacy import kmeans

__version__: str
have_matplotlib: bool
GPUTreeExplainer: typing.Any
GPUTree: typing.Any  # alias of GPUTreeExplainer

__all__ = [
    "ActionOptimizer",
    "AdditiveExplainer",
    "CoalitionExplainer",
    "Cohorts",
    "DeepExplainer",
    "ExactExplainer",
    "Explainer",
    "Explanation",
    "GPUTreeExplainer",
    "GradientExplainer",
    "KernelExplainer",
    "LinearExplainer",
    "PartitionExplainer",
    "PermutationExplainer",
    "SamplingExplainer",
    "TreeExplainer",
    "actions",
    "approximate_interactions",
    "bar_plot",
    "datasets",
    "decision_plot",
    "dependence_plot",
    "embedding_plot",
    "explainers",
    "force_plot",
    "getjs",
    "group_difference_plot",
    "heatmap_plot",
    "image_plot",
    "initjs",
    "kmeans",
    "links",
    "maskers",
    "models",
    "monitoring_plot",
    "multioutput_decision_plot",
    "other",
    "partial_dependence_plot",
    "plots",
    "sample",
    "save_html",
    "summary_plot",
    "text_plot",
    "utils",
    "violin_plot",
    "waterfall_plot",
]
