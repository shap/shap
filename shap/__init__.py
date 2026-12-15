import importlib.util
import os
import sys

import lazy_loader as lazy

try:
    # Version from setuptools-scm
    from ._version import version as __version__
except ImportError:
    # Expected when running locally without build
    __version__ = "0.0.0-not-built"

_no_matplotlib_warning = (
    "matplotlib is not installed so plotting is not available! Run `pip install matplotlib` to fix this."
)

_PLOT_FUNC_ATTRS = frozenset(
    {
        "bar_plot",
        "decision_plot",
        "dependence_plot",
        "embedding_plot",
        "force_plot",
        "getjs",
        "group_difference_plot",
        "heatmap_plot",
        "image_plot",
        "initjs",
        "monitoring_plot",
        "multioutput_decision_plot",
        "partial_dependence_plot",
        "save_html",
        "summary_plot",
        "text_plot",
        "violin_plot",
        "waterfall_plot",
    }
)


def unsupported(*args, **kwargs):
    raise ImportError(_no_matplotlib_warning)


class UnsupportedModule:
    def __getattribute__(self, item: str):
        raise ImportError(_no_matplotlib_warning)


def _has_matplotlib() -> bool:
    if "matplotlib" in sys.modules:
        return sys.modules["matplotlib"] is not None
    return importlib.util.find_spec("matplotlib") is not None


_eager_import = os.environ.get("EAGER_IMPORT", "") not in ("0", "")
if _eager_import and not _has_matplotlib():
    _prev_eager = os.environ.pop("EAGER_IMPORT")
    try:
        _lazy_getattr, _lazy_dir, _lazy_all = lazy.attach_stub(__name__, __file__)
    finally:
        os.environ["EAGER_IMPORT"] = _prev_eager
else:
    _lazy_getattr, _lazy_dir, _lazy_all = lazy.attach_stub(__name__, __file__)

__all__ = sorted({*_lazy_all, "GPUTreeExplainer"})


def __getattr__(name: str):
    if name in ("GPUTreeExplainer", "GPUTree"):
        from . import explainers

        return getattr(explainers, "GPUTreeExplainer")
    if name == "have_matplotlib":
        return _has_matplotlib()
    if name == "plots" and not _has_matplotlib():
        return UnsupportedModule()
    if name in _PLOT_FUNC_ATTRS and not _has_matplotlib():
        return unsupported
    return _lazy_getattr(name)


def __dir__() -> list[str]:
    return sorted({*__all__, "__version__"})


if _eager_import and not _has_matplotlib():
    for _attr in _lazy_all:
        if _attr == "plots":
            globals()["plots"] = UnsupportedModule()
        elif _attr in _PLOT_FUNC_ATTRS:
            globals()[_attr] = unsupported
        else:
            _lazy_getattr(_attr)
    del _attr
