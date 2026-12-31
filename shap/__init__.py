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


_eager_env = os.environ.get("EAGER_IMPORT")
_eager_import = _eager_env not in (None, "", "0")

# lazy-loader 0.4 treats any non-empty value (including "0") as eager, and its eager mode cannot
# handle a missing matplotlib, so hide the variable from it in both of those cases
_hide_eager_env = _eager_env is not None and (not _eager_import or not _has_matplotlib())
if _hide_eager_env:
    del os.environ["EAGER_IMPORT"]
try:
    _lazy_getattr, _lazy_dir, _lazy_all = lazy.attach_stub(__name__, __file__)
finally:
    if _eager_env is not None:
        os.environ["EAGER_IMPORT"] = _eager_env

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
    # cache the result, which lazy-loader < 0.6 does not do for attributes
    value = globals()[name] = _lazy_getattr(name)
    return value


def __dir__() -> list[str]:
    return sorted({*__all__, "__version__"})


if _eager_import:
    for _attr in _lazy_all:
        globals()[_attr] = __getattr__(_attr)
    del _attr
