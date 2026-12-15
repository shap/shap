"""Tests for SPEC 1 lazy submodule loading via lazy_loader."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_python(code: str, *, eager: bool | None = False) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if eager is None:
        env.pop("EAGER_IMPORT", None)
    else:
        env["EAGER_IMPORT"] = "1" if eager else "0"
    return subprocess.run(
        [sys.executable, "-P", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def test_lazy_import_does_not_load_heavy_modules():
    code = """
import sys
import shap

unloaded = [
    "matplotlib",
    "matplotlib.pyplot",
    "numpy",
    "pandas",
    "scipy",
    "scipy.sparse",
    "sklearn",
    "shap._explanation",
    "shap.actions",
    "shap.datasets",
    "shap.explainers",
    "shap.links",
    "shap.maskers",
    "shap.models",
    "shap.plots",
    "shap.utils",
]
loaded = [mod for mod in unloaded if mod in sys.modules]
assert not loaded, f"Unexpectedly loaded on `import shap`: {loaded}"
assert isinstance(shap.__version__, str) and len(shap.__version__) > 0
"""
    _run_python(code, eager=False)


def test_dir_contains_public_api_without_triggering_imports():
    code = """
import sys
import shap

names = dir(shap)
for symbol in shap.__all__:
    assert symbol in names, f"{symbol!r} missing from dir(shap)"
assert "__version__" in names
assert "shap.explainers" not in sys.modules
assert "shap.plots" not in sys.modules
assert "matplotlib" not in sys.modules
"""
    _run_python(code, eager=False)


def test_all_public_symbols_resolve_lazily():
    code = """
import shap

for symbol in shap.__all__:
    if symbol == "GPUTreeExplainer":
        try:
            obj = getattr(shap, symbol)
            assert obj is not None
        except ImportError as exc:
            assert "accelerator backend" in str(exc)
        continue
    obj = getattr(shap, symbol)
    assert obj is not None, f"shap.{symbol} resolved to None"
    assert symbol in shap.__dict__, f"shap.{symbol} was not cached on shap"

assert shap.bar_plot is shap.plots._bar.bar_legacy
assert shap.summary_plot is shap.plots._beeswarm.summary_legacy
assert shap.decision_plot is shap.plots._decision.decision
assert shap.multioutput_decision_plot is shap.plots._decision.multioutput_decision
assert shap.embedding_plot is shap.plots._embedding.embedding
assert shap.force_plot is shap.plots._force.force
assert shap.getjs is shap.plots._force.getjs
assert shap.initjs is shap.plots._force.initjs
assert shap.save_html is shap.plots._force.save_html
assert shap.group_difference_plot is shap.plots._group_difference.group_difference
assert shap.heatmap_plot is shap.plots._heatmap.heatmap
assert shap.image_plot is shap.plots._image.image
assert shap.monitoring_plot is shap.plots._monitoring.monitoring
assert shap.partial_dependence_plot is shap.plots._partial_dependence.partial_dependence
assert shap.dependence_plot is shap.plots._scatter.dependence_legacy
assert shap.text_plot is shap.plots._text.text
assert shap.violin_plot is shap.plots._violin.violin
assert shap.waterfall_plot is shap.plots._waterfall.waterfall

try:
    _ = shap.not_a_real_shap_attribute
except AttributeError:
    pass
else:
    raise AssertionError("Expected AttributeError for unknown attribute")
"""
    _run_python(code, eager=False)


def test_eager_import_loads_all_submodules():
    code = """
import sys
import shap

expected_submodules = [
    "shap._explanation",
    "shap.actions",
    "shap.datasets",
    "shap.explainers",
    "shap.explainers.other",
    "shap.links",
    "shap.maskers",
    "shap.models",
    "shap.plots",
    "shap.utils",
]
for mod in expected_submodules:
    assert mod in sys.modules, f"{mod} not eagerly imported"

for symbol in shap.__all__:
    if symbol == "GPUTreeExplainer":
        continue
    assert symbol in shap.__dict__, f"shap.{symbol} not eagerly loaded"
"""
    _run_python(code, eager=True)


@pytest.mark.parametrize("eager", [False, True])
def test_missing_matplotlib_fallback(eager):
    code = """
import sys

sys.modules["matplotlib"] = None

import shap

assert shap.have_matplotlib is False
assert isinstance(shap.plots, shap.UnsupportedModule)

try:
    _ = shap.plots.bar
except ImportError as exc:
    assert "matplotlib is not installed" in str(exc)
else:
    raise AssertionError("Expected ImportError accessing shap.plots.bar")

assert shap.bar_plot is shap.unsupported
try:
    shap.bar_plot()
except ImportError as exc:
    assert "matplotlib is not installed" in str(exc)
else:
    raise AssertionError("Expected ImportError calling shap.bar_plot()")

assert shap.Explanation is not None
assert shap.LinearExplainer is not None
"""
    _run_python(code, eager=eager)


def test_stub_all_matches_runtime_all():
    import shap

    stub_path = Path(shap.__file__).with_suffix(".pyi")
    assert stub_path.exists(), f"Missing stub file: {stub_path}"

    tree = ast.parse(stub_path.read_text(encoding="utf-8"))
    stub_all = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            stub_all = ast.literal_eval(node.value)
            break

    assert stub_all is not None, "__all__ not found in shap/__init__.pyi"
    assert stub_all == shap.__all__
