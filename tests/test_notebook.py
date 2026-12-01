"""Runs the whole notebook top to bottom in a fresh kernel. Slow (~1 min): pytest -m slow"""
from pathlib import Path

import pytest

from conftest import ROOT

NOTEBOOK = ROOT / "notebooks" / "TrafficSense.ipynb"


@pytest.fixture
def preserve_artifacts():
    """The notebook saves the model and reports; restore the shipped versions afterwards
    so running the tests can never silently replace them."""
    import shutil, tempfile
    keep = [ROOT / "models", ROOT / "reports"]
    backup = Path(tempfile.mkdtemp())
    for d in keep:
        if d.exists():
            shutil.copytree(d, backup / d.name)
    yield
    for d in keep:
        if (backup / d.name).exists():
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(backup / d.name, d)
    shutil.rmtree(backup)


@pytest.mark.slow
def test_notebook_runs_top_to_bottom(real_raw, preserve_artifacts, monkeypatch):
    # `import streamlit` (tests/test_streamlit_app.py) sets MPLBACKEND=Agg process-wide; the kernel
    # would inherit it and draw no inline figures.
    monkeypatch.delenv("MPLBACKEND", raising=False)
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    # executes in memory; the .ipynb on disk is not modified, models/ and reports/ are restored
    nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    assert not errors
    images = sum("image/png" in o.get("data", {}) for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert images >= 5
