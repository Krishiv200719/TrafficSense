"""Colab packaging and the notebook's setup cell, exercised offline in a clean folder."""
import re
import subprocess
import sys
import zipfile

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import make_colab_zip  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "TrafficSense.ipynb"


def _pin(path, package):
    m = re.search(rf"^{package}==([\w.]+)", (ROOT / path).read_text(), re.M)
    return m.group(1) if m else None


def test_colab_requirements_pin_the_model_sklearn_version():
    joblib = pytest.importorskip("joblib")
    model = ROOT / "models" / "trafficsense.joblib"
    if not model.exists():
        pytest.skip("no saved model")
    saved = joblib.load(model)["sklearn_version"]
    assert _pin("requirements-colab.txt", "scikit-learn") == saved == _pin("requirements.txt", "scikit-learn")
    for pkg in ["numpy", "pandas", "matplotlib", "seaborn", "joblib", "ipywidgets"]:
        assert re.search(rf"^{pkg}\b", (ROOT / "requirements-colab.txt").read_text(), re.M), pkg


@pytest.mark.parametrize("path, junk", [
    ("__MACOSX/TrafficSense/._x.py", True), ("trafficsense/._data.py", True), ("notebooks/.DS_Store", True),
    (".venv/lib/x.py", True), ("trafficsense/__pycache__/a.pyc", True), ("trafficsense.egg-info/PKG-INFO", True),
    ("trafficsense/data.py", False), ("data/raw/Metro_Interstate_Traffic_Volume.csv.gz", False),
])
def test_zip_filter(path, junk):
    from pathlib import Path
    assert make_colab_zip.is_junk(Path(path)) is junk


@pytest.fixture(scope="module")
def colab_zip(tmp_path_factory):
    out = make_colab_zip.build(tmp_path_factory.mktemp("dist") / "TrafficSense_colab.zip")
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    for required in ["trafficsense/__init__.py", "trafficsense/app.py", "requirements-colab.txt", "pyproject.toml",
                     "data/raw/Metro_Interstate_Traffic_Volume.csv.gz", "models/trafficsense.joblib",
                     "notebooks/TrafficSense.ipynb"]:
        assert f"TrafficSense/{required}" in names, required
    assert not [n for n in names if "__MACOSX" in n or "/._" in n or ".DS_Store" in n or ".venv" in n
                or "__pycache__" in n]
    return out


def _setup_cell_source():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c.source for c in nb.cells if c.cell_type == "code" and "Setup: run this cell first" in c.source]
    assert len(cells) == 1
    assert "/Users/" not in cells[0]  # no developer-specific absolute paths
    return cells[0]


def test_setup_cell_unpacks_zip_and_makes_project_usable(colab_zip, tmp_path):
    """Simulates a fresh Colab /content folder: only the notebook's setup cell and an uploaded zip
    (with macOS metadata added, as Finder would) - no project on sys.path, run from another folder."""
    content = tmp_path / "content"
    content.mkdir()
    dirty = content / "TrafficSense_colab.zip"
    with zipfile.ZipFile(colab_zip) as src, zipfile.ZipFile(dirty, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item))
        dst.writestr("__MACOSX/TrafficSense/._README.md", b"\x00\x05\x16\x07")
        dst.writestr("TrafficSense/trafficsense/._junk.py", b"\x00")
    check = """
import json, datetime as dt
from trafficsense.predict import load_bundle, predict, EXAMPLE_RECORDS
import trafficsense
assert Path(trafficsense.__file__).resolve().is_relative_to(Path.cwd().resolve()), trafficsense.__file__
b = load_bundle(ROOT / "models" / "trafficsense.joblib")
out = predict(EXAMPLE_RECORDS, b)
print("RESULT", json.dumps({"root": str(ROOT), "vol": out.predicted_volume.tolist()}))
"""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONNOUSERSITE": "1"}
    # -I: isolated mode, so neither the project folder nor an installed copy can leak in via PYTHONPATH/cwd
    code = "import sys\nsys.path = [p for p in sys.path if 'site-packages' in p or 'lib/python' in p]\n"
    res = subprocess.run([sys.executable, "-I", "-c", code + _setup_cell_source() + "\n" + check],
                         cwd=content, capture_output=True, text=True, env=env, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "Colab: False | dataset present: True" in res.stdout
    line = next(l for l in res.stdout.splitlines() if l.startswith("RESULT"))
    assert '"vol": [5783, 388, 2745]' in line
    extracted = content / "TrafficSense"
    assert (extracted / "trafficsense" / "__init__.py").is_file()
    assert not (content / "__MACOSX").exists()
    assert not list(extracted.rglob("._*"))
