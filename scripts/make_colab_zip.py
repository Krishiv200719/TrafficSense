"""Build dist/TrafficSense_colab.zip: the project (code, data, saved model, notebook, reports)
without virtualenvs, caches or macOS metadata (__MACOSX, ._*, .DS_Store).

    python scripts/make_colab_zip.py
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["README.md", "REPORT.md", "pyproject.toml", "requirements.txt", "requirements-colab.txt", "pytest.ini",
           "data", "models", "notebooks", "reports", "scripts", "tests", "trafficsense"]
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", "__MACOSX", ".venv", "dist"}


def is_junk(path: Path) -> bool:
    return (any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts)
            or path.name.startswith("._") or path.name == ".DS_Store")


def build(out: Path = ROOT / "dist" / "TrafficSense_colab.zip") -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for item in INCLUDE:
        p = ROOT / item
        files += [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    files = [f for f in files if not is_junk(f.relative_to(ROOT))]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, Path("TrafficSense") / f.relative_to(ROOT))
    return out


if __name__ == "__main__":
    path = build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "TrafficSense_colab.zip")
    with zipfile.ZipFile(path) as z:
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(z.namelist())} files)")
