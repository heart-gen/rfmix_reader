# Configuration file for the Sphinx documentation builder.
from __future__ import annotations

import pathlib, sys
from datetime import datetime, timezone

# -------------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if SRC.is_dir():
    sys.path.insert(0, str(SRC))  # support src/ layout
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # allow direct package layout

# -------------------------------------------------------------------------
# Project metadata no import
# -------------------------------------------------------------------------
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # local fallback if needed
    import tomli as tomllib  # type: ignore

project = "rfmix-reader"  # default; will be overwritten if found in pyproject
author = "Kynon J.M. Benjamin"
_meta = {}
try:
    with open(ROOT / "pyproject.toml", "rb") as f:
        _meta = tomllib.load(f).get("project", {})
        project = _meta.get("name", project) or project
        a = _meta.get("authors", [])
        a_names = [x.get("name", "") for x in a if isinstance(x, dict)]
        author = ", ".join([n for n in a_names if n]) or author
except Exception:
    pass

# Version: prefer installed distribution; fall back to pyproject version
def _read_version() -> str:
    from importlib.metadata import version as _v, PackageNotFoundError
    # Try both normalized distribution names, since import name may differ
    candidates = [project]
    if project.replace("-", "_") not in candidates:
        candidates.append(project.replace("-", "_"))
    if project.replace("_", "-") not in candidates:
        candidates.append(project.replace("_", "-"))
    for dist in candidates:
        try:
            return _v(dist)
        except PackageNotFoundError:
            continue
    return (_meta or {}).get("version", "0.0.0")

release = _read_version()
version = release

current_year = datetime.now(timezone.utc).year
copyright = f"{current_year}, {author}"


# -------------------------------------------------------------------------
# Sphinx configuration
# -------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.duration",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinxarg.ext",
    "myst_parser",
]

# Pages are reStructuredText; Markdown (MyST) is used only to include the
# repository's MIGRATION.md and CHANGELOG.md from their single source.
source_suffix = {".rst": "restructuredtext"}
myst_heading_anchors = 3
# The included Markdown files sit under an RST page title, so their first
# heading is H2 by design.
suppress_warnings = ["myst.header"]
root_doc = "index"  # Sphinx 8+ update

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# Autosummary / Autodoc
autosummary_generate = True
autosummary_ignore_module_all = False  # module pages list what __all__ exports
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "private-members": False,
}
autodoc_typehints = "description"
python_use_unqualified_type_names = True
napoleon_numpy_docstring = True
napoleon_google_docstring = True
napoleon_attr_annotations = True

# Copy buttons skip prompts and output lines
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# Mock heavy deps during autodoc import
# Only optional extras are mocked; the core (numpy, pandas, dask, xarray,
# zarr, cyvcf2) is installed by the docs environment and imported for real.
autodoc_mock_imports = [
    "torch", "cupy", "cudf", "dask_cudf", "bio2zarr", "pysam",
    "matplotlib", "seaborn", "cairosvg",
]

# Intersphinx
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "dask": ("https://docs.dask.org/en/latest/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "zarr": ("https://zarr.readthedocs.io/en/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# HTML
html_theme = "sphinx_rtd_theme"
html_title = f"{project} {release}"
html_theme_options = {"navigation_depth": 3, "collapse_navigation": False}
htmlhelp_basename = "rfmix-readerdoc"

# Ensure _static exists
_static = pathlib.Path(__file__).resolve().parent / "_static"
_static.mkdir(exist_ok=True)
html_static_path = ["_static"]

# Man/EPUB
man_pages = [(root_doc, "rfmix-reader", "rfmix-reader Documentation", [author], 1)]
epub_title = project
epub_author = author
epub_publisher = author
epub_copyright = copyright
epub_exclude_files = ["search.html"]

# Quality gate
nitpicky = True
nitpick_ignore = [
    ("py:class", "numpy.ndarray"),
    ("py:class", "pandas.DataFrame"),
    ("py:class", "pandas.Series"),
]
# Type-hint renderings that do not resolve to documented objects
nitpick_ignore_regex = [
    ("py:class", r"pandas\.core\..*"),
    ("py:class", r"xarray\.core\..*"),
    ("py:class", r"xarray\.(Dataset|DataArray)"),
    ("py:class", r"dask\..*"),
    ("py:class", r"zarr\..*"),
    ("py:class", r"(xr|pd|np)\..*"),
    ("py:class", r"pyarrow\..*"),
    # Informal numpydoc type words and literal sets such as {"msp", "fb"}
    ("py:class", r"(optional|default .*|L|S|A|array-like|array_like|int8|str or Path)"),
    ("py:class", r"(path|Path|sequence|iterable|array|start|end|shape|\.\.|DataFrame|Dataset)"),
    ("py:class", r'.*".*'),
    ("py:class", r"None\}"),
]
