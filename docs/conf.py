"""Sphinx configuration for the VegasCXX manual."""

import os
from pathlib import Path

project = "VegasCXX"
release = os.environ.get("VEGAS_VERSION", "0.1.0")
extensions = ["myst_parser", "breathe", "sphinx.ext.mathjax"]
myst_enable_extensions = ["dollarmath", "amsmath"]
myst_heading_anchors = 2
html_theme = "furo"
html_baseurl = "https://cnkjw.github.io/VegasCXX/"
html_theme_options = {
    "source_repository": "https://github.com/cnkjw/VegasCXX/",
    "source_branch": "master",
    "source_directory": "docs/",
}
exclude_patterns = ["_build"]
# Breathe emits the enclosing namespace of a documented C++ base as a reference.
nitpick_ignore = [("cpp:identifier", "vegas")]

breathe_projects = {
    "VegasCXX": os.environ.get(
        "VEGAS_DOXYGEN_XML", str(Path(__file__).parent / "_build" / "xml")
    )
}
breathe_default_project = "VegasCXX"
