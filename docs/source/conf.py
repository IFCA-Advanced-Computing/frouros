# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys

import frouros

sys.path.insert(0, os.path.abspath("../.."))
# sys.path.insert(0, os.path.abspath("../../examples"))


# -- Project information -----------------------------------------------------

project = "Frouros"
copyright = "2023, Spanish National Research Council (CSIC)"
author = "Spanish National Research Council (CSIC)"

# The full version, including alpha/beta/rc tags
CURRENT_VERSION = f"v{frouros.__version__}"

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.autosummary",
    "sphinx.ext.duration",
    "sphinxcontrib.bibtex",
    "myst_nb",
]

# Use bootstrap CSS from theme.
panels_add_bootstrap_css = False

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
source_suffix = [".md", ".ipynb"]

# This is also used if you do content translation via gettext catalogs.
# Usually you set "language" from the command line for these cases.
language = "en"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", ".venv"]

# see http://stackoverflow.com/q/12206334/562769
numpydoc_show_class_members = True
# this is needed for some reason...
# see https://github.com/numpy/numpydoc/issues/69
numpydoc_class_members_toctree = False

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_book_theme"
html_title = "Frouros"
html_logo = "../../images/logo.png"

# Theme options

html_theme_options = {
    "repository_url": "https://github.com/IFCA-Advanced-Computing/frouros",
    "use_repository_button": True,
    "use_issues_button": True,
    "show_prev_next": False,
    "logo": {
        "alt_text": "frouros_logo",
    },
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# Prefix section labels with the document name to avoid duplicate labels
# across pages that share section titles (e.g. "Summary").
autosectionlabel_prefix_document = True

# generate autosummary even if no references
autosummary_generate = True

autodoc_default_options = {
    "member-order": "bysource",
    "inherited-members": True,
    "private-members": False,
}
autoclass_content = "class"

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
]
myst_url_schemes = ("http", "https", "mailto")
myst_heading_anchors = 3
myst_all_links_external = True

# MyST-NB configuration
nb_execution_timeout = 480
# The MNIST example trains two neural networks, which takes about 16 minutes on
# Read the Docs machines. Render the outputs stored in the notebook instead of
# executing it. The other examples are executed on every build.
nb_execution_excludepatterns = ["data_drift/MMD_advance.ipynb"]
nb_execution_raise_on_error = True
nb_merge_streams = True

# sphinxcontrib-bibtex configuration
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"
