# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import re
import time

import sphinx_rtd_theme

def gsl_version():
    """the version in AC_INIT of ../configure.ac (in git and in the tarball)"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'configure.ac')
    with open(path) as f:
        m = re.search(r'AC_INIT\(\[gsl\],\s*\[([^\]]+)\]', f.read())
    if not m:
        raise RuntimeError('no AC_INIT([gsl],[X.Y]) in %s' % path)
    return m.group(1)

project = 'GSL'
# the current year (Sphinx uses SOURCE_DATE_EPOCH instead when it is set)
copyright = '1996-%s The GSL Team' % time.strftime('%Y')
author = 'The GSL Team'
release = gsl_version()
title = 'GNU Scientific Library'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

primary_domain = 'c'
numfig = True

extensions = ['sphinx.ext.imgmath']

# The master toctree document.
master_doc = 'index'

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'include.rst', 'specfunc-*.rst']

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

#html_theme = 'alabaster'
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']

# -- Options for LaTeX output ---------------------------------------------

my_latex_preamble = '\\DeclareMathOperator\\arccosh{arccosh} \
                     \\DeclareMathOperator\\arcsinh{arcsinh} \
                     \\DeclareMathOperator\\arctanh{arctanh} \
                     \\DeclareMathOperator\\arcsec{arcsec} \
                     \\DeclareMathOperator\\arccsc{arccsc} \
                     \\DeclareMathOperator\\arccot{arccot} \
                     \\DeclareMathOperator\\csch{csch} \
                     \\DeclareMathOperator\\sech{sech} \
                     \\DeclareMathOperator\\arcsech{arcsech} \
                     \\DeclareMathOperator\\arccsch{arccsch} \
                     \\DeclareMathOperator\\arccoth{arccoth} \
                     \\DeclareMathOperator\\erf{erf} \
                     \\DeclareMathOperator\\erfc{erfc} \
                     \\DeclareMathOperator\\sgn{sgn} \
                     \\DeclareMathOperator\\sinc{sinc} \
                     \\DeclareMathOperator\\Var{Var} \
                     \\DeclareMathOperator\\diag{diag} \
                     \\newcommand\\undermat[2]{\\makebox[0pt][l]{$\\smash{\\underbrace{\\phantom{\\begin{matrix}#2\\end{matrix}}}_{\\text{$#1$}}}$}#2}'

my_latex_authors = 'Mark Galassi \\\\ \
                    Jim Davies \\\\ \
                    James Theiler \\\\ \
                    Brian Gough \\\\ \
                    Gerard Jungman \\\\ \
                    Patrick Alken \\\\ \
                    Michael Booth \\\\ \
                    Fabrice Rossi \\\\ \
                    Rhys Ulerich'

latex_elements = {
    # The paper size ('letterpaper' or 'a4paper').
    #
    # 'papersize': 'letterpaper',

    # The font size ('10pt', '11pt' or '12pt').
    #
    # 'pointsize': '10pt',

    # Additional stuff for the LaTeX preamble.
    #
    'preamble': my_latex_preamble,

    # Latex figure (float) alignment
    #
    # 'figure_align': 'htbp',
}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
latex_documents = [
    (master_doc, 'gsl-ref.tex', title,
     my_latex_authors, 'manual'),
]

imgmath_latex_preamble = my_latex_preamble

# -- Web manual (sphinx-build -t web, see scripts/update_www.py) -------------
#
# The manual on www.gnu.org renders equations in the browser with a
# self-hosted MathJax 3 (_static/mathjax/tex-svg-full.js, copied in by
# update_www.py; no CDN), instead of one PNG per equation.  The macros
# below correspond to my_latex_preamble.

if tags.has('web'):
    extensions = [e for e in extensions if e != 'sphinx.ext.imgmath']
    extensions.append('sphinx.ext.mathjax')
    mathjax_path = 'mathjax/tex-svg-full.js'
    mathjax_macros = dict((op, '\\operatorname{%s}' % op) for op in
                          ('arccosh', 'arcsinh', 'arctanh', 'arcsec', 'arccsc',
                           'arccot', 'csch', 'sech', 'arcsech', 'arccsch',
                           'arccoth', 'erf', 'erfc', 'sgn', 'sinc', 'Var', 'diag'))
    mathjax_macros['Hat'] = ['\\hat{#1}', 1]     # amsmath, not in MathJax
    mathjax_macros['undermat'] = [
        '\\rlap{\\smash{\\underbrace{\\phantom{\\begin{matrix}#2\\end{matrix}}}'
        '_{\\text{$#1$}}}}#2', 2]
    mathjax3_config = {'tex': {'macros': mathjax_macros}}

# -- Options for manual page output ---------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [
    (master_doc, 'gsl', title,
     [author], 1)
]


# -- Options for Texinfo output -------------------------------------------

# Grouping the document tree into Texinfo files. List of tuples
# (source start file, target name, title, author,
#  dir menu entry, description, category)
texinfo_documents = [
    (master_doc, 'gsl-ref', title,
     author, 'GSL', 'One line description of project.',
     'Miscellaneous'),
]
