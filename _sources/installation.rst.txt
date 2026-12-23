Installation
============

``pysoftsensor`` requires Python 3.10 or newer and depends on NumPy, pandas, SciPy,
scikit-learn, matplotlib and joblib.

.. code-block:: bash

   pip install pysoftsensor

The package is on PyPI (https://pypi.org/project/pysoftsensor/); every release is archived
on Zenodo under the DOI `10.5281/zenodo.25444307 <https://doi.org/10.5281/zenodo.25444307>`_.

Optional extras
---------------

.. code-block:: bash

   pip install "pysoftsensor[yaml]"      # soft sensor cards in YAML
   pip install "pysoftsensor[deploy]"    # REST service (FastAPI) and ONNX export
   pip install "pysoftsensor[all]"       # both
   pip install "pysoftsensor[dev]"       # documentation, tests, ruff, build and twine

In Google Colab, ``%pip install -q pysoftsensor`` in the first cell is enough; the notebooks
of the gallery do this automatically.

From source
-----------

.. code-block:: bash

   git clone https://github.com/ComplexSystemsIntelligence/pysoftsensor.git
   cd pysoftsensor
   pip install -e ".[dev]"
   pytest

Building the documentation and the book
---------------------------------------

.. code-block:: bash

   python docs/build_api_pages.py
   sphinx-build -b html docs docs/_build/html      # executes every gallery example
   book/build.sh                                   # needs TeX Live with latexmk, biber and
                                                   # the raleway, plex and libertinus packages
   python book/epub/make_epub.py                   # EPUB edition (tex4ht)
   python book/web/make_web.py                     # web edition
