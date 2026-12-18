Installation
============

.. code-block:: bash

   pip install pysoftsensor              # core
   pip install "pysoftsensor[yaml]"      # soft sensor cards in YAML
   pip install "pysoftsensor[deploy]"    # REST service (FastAPI) and ONNX export
   pip install "pysoftsensor[all]"

The development version:

.. code-block:: bash

   pip install "git+https://github.com/ComplexSystemsIntelligence/pysoftsensor"

Python 3.10 or newer is required.  In Google Colab, ``!pip install -q pysoftsensor`` in the
first cell is enough; the notebooks of the book do this automatically.
