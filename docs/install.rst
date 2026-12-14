Install
=======

.. code-block:: bash

   pip install rfmix-reader

rfmix-reader needs Python 3.11 to 3.14. The core installs ``numpy``,
``pandas``, ``dask``, ``xarray``, ``zarr`` (v3), ``cyvcf2``, ``tqdm`` and
``psutil``, which is enough to read every format, build and reopen the cache,
query, phase and interpolate.

Extras
------

============= ================================================ ===============================================
Extra         Adds                                             Needed for
============= ================================================ ===============================================
``viz``       matplotlib, seaborn, cairosvg                    the ``plot_*`` functions, ``ds.la.to_tagore``
``io``        pyarrow                                          ``ds.la.to_parquet``, ``ds.la.to_logical``
``reference`` bio2zarr                                         ``prepare-reference`` (reference VCF to Zarr)
``gpu``       torch, cupy-cuda12x, cudf-cu12, dask-cudf-cu12   optional CuPy compute backend
``all``       everything above
============= ================================================ ===============================================

.. code-block:: bash

   pip install "rfmix-reader[viz,io]"

The ``gpu`` extra targets CUDA 12 wheels; for another CUDA version install
the matching CuPy build yourself.

LoGicAl (R side)
----------------

The bundle written by ``ds.la.to_logical`` (``io`` extra) is consumed in R by
the helper script it contains. That side needs R 4.1 or later with
``arrow``, ``jsonlite``, ``SQUAREM``, ``Rcpp``, ``RcppArmadillo`` and LoGicAl
itself:

.. code-block:: r

   install.packages(c("arrow", "jsonlite", "SQUAREM", "Rcpp", "RcppArmadillo", "remotes"))
   remotes::install_github("student-jw/LoGicAl")

See :doc:`guide/logical`.

GPU acceleration
----------------

Parsing is CPU-only by design: it is bound by I/O. The compute layer
(interpolation and the plotting helpers) switches to CuPy **whenever CuPy is
importable**, without being asked. Plotting also sets dask's
``array.backend`` to ``cupy`` in that case. If you need reproducible CPU
results in an environment that has CuPy installed, uninstall it or run in an
environment without it.
:func:`rfmix_reader.backends.use_gpu` reports which backend is in use, and
:func:`rfmix_reader.backends.describe_gpus` lists the visible CUDA devices.

Development
-----------

.. code-block:: bash

   git clone https://github.com/heart-gen/rfmix_reader
   cd rfmix_reader
   poetry install --with test --extras "viz io"
   poetry run pytest             # fast suite (seconds)
   poetry run pytest --run-slow  # also the chr21 tests (needs the git-LFS data)

Small fixtures for every format are in ``tests/data/``; they are what
:doc:`quickstart` uses. Regenerate them with
``python tests/data/make_fixtures.py``.

To build this documentation locally:

.. code-block:: bash

   poetry install --with docs --extras "viz io"
   poetry run sphinx-build -W -n -b html docs docs/_build/html
