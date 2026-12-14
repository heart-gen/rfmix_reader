Visualization
=============

Three plots, all from the ``viz`` extra (``pip install "rfmix-reader[viz]"``).
The figures on this page show the 1000 Genomes ASW and ACB samples on
chromosomes 21 and 22, called two-way (AFR/EUR) with RFMix v2. Data and
figures are CC BY 4.0.

Global ancestry
---------------

.. code-block:: python

   from rfmix_reader import plot_global_ancestry, plot_ancestry_by_chromosome

   g_anc = ds.la.global_ancestry
   plot_global_ancestry(g_anc, title="", sort_by="AFR", figsize=(7.2, 2.6),
                        save_path="global_ancestry", dpi=300, bbox_inches="tight")

.. figure:: /_static/img/global_ancestry.png
   :width: 100%
   :alt: Stacked bars of AFR and EUR global ancestry per individual, sorted by AFR.

   ``plot_global_ancestry`` draws one stacked bar per individual, from the
   per-chromosome rows averaged per sample and sorted by AFR.

``save_path`` is a base name: with the default formats, ``global_ancestry.png``
and ``global_ancestry.pdf`` are written. ``save_path=None`` shows the figure
instead. Extra keyword arguments (``dpi``, ``bbox_inches``, ...) go to
:func:`matplotlib.pyplot.savefig` through
:func:`~rfmix_reader.viz.visualization.save_multi_format`.
``show_labels=True`` prints sample IDs, and ``palette`` takes a colormap name
or a list of colours.

By chromosome
-------------

.. code-block:: python

   plot_ancestry_by_chromosome(g_anc, figsize=(4.5, 2.8), save_path="by_chromosome",
                               dpi=300, bbox_inches="tight")

.. figure:: /_static/img/ancestry_by_chromosome.png
   :width: 70%
   :alt: Box plots of AFR and EUR ancestry proportion on chromosomes 21 and 22.

   ``plot_ancestry_by_chromosome`` draws one box per chromosome and ancestry,
   over individuals.

One genome, one sample (TAGORE)
-------------------------------

.. code-block:: python

   from rfmix_reader import plot_local_ancestry_tagore

   bed = ds.la.to_tagore("NA20294")
   plot_local_ancestry_tagore(bed, "NA20294", build="hg38", oformat="png", force=True)

.. figure:: /_static/img/tagore_NA20294.png
   :width: 60%
   :alt: Ideogram of all chromosomes with two haplotype copies; chr21 and chr22 painted AFR and EUR.

   Each chromosome is drawn as its two copies. Only the chromosomes in the
   Dataset are painted (here chr21 and chr22).

``plot_local_ancestry_tagore`` writes ``<prefix>.svg`` and converts it to
``<prefix>.png`` or ``<prefix>.pdf`` with cairosvg. ``build`` is ``"hg37"``
or ``"hg38"``. An existing ``<prefix>.svg`` is **not redrawn** unless
``force=True``; it is only converted again. Pass ``force=True`` whenever the
data behind a prefix may have changed. Colours come from
``to_tagore(sample, palette=...)``, and ``min_segment=`` merges very short
runs before drawing.

.. note::

   When CuPy is importable, the plotting helpers set dask's array backend to
   CuPy for the session (see :doc:`../install`).
