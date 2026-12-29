rfmix-reader
============

``rfmix-reader`` reads local-ancestry output (**RFMix** ``.msp.tsv`` and
``.fb.tsv``, **FLARE** ``.anc.vcf.gz`` and **haptools** simulations) into one
lazily evaluated :class:`xarray.Dataset`. The Dataset is backed by a
per-chromosome Zarr cache, so the source is parsed once in a single streaming
pass and every later session reopens it in seconds.

.. code-block:: python

   from rfmix_reader import open_rfmix, open_local_ancestry

   ds = open_rfmix("rfmix_out/", cache_dir="la_cache/")   # parse once
   ds = open_local_ancestry("la_cache/")                  # every later session

   ds.la.counts            # (variant, sample, ancestry) int8, lazy
   ds.la.global_ancestry   # sample_id, <ancestries>, chrom
   ds.la.counts_at("chr21", [15_000_000, 30_000_000])

What it gives you:

- **One schema for every caller.** Haplotype ancestry codes are stored as
  ``int8`` (two bytes per sample and locus), posteriors are kept on request,
  and ancestries stay in the tool's own order.
- **Constant-memory parsing.** One pass over the text or VCF, one chunk in
  flight, written straight to Zarr.
- **Operations on the same object.** Position and interval queries, BED and
  TAGORE intervals, Parquet export, interpolation onto a variant grid,
  gnomix-style phase correction, and input bundles for LoGicAl
  ancestry-specific allele frequencies.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   install
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide

   guide/formats
   guide/dataset
   guide/queries
   guide/export
   guide/phasing
   guide/logical
   guide/visualization
   guide/performance

.. toctree::
   :maxdepth: 1
   :caption: Worked examples

   examples/allele_ancestry
   examples/gene_window
   examples/cohort_qc
   examples/simulation

.. toctree::
   :maxdepth: 1
   :caption: Reference

   cli
   api
   troubleshooting
   migration
   changelog

Citation
--------

If you use rfmix-reader, please cite:

Kynon JM Benjamin. "RFMix-reader: Accelerated reading and processing for
local ancestry studies." *bioRxiv*. 2024.
DOI: `10.1101/2024.07.13.603370 <https://www.biorxiv.org/content/10.1101/2024.07.13.603370v2>`_

The software itself is archived on Zenodo:
`10.5281/zenodo.12629787 <https://zenodo.org/doi/10.5281/zenodo.12629787>`_.

Source, issues and contributions
--------------------------------

Source code and the issue tracker are `on GitHub
<https://github.com/heart-gen/rfmix_reader>`_.

This work was supported by the National Institutes of Health, National
Institute on Minority Health and Health Disparities (NIMHD)
K99MD016964 / R00MD016964.

Indices
-------

* :ref:`genindex`
* :ref:`search`
