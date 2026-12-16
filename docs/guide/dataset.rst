The Dataset and the cache
=========================

.. _the-dataset:

Schema
------

Every reader, the cache and the phasing output follow one schema
(:mod:`rfmix_reader.core.schema`):

.. code-block:: text

   dims:   variant, sample, ploidy (=2), ancestry, contig
   vars:   haplotype_ancestry (variant, sample, ploidy)            int8     code into `ancestry`, -1 missing
           posterior          (variant, sample, ploidy, ancestry)  float32  optional
           global_ancestry    (contig, sample, ancestry)           float32
   coords: chromosome, variant_position, segment_end (variant); sample_id (sample);
           ancestry; ploidy; contig
   attrs:  source_format, source_files, rfmix_reader_version

- ``variant`` is one row of the source: an ``.msp.tsv`` segment, an
  ``.fb.tsv`` CRF point or a VCF marker. ``variant_position`` and
  ``segment_end`` form a closed interval. For point callsets they are equal.
- Variants of a chromosome are contiguous and sorted by position.
- ``ds.attrs["source_format"]`` is ``"msp"``, ``"fb"``, ``"flare"`` or
  ``"haptools"``. A phased Dataset also carries ``phased`` and
  ``phasing_method``.

Codes and ancestry order
------------------------

``haplotype_ancestry`` stores one ``int8`` per haplotype: the index ``k`` of
the ancestry in ``ds.la.ancestries``. Ancestries keep **the tool's own
order**: RFMix's header, FLARE's ``##ANCESTRY`` line, or the sorted
haplotype labels. Two FLARE runs can therefore code AFR as 0 in one and 1 in
the other. Never hard-code a code; look it up:

.. code-block:: python

   k_afr = ds.la.ancestries.index("AFR")
   afr_haps = (ds.la.haplotypes == k_afr)

``global_ancestry`` uses the same order.

To change the order, for example to line up two callers' outputs, use
``ds.la.reorder_ancestries``. It reorders every variable on the ``ancestry``
dimension and renumbers the codes to match:

.. code-block:: python

   flare = flare.la.reorder_ancestries(rfmix.la.ancestries)

.. warning::

   Do not reorder with ``ds.sel(ancestry=[...])`` or ``ds.isel(ancestry=...)``.
   They reorder the labels but not the ``haplotype_ancestry`` codes, so the
   codes, ``ds.la.counts`` and every export then report the wrong ancestry.

Missing calls
-------------

``-1`` (:data:`~rfmix_reader.core.codes.MISSING`) marks a haplotype without a call, for
example an all-zero RFMix posterior. In ``ds.la.counts`` the whole row of a
sample at that locus is ``-1`` when either haplotype is missing. Mask before
you reduce, or the ``-1`` values will be summed:

.. code-block:: python

   import dask.array as da

   c = da.asarray(ds.la.counts.data)                  # (variant, sample, ancestry)
   called = (c >= 0).all(axis=-1)                     # (variant, sample)
   totals = da.where(called[..., None], c, 0).sum(axis=0).compute()

   hap = ds.la.haplotypes.data
   called_haps = (hap >= 0)                           # same idea on the codes

The accessor
------------

Importing ``rfmix_reader.core``, which every ``open_*`` function does,
registers ``ds.la`` (:class:`~rfmix_reader.core.accessor.LocalAncestryAccessor`).

.. list-table::
   :widths: 45 55

   * - ``ds.la.haplotypes``
     - ``(variant, sample, ploidy)`` int8 codes, lazy
   * - ``ds.la.counts``
     - ``(variant, sample, ancestry)`` int8 counts 0/1/2, derived lazily from
       the codes (never stored)
   * - ``ds.la.posterior``
     - ``(variant, sample, ploidy, ancestry)`` float32, or ``None``
   * - ``ds.la.global_ancestry``
     - long DataFrame: ``sample_id``, ancestries, ``chrom``
   * - ``ds.la.samples``, ``ancestries``, ``chromosomes``
     - labels
   * - ``ds.la.n_variants``, ``n_samples``
     - sizes
   * - ``ds.la.sel_chrom``, ``sel_region``
     - contiguous Dataset slices (:doc:`queries`)
   * - ``ds.la.reorder_ancestries``
     - the Dataset with the ancestry axis in a given order, codes renumbered
   * - ``ds.la.locus_index``, ``counts_at``, ``at_positions``
     - position lookups (:doc:`queries`)
   * - ``ds.la.to_bed``, ``to_tagore``, ``to_parquet``, ``interpolate``
     - exports (:doc:`export`)
   * - ``ds.la.phase``
     - phase correction (:doc:`phasing`)
   * - ``ds.la.to_logical``
     - LoGicAl bundle (:doc:`logical`)
   * - ``ds.la.to_legacy``
     - the pre-0.6 ``(loci_df, g_anc, local_array)`` triple

The Dataset is an ordinary :class:`xarray.Dataset`, so ``isel``, ``sel``,
``where``, dask reductions and ``to_zarr`` all work as usual. Coordinates are
plain variables: ``ds["variant_position"].values``, ``ds["segment_end"]``,
``ds["sample_id"]``.

Everything stays lazy until you ask for values. ``.values``, ``.compute()``
and ``np.asarray`` materialise the selection, so select first:

.. code-block:: python

   chrom = ds.la.sel_chrom("chr21")              # a slice, nothing read yet
   counts = chrom.la.counts.values               # one chromosome in memory

.. _the-cache:

The cache
---------

With ``cache_dir`` the readers write one Zarr v3 store per chromosome:

.. code-block:: text

   la_cache/
     chr1.zarr/      haplotype_ancestry, variant_position, segment_end, chromosome,
     chr2.zarr/      sample_id, ancestry, ploidy, global_ancestry[, posterior]
     ...

- Arrays are chunked ``chunk_rows`` variants at a time, with **all samples in
  each chunk**. Reading any part of a chunk reads it for every sample (see
  :doc:`performance`).
- :func:`rfmix_reader.open_local_ancestry` opens every ``*.zarr`` in the
  directory, in chromosome order, and concatenates them along ``variant``.
  ``chrom=`` opens only that store.
- The phasing outputs (``phase_rfmix_chromosome_to_zarr``,
  ``merge_phased_zarrs``) follow the same schema. Write them as
  ``<dir>/<chrom>.zarr`` and they reopen with ``open_local_ancestry(<dir>)``.

.. warning::

   **A store is reused by path, not by content.** If ``<cache_dir>/<chrom>.zarr``
   exists, ``open_*`` and ``convert`` reopen it and never compare it with the
   source. Rerunning RFMix and then opening with the same ``cache_dir`` returns
   the old calls. ``.msp`` and ``.fb`` caches both write ``<chrom>.zarr``, so
   opening ``.fb`` with ``keep_posteriors=True`` into a directory that already
   holds the ``.msp`` stores returns the ``.msp`` data, without posteriors.

   - Use one cache directory per source and format.
   - Pass ``overwrite=True`` (``--overwrite`` on the CLI) after the source
     changes.
   - Check ``ds.attrs["source_format"]`` and ``ds.attrs["source_files"]`` when
     in doubt.

The pre-0.6 API
---------------

``ds.la.to_legacy()`` returns ``(loci_df, g_anc, local_array)`` as the old
``read_*`` functions did (int8 counts, tool-order ancestries), and
:func:`~rfmix_reader.core.legacy.from_legacy` goes the other way. Every removed name maps
to one call on the Dataset; see :doc:`../migration`.
