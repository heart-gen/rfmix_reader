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

Writing and reuse
~~~~~~~~~~~~~~~~~

A store is built in a hidden ``.<chrom>.zarr.<id>.partial`` directory, one
per writer, and renamed to ``<chrom>.zarr`` only when it is complete. A
conversion that is interrupted, for example a cluster job that runs out of
time, leaves no store behind, and the next run converts that chromosome again.
With ``overwrite=True`` the old store is replaced only once the new one is
complete. Several jobs may open the same source into one ``cache_dir`` at
once: each converts into its own directory, the first to finish provides the
store and the others use it. A hidden directory left by a job that was killed
outright is removed by a later conversion once it is a day old.

When ``<cache_dir>/<chrom>.zarr`` already exists, ``open_*`` and ``convert``
reuse it only if it:

- is complete (written by this version, or one whose write finished);
- holds a conversion of the source, not phase-corrected output;
- was converted from the same format (``.msp`` and ``.fb`` both write
  ``<chrom>.zarr``);
- has posteriors, when ``keep_posteriors=True`` asks for them;
- was built from the same files, by name, with the same sizes. A changed size
  means the caller was rerun; a rerun that happens to keep every size is not
  detected. Stores written before sizes were recorded skip the size check.
  A file and its gzipped copy count as the same file, so compressing the
  sources after the cache was built keeps it usable.

Otherwise the call raises a ``ValueError`` that names the store and the
reason, and nothing is overwritten. Pass ``overwrite=True`` (``--overwrite``
on the CLI) to rebuild, or use another cache directory. Keeping one cache
directory per source and format avoids most of these errors.

``overwrite=True`` replaces the store for every process that uses the cache
directory. Run it on its own: a process that still has the old store open
lazily reads from the new one afterwards, and two overwrites at once leave
the store of whichever finishes last, with an error for a caller whose
request that store does not meet. :ref:`cache-troubleshooting` lists what
each of these cases looks like and what to do about it.

The pre-0.6 API
---------------

``ds.la.to_legacy()`` returns ``(loci_df, g_anc, local_array)`` as the old
``read_*`` functions did (int8 counts, tool-order ancestries), and
:func:`~rfmix_reader.core.legacy.from_legacy` goes the other way. Every removed name maps
to one call on the Dataset; see :doc:`../migration`.
