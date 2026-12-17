Exporting and interpolating
===========================

Every export reads the Dataset one block at a time; none of them loads the
whole array. ``sample`` arguments accept a sample ID or an integer index.

BED intervals
-------------

.. code-block:: python

   ds.la.to_bed("Sample_2")               # or ds.la.to_bed(1)
   ds.la.to_bed(0, min_segment=2)         # absorb runs shorter than 2 variants

.. code-block:: text

     chromosome   start     end  Sample_2_EUR  Sample_2_AFR
   0       chr1   10000   89999             1             1
   1       chr1   90000  129999             2             0
   2       chr1  130000  169999             1             1
   ...

Each row is a run of constant diploid ancestry. ``start`` is the first
variant's position and ``end`` the last variant's ``segment_end``.
``min_segment`` merges runs shorter than that many **variants** into their
neighbour, which suppresses short noisy switches.

``start`` and ``end`` are **1-based and inclusive**, like the VCF positions
the callers report: the first row above covers bases 10000 through 89999. A
BED file is 0-based and half-open, so the frame is not one as it stands. To
write a BED file, subtract 1 from ``start`` and keep ``end``:

.. code-block:: python

   bed = ds.la.to_bed("Sample_2")
   bed.assign(start=bed["start"] - 1).to_csv(
       "Sample_2.bed", sep="\t", header=False, index=False)

``ds.la.to_tagore(sample, palette="tab10", min_segment=1)`` returns the same
intervals annotated for TAGORE (``#chr``, ``start``, ``stop``, ``feature``,
``size``, ``color``, ``chrCopy``), ready for
:func:`~rfmix_reader.viz.tagore.plot_local_ancestry_tagore`
(:doc:`visualization`). It needs the ``viz`` extra.

Parquet
-------

.. code-block:: python

   files = ds.la.to_parquet("out/", prefix="la", rows_per_file=100_000)
   # [PosixPath('out/la.chr1-0.parquet'), PosixPath('out/la.chr2-0.parquet'), ...]

Each chromosome is written to ``<prefix>.<chrom>-<k>.parquet`` (default prefix
``local-ancestry``), with ``rows_per_file`` rows per file (default: the
Dataset's chunk length). Columns are ``chrom``, ``pos``, ``hap``
(``"<chrom>_<pos>"``), then one ``int8`` count column per
``<sample>_<ancestry>`` in **sample-major** order (``S1_EUR, S1_AFR, S2_EUR,
...``). Missing calls stay ``-1``. Needs the ``io`` extra.

Interpolating onto a variant grid
---------------------------------

Local ancestry is called on the caller's grid (segments or CRF points);
association tests need it at the genotyped variants.
``ds.la.interpolate`` fills counts in at arbitrary positions:

.. code-block:: python

   variants = pd.read_parquet("genotypes/variants.parquet")      # columns chrom, pos
   dense = ds.la.interpolate(variants, "imputed/", method="stepwise",
                             include_source=False)
   dense                    # lazy (variant, sample, ancestry) float32 DataArray
   dense.sel(variant=dense["variant_position"] == 30_000)

``method`` sets how a position between two source variants is filled:

``"linear"`` (default)
    Fractional dosages between the bracketing source variants, weighted by
    base-pair distance. Each row still sums to 2.
``"nearest"``
    Copies the closest source variant.
``"stepwise"``
    Forward-fills from the preceding source variant. For ``.msp.tsv`` this is
    exactly "the segment that contains the position".

For ``.msp`` segments use ``stepwise``. ``linear`` interpolates between segment
*starts*, so it blurs a value that is in fact constant across the segment.
For hard calls use ``nearest`` or ``stepwise``. Rounding ``linear`` per
ancestry would break the diploid total.

Positions outside a chromosome's called span are filled too. Under every
method, ``linear`` included, a position before the first source variant gets
that variant's counts and a position after the last one gets the last
variant's counts, however far away it is; nothing is extrapolated and nothing
marks these rows. (Each ``(sample, ancestry)`` column takes its first or last
*observed* value, so a missing call at the edge is passed over.) To keep only
positions the caller covered, filter ``variants`` to the span first:

.. code-block:: python

   chr21 = ds.la.sel_chrom("chr21")
   lo = int(chr21["variant_position"].min())
   hi = int(chr21["segment_end"].max())
   inside = variants[(variants["chrom"] == "chr21") & variants["pos"].between(lo, hi)]

Other details:

- The Dataset's own variants are always the interpolation anchors.
  ``include_source`` chooses only what is **returned**: ``True`` returns the
  union of requested and source positions, ``False`` one row per requested
  position. Address the result by its ``variant_position`` coordinate, not by
  row offset.
- Missing calls (``-1``) are treated as gaps and filled. A
  ``(sample, ancestry)`` column with no observed value anywhere cannot be
  filled and is reported once in a warning.
- One Zarr array per chromosome is written to
  ``<zarr_outdir>/<chrom>/local-ancestry.zarr`` and the result reads from it
  lazily. Requested chromosomes that are absent from the Dataset are skipped.
- Memory is bounded by ``max_chunk_bytes`` (default 2 GiB per chunk) rather
  than by ``chunk_size`` rows alone, so a large cohort does not
  scale the peak. See :doc:`performance`.
- ``variants`` needs ``chrom`` and ``pos`` columns (rename with ``chrom_col=``
  / ``pos_col=``). Duplicate positions are dropped.

:func:`rfmix_reader.ops.interpolate.build_variant_grid` returns the merged grid
without interpolating, and
:func:`rfmix_reader.processing.imputation.interpolate_array` is the low-level
engine for a counts array you already hold.

The pre-0.6 triple
------------------

.. code-block:: python

   loci_df, g_anc, local_array = ds.la.to_legacy()

``loci_df`` has ``chromosome``, ``physical_position`` and ``i``, ``g_anc`` is
``ds.la.global_ancestry``, and ``local_array`` is the lazy
``(variant, sample, ancestry)`` int8 counts as a dask array.
