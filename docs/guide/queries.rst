Selecting and querying
======================

Slices
------

.. code-block:: python

   chr21 = ds.la.sel_chrom("chr21")                          # every variant of chr21, in order
   window = ds.la.sel_region("chr21", 15_000_000, 20_000_000)  # rows overlapping the region

Both return a Dataset that is a contiguous slice of the parent, so only the
Zarr chunks they touch are read later. ``sel_chrom`` raises :class:`KeyError`
for an absent chromosome; ``sel_region`` returns an empty Dataset instead.
``"21"`` and ``"chr21"`` are equivalent.

``sel_region(chrom, start, end)`` returns every row whose interval
``[variant_position, segment_end]`` overlaps ``[start, end]`` (both
inclusive). For a marker callset (``.fb``, FLARE, haptools) that means the
markers with ``start <= position <= end``. For ``.msp`` segments it includes
a segment that covers the whole region, or straddles one of its ends, so a
gene inside one long segment still gets that segment. The rows are whole
segments: the first may start before ``start`` and the last end after
``end``.

Position lookups
----------------

Three functions map base-pair positions to variants. They share the matching
rule ``method``:

``"stepwise"`` (default)
    The variant whose closed interval ``[variant_position, segment_end]``
    contains the position. This is exact for ``.msp.tsv`` segments. On a
    **marker** callset (``.fb``, FLARE, haptools, where ``segment_end ==
    variant_position``) it only matches positions that *are* markers.
``"nearest"``
    The closest variant, optionally within ``tolerance`` bp. Use it for marker
    callsets, where a gene TSS or GWAS SNP rarely coincides with a marker.

.. code-block:: python

   ds = open_flare("flare_out/")
   ds.la.locus_index("chr21", [26_171_128])                     # array([-1]): not a marker
   ds.la.locus_index("chr21", [26_171_128], method="nearest")   # the closest marker
   ds.la.locus_index("chr21", [26_171_128], method="nearest", tolerance=10_000)

``-1`` always means "no match": outside every segment, beyond ``tolerance``,
or a chromosome that is absent.

``locus_index(chrom, positions, method=, tolerance=)``
    ``int64`` indices along ``variant``, one per position, in the order
    given. On ``ds.la.sel_chrom(chrom)`` they index *within* that chromosome,
    which is what an in-memory per-chromosome array needs.
``counts_at(chrom, positions, method=, tolerance=)``
    ``(len(positions), sample, ancestry)`` int8 counts. Unmatched rows are
    ``-1``, and only the chunks holding matched variants are read.
``at_positions(loci, method=, tolerance=, samples=, aggregate=)``
    A table keyed by a DataFrame of loci (see below).

Without ``tolerance``, ``nearest`` matches every position on a chromosome
present in the Dataset, however far it lies from the closest variant. Set a
``tolerance`` for marker callsets unless the markers cover the whole span you
query. ``stepwise`` ignores ``tolerance``.

The indexed access pattern for QTL mapping
------------------------------------------

For many genes or SNPs on a chromosome, hold that chromosome's counts in
memory once and index them, rather than querying the lazy Dataset per gene:

.. code-block:: python

   chrom = ds.la.sel_chrom("chr21")
   counts = chrom.la.counts.values                          # (variants, samples, ancestries) int8
   idx = chrom.la.locus_index("chr21", snp_positions)       # one segment per SNP, -1 = uncovered
   H = counts[idx[idx >= 0]]                                 # local ancestry per SNP

The same indices give haplotype codes for joining to phased genotypes
(:doc:`../examples/allele_ancestry`). When many positions share a variant,
deduplicate before reading:

.. code-block:: python

   import numpy as np

   ok = idx >= 0
   uniq, inverse = np.unique(idx[ok], return_inverse=True)
   hap = np.asarray(chrom.la.haplotypes.isel(variant=uniq).values)[inverse]

Ancestry at a table of loci
---------------------------

``at_positions`` takes a DataFrame with ``chrom`` and ``pos`` columns (rename
them with ``chrom_col=`` / ``pos_col=``), carries every other column through,
and keeps the row order:

.. code-block:: python

   import pandas as pd

   loci = pd.DataFrame({"chrom": ["chr1", "chr2", "chr1"],
                        "pos": [60_000, 150_000, 500_000],
                        "gene": ["A", "B", "C"]})
   ds.la.at_positions(loci)

.. code-block:: text

     chrom     pos gene  matched  n_samples  n_haplotypes  EUR_haplotypes  EUR_fraction  AFR_haplotypes  AFR_fraction
   0  chr1   60000    A     True          3             6             2.0      0.333333             4.0      0.666667
   1  chr2  150000    B     True          3             6             2.0      0.333333             4.0      0.666667
   2  chr1  500000    C    False          3             0             NaN           NaN             NaN           NaN

- ``matched`` is ``False`` when no variant matches; such rows carry ``NaN``.
- ``n_haplotypes`` counts **called** haplotypes only, so samples with a missing
  call drop out of the denominator.
- ``samples=[...]`` restricts the samples, and ``aggregate=False`` returns one
  row per locus and sample with ``<ancestry>_copies``:

.. code-block:: python

   ds.la.at_positions(loci, samples=["Sample_1"], aggregate=False)

.. code-block:: text

     chrom     pos gene  matched sample_id  EUR_copies  AFR_copies
   0  chr1   60000    A     True  Sample_1         1.0         1.0
   1  chr2  150000    B     True  Sample_1         2.0         0.0
   2  chr1  500000    C    False  Sample_1         NaN         NaN
