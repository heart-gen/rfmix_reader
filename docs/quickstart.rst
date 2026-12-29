Quickstart
==========

This page runs end to end on the small fixtures shipped in the repository:
RFMix ``.msp.tsv`` output for three samples, two ancestries and two
chromosomes. Clone the repository to follow along; the fixtures are plain
files, not git-LFS.

.. code-block:: bash

   git clone https://github.com/heart-gen/rfmix_reader
   cd rfmix_reader
   pip install -e ".[io]"

Open the output
---------------

.. code-block:: python

   from rfmix_reader import open_rfmix

   ds = open_rfmix("tests/data/msp/")
   ds

.. code-block:: text

   <xarray.Dataset> Size: 282B
   Dimensions:             (variant: 8, sample: 3, ploidy: 2, ancestry: 2,
                            contig: 2)
   Coordinates:
       chromosome          (variant) object 64B 'chr1' 'chr1' ... 'chr2' 'chr2'
       variant_position    (variant) int32 32B 10000 50000 90000 ... 100000 140000
       segment_end         (variant) int32 32B 49999 89999 129999 ... 139999 179999
       sample_id           (sample) object 24B 'Sample_1' 'Sample_2' 'Sample_3'
     * ploidy              (ploidy) int8 2B 0 1
     * ancestry            (ancestry) object 16B 'EUR' 'AFR'
     * contig              (contig) object 16B 'chr1' 'chr2'
   Data variables:
       haplotype_ancestry  (variant, sample, ploidy) int8 48B dask.array<chunksize=(4, 3, 2), meta=np.ndarray>
       global_ancestry     (contig, sample, ancestry) float32 48B 0.375 ... 0.75
   Attributes:
       source_format:         msp
       source_files:          [...]
       rfmix_reader_version:  0.8.0

Each ``.msp.tsv`` row is a segment: a ``variant`` here is the segment that
starts at ``variant_position`` and ends at ``segment_end``. Every operation
goes through the ``ds.la`` accessor:

.. code-block:: python

   ds.la.samples        # ['Sample_1', 'Sample_2', 'Sample_3']
   ds.la.ancestries     # ['EUR', 'AFR']  -- the code k means ancestries[k]
   ds.la.chromosomes    # ['chr1', 'chr2']
   ds.la.global_ancestry

.. code-block:: text

     sample_id    EUR    AFR chrom
   0  Sample_1  0.375  0.625  chr1
   1  Sample_2  0.625  0.375  chr1
   2  Sample_3  0.375  0.625  chr1
   3  Sample_1  1.000  0.000  chr2
   4  Sample_2  0.250  0.750  chr2
   5  Sample_3  0.250  0.750  chr2

Counts are derived lazily from the haplotype codes. ``.values`` computes them:

.. code-block:: python

   ds.la.counts                         # (variant, sample, ancestry) int8, dask-backed
   ds.la.counts.isel(variant=0).values  # first segment, every sample

.. code-block:: text

   array([[2, 0],
          [1, 1],
          [0, 2]], dtype=int8)

Cache it
--------

For anything bigger than a toy, give a ``cache_dir``. The first call streams
each chromosome into ``<cache_dir>/<chrom>.zarr``; every later session opens
the cache without touching the source.

.. code-block:: python

   from rfmix_reader import open_local_ancestry

   ds = open_rfmix("tests/data/msp/", cache_dir="la_cache/")   # writes la_cache/chr1.zarr, chr2.zarr
   ds = open_local_ancestry("la_cache/")                       # later: lazy, instant
   ds = open_local_ancestry("la_cache/", chrom="chr2")         # one chromosome only

The same conversion from the shell:

.. code-block:: bash

   rfmix-reader convert msp tests/data/msp/ la_cache/
   rfmix-reader info la_cache/

.. code-block:: text

   variants:   8
   samples:    3
   ancestries: EUR, AFR
   chromosomes: chr1, chr2
   posterior:  no
   source:     msp

.. note::

   An existing ``la_cache/chr1.zarr`` is reused only when it matches the
   request: same format and source files, posteriors if asked for, and a
   complete write. Otherwise ``open_rfmix`` raises an error naming the
   reason; pass ``overwrite=True`` or use a fresh directory. See
   :ref:`the-cache`, and :ref:`cache-troubleshooting` for each error.

Query positions
---------------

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

Position 500,000 lies beyond the last segment, so ``matched`` is ``False``.
For per-sample copies use ``aggregate=False``; for raw indices into the
arrays use ``ds.la.locus_index`` (see :doc:`guide/queries`).

Export
------

.. code-block:: python

   ds.la.to_bed("Sample_2")                      # constant-ancestry intervals
   ds.la.to_parquet("out/", prefix="la")         # out/la.chr1-0.parquet, out/la.chr2-0.parquet

.. code-block:: text

     chromosome   start     end  Sample_2_EUR  Sample_2_AFR
   0       chr1   10000   89999             1             1
   1       chr1   90000  129999             2             0
   2       chr1  130000  169999             1             1
   3       chr2   20000   59999             0             2
   4       chr2   60000  139999             1             1
   5       chr2  140000  179999             0             2

Where next
----------

- :doc:`guide/formats` covers which reader to use for your caller and what
  each one needs on disk.
- :doc:`guide/dataset` explains the data model, missing calls and the cache.
- :doc:`examples/allele_ancestry` joins local ancestry to phased genotypes,
  which is the most common downstream analysis.
