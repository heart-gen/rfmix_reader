Input formats
=============

Every reader returns the same Dataset (see :doc:`dataset`); they differ only
in what they parse and what the source carries.

=================================== ===================================================== ==========================================
Source                              Call                                                  Unit of a ``variant`` row
=================================== ===================================================== ==========================================
RFMix ``.msp.tsv`` (+ ``.rfmix.Q``)  ``open_rfmix(path)``                                 a segment (``segment_end > variant_position``)
RFMix ``.fb.tsv`` (+ ``.rfmix.Q``)   ``open_rfmix(path, source="fb", keep_posteriors=…)``  a CRF point (``segment_end == variant_position``)
FLARE ``.anc.vcf.gz``                ``open_flare(path)``                                 a marker
haptools ``simgenotype`` VCF         ``open_simu(path)``                                  a marker
an existing cache                    ``open_local_ancestry(cache_dir)``                   whatever the cache was built from
=================================== ===================================================== ==========================================

:func:`rfmix_reader.convert` writes the cache without returning a Dataset
(``fmt`` is one of ``"msp"``, ``"fb"``, ``"flare"`` or ``"haptools"``). The
command-line equivalent is ``rfmix-reader convert`` (see :doc:`../cli`).

Finding the files
-----------------

``path`` can be a directory, a single file or a path prefix:

.. code-block:: python

   open_rfmix("rfmix_out/")                 # every chromosome in the directory
   open_rfmix("rfmix_out/chr21.msp.tsv")    # one file
   open_rfmix("rfmix_out/run_")             # run_chr1.msp.tsv, run_chr2.msp.tsv, ...
   open_rfmix("rfmix_out/", chrom="21")     # one chromosome

The chromosome is read from the file name (``chr21``, ``_21.``, ...).
``chrom="21"`` and ``chrom="chr21"`` are equivalent here and in every
accessor method, so a store labelled ``chr21`` can be queried with ``"21"``.

Common keyword arguments of ``open_rfmix``, ``open_flare``, ``open_simu`` and
``convert``:

``cache_dir``
    Stream each chromosome into ``<cache_dir>/<chrom>.zarr`` and reopen it
    lazily. Without it the Dataset is built in memory, which is fine for
    ``.msp.tsv`` and small inputs. See :ref:`the-cache`.
``overwrite``
    Rebuild a store that already exists. The default reuses it if it matches
    the request, and raises an error otherwise (see :ref:`the-cache`). A
    rebuild replaces the store for every process that uses the directory, so
    run it only when no other job is reading the cache
    (:ref:`overwrite-in-use`).
``chunk_rows``
    Rows per parsing chunk, which is also the Zarr chunk length along
    ``variant`` (default 10,000). See :doc:`performance`.
``verbose``
    Progress bars while writing the cache.

RFMix: ``.msp.tsv`` or ``.fb.tsv``
----------------------------------

RFMix writes both, side by side, from the same run. Point either reader at
the output directory:

.. code-block:: python

   msp = open_rfmix("rfmix_out/", cache_dir="cache_msp/")                       # default
   fb  = open_rfmix("rfmix_out/", source="fb", keep_posteriors=True,
                    cache_dir="cache_fb/")

Use ``.msp.tsv`` (the default) for hard calls. It is small, so it parses
quickly and fits in memory. Each row is a segment of constant ancestry, so a
position is matched to the segment that contains it (``method="stepwise"``).

Use ``.fb.tsv`` when you need the **posteriors**, for example:

- gnomix-style phase correction (:doc:`phasing`);
- the probability-based LoGicAl methods (:doc:`logical`);
- any analysis that weights calls by their uncertainty.

Each row is a CRF point. The hard call is the per-haplotype argmax of the
posteriors, and a haplotype with no posterior mass is ``-1``. Posteriors are
stored only with ``keep_posteriors=True``. They are ``float32`` and
``variants × samples × 2 × ancestries`` in size, so always give a
``cache_dir`` with them (``open_rfmix`` warns otherwise).

Keep the two in **separate cache directories**. Both write ``<chrom>.zarr``,
and a cache directory holds one store per chromosome; opening one format into
a directory that holds the other raises an error instead of returning the
wrong data.

``.rfmix.Q`` supplies ``global_ancestry``. If it is missing,
global ancestry is derived from the local calls instead, weighted by length:
every base pair from the chromosome's first row to its last counts once.
Bases inside a row's interval ``[variant_position, segment_end]`` belong to
that row, and the bases between two rows are split equally between them, so
a contiguous segment weighs its length and a marker weighs half the distance
to its neighbours. The fraction of an ancestry is the weight of the
haplotypes called with it over the weight of all called haplotypes.
:func:`~rfmix_reader.formats.global_ancestry.row_weights` gives the weight of
each row. Before this release the fallback counted rows without weighting;
caches built then keep those values until rebuilt with ``overwrite=True``.

FLARE
-----

.. code-block:: python

   ds = open_flare("flare_out/", cache_dir="la_cache/")

The reader decodes ``AN1``/``AN2`` into codes in the order of the
``##ANCESTRY=<EUR=0,AFR=1>`` header line, and takes global ancestry from
``.global.anc.gz`` when it is present. FLARE output is per marker, so query
it with ``method="nearest"`` (see :doc:`queries`). The ``ANP1``/``ANP2``
probabilities are not read.

.. _haptools:

haptools
--------

``open_simu`` reads the ``POP`` FORMAT field that
``haptools simgenotype --pop_field`` writes. Without ``--pop_field`` the VCF
holds genotypes only and there is nothing to parse. Ancestry labels come from
the ``.bp`` file next to the VCF (or the first records' ``POP`` values) and
are **sorted**, because haptools defines no order. haptools writes no
global-ancestry file, so ``global_ancestry`` is always derived from the calls,
weighted by length as described for RFMix above.

The reader pulls tabix regions of ``region_bp`` (default 1 Mb) in parallel
(``n_threads``, default 4) and chunks the chromosome by the **contig length
declared in the VCF header**. haptools writes ``##contig=<ID=chr21>`` with no
length, so reheader every file first. A missing length is an error, but a
**wrong length silently truncates the data** to the declared span. Take the
length from the reference panel the simulation was drawn from:

.. code-block:: bash

   CHR=21
   LEN=$(bcftools view -h ref.chr${CHR}.vcf.gz \
         | sed -n "s/^##contig=<ID=chr${CHR},length=\([0-9]*\).*/\1/p" | head -n 1)
   bcftools view -h sim.chr${CHR}.vcf.gz \
       | sed "s/^##contig=<ID=chr${CHR}>$/##contig=<ID=chr${CHR},length=${LEN}>/" > header.txt
   bcftools reheader -h header.txt -o simu/chr${CHR}.vcf.gz sim.chr${CHR}.vcf.gz
   tabix -p vcf simu/chr${CHR}.vcf.gz

.. code-block:: python

   ds = open_simu("simu/", cache_dir="la_cache/", n_threads=8)

Opening a whole chromosome single-threaded is slow. Give ``n_threads`` the
cores you have. Workers are separate processes where ``fork`` is available,
and threads otherwise (including inside daemonic processes).
:doc:`../examples/simulation` walks through the whole simulation pipeline.

Building a Dataset yourself
---------------------------

Output from another caller, or arrays you already hold, can be turned into a
schema Dataset with :func:`~rfmix_reader.core.schema.build_dataset`. That Dataset then has
the ``ds.la`` accessor and every operation:

.. code-block:: python

   from rfmix_reader import build_dataset

   ds = build_dataset(chrom, pos, end, hap_codes, samples, ancestries,
                      source_format="mytool")

``hap_codes`` is ``(variant, sample, 2)`` int8 with ``-1`` for a missing
call. ``end`` may be ``None`` for a marker callset, in which case it is set
equal to ``pos``. ``posterior=`` and ``global_ancestry=`` are optional; a
Dataset built without ``global_ancestry`` returns ``None`` from
``ds.la.global_ancestry``. :func:`~rfmix_reader.core.schema.validate` checks a Dataset against the schema, and
:func:`~rfmix_reader.core.schema.concat_datasets` joins per-chromosome Datasets.
:func:`~rfmix_reader.core.legacy.from_legacy` converts the pre-0.6
``(loci_df, g_anc, admix)`` triple.
