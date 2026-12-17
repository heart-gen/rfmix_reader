Phase correction
================

Local-ancestry callers inherit the switch errors of the phasing they were run
on. Along a heterozygous stretch (one EUR haplotype, one AFR haplotype) a
switch error flips which haplotype carries which ancestry. ``ds.la.phase()``
detects these switches from each sample's own posteriors, as gnomix does, and
exchanges the two haplotypes wherever the track says "switched". It needs no
reference panel.

.. code-block:: python

   from rfmix_reader import open_rfmix, PhasingConfig

   ds = open_rfmix("rfmix_out/", source="fb", keep_posteriors=True,
                   cache_dir="la_cache_fb/", chrom="21")
   phased = ds.la.phase(config=PhasingConfig(window_size=50, min_block_len=20,
                                             posterior_margin=0.2))
   phased["phase_swapped"].sum("variant").values     # exchanged loci per sample

The algorithm
-------------

1. **Heterozygous blocks.** Find runs where the two haplotypes carry different
   ancestries and the unordered pair is constant, at least ``min_block_len``
   variants long.
2. **Window scores.** Score each window of ``window_size`` variants inside a
   block by ``(p0[a] + p1[b]) - (p0[b] + p1[a])`` against the block-start
   orientation ``(a, b)``, where ``p0``/``p1`` are the two haplotypes'
   posteriors. Scores run from −2 (clearly swapped) to +2 (clearly in
   phase). A window with ``|score| < posterior_margin`` is uninformative and
   inherits the previous window's state.
3. **Swap.** Exchange the two haplotypes, codes and posteriors, wherever the
   state is "switched". This is equivalent to gnomix's successive tail flips.

Without posteriors (``.msp``, FLARE, haptools, or ``.fb`` opened without
``keep_posteriors``) one-hot hard calls are used instead, which carry much
less signal. Open ``.fb.tsv`` with ``keep_posteriors=True`` for phasing.

The result
----------

``phase`` returns a new Dataset:

- ``haplotype_ancestry`` (and ``posterior``) in the corrected orientation;
- ``phase_swapped`` ``(variant, sample)`` bool, ``True`` where the haplotypes
  were exchanged;
- ``attrs["phased"] = True`` and ``attrs["phasing_method"]``.

Phasing never changes ``ds.la.counts``, only which haplotype carries which
ancestry. It matters for analyses that follow one haplotype along the
chromosome, such as ancestry tract lengths.

It does not change which ancestry an allele sits on at a site. The caller
inferred ancestry on the same phased haplotypes that carry the alleles, so
where ``phase`` exchanges the two ancestry haplotypes, the alleles have to be
exchanged with them, and each allele keeps the ancestry it had. The LoGicAl
export (:doc:`logical`) does this with the ``phase_swapped`` mask
automatically, and :doc:`../examples/allele_ancestry` shows how to do it by
hand; either way the per-site results are the same as on the uncorrected
Dataset. Exchanging the ancestry without the alleles would pair each allele
at those cells with the other haplotype's ancestry.

``phase`` works on **one chromosome**; select it first with
``ds.la.sel_chrom(chrom)`` or open with ``chrom=``.

:class:`~rfmix_reader.processing.phase.PhasingConfig`
------------------------------------------------------

===================== ========= ================================================================
Field                 Default   Meaning
===================== ========= ================================================================
``window_size``       50        variants per window; switches happen only at window boundaries
``min_block_len``     20        shortest heterozygous block considered
``posterior_margin``  0.2       gnomix only: windows with ``|score|`` below this are uninformative
``max_mismatch_frac`` 0.5       reference method only: windows both references mismatch by more
                                than this are uninformative
``verbose``           False     per-sample diagnostics
===================== ========= ================================================================

Larger windows smooth more and flip less often. Tune them on a simulation with
known truth (:doc:`../examples/simulation`) rather than on real data.

Whole chromosomes to disk
-------------------------

``phase_rfmix_chromosome_to_zarr`` reads, phases and writes one chromosome
in a single call. ``merge_phased_zarrs`` concatenates per-chromosome stores:

.. code-block:: python

   from rfmix_reader.processing.phase import phase_rfmix_chromosome_to_zarr, merge_phased_zarrs

   for c in ["21", "22"]:
       phase_rfmix_chromosome_to_zarr("rfmix_out/", None, None, f"phased/chr{c}.zarr",
                                      chrom=c, cache_dir="la_cache_fb/")

   phased = open_local_ancestry("phased/")                 # reopen like a cache
   merge_phased_zarrs(["phased/chr21.zarr", "phased/chr22.zarr"], "phased_all.zarr")

The two ``None`` arguments are the reference inputs, which only
``method="reference"`` uses. The default ``source="fb"`` reads the
posteriors. Pass ``cache_dir`` so they are streamed to Zarr instead of being
held in memory. The merge is also available as a command:

.. code-block:: bash

   merge-phased-zarrs phased_all.zarr phased/chr21.zarr phased/chr22.zarr

The reference-panel method
--------------------------

``method="reference"`` keeps the previous matcher for comparison only. It
compares ancestry labels against reference-panel *allele* codes, which is not
a sound test of phase. It needs reference VCFs converted to Zarr and a
two-column annotation table:

.. code-block:: bash

   pip install "rfmix-reader[reference]"
   prepare-reference refs/ 1kg_chr21.vcf.gz 1kg_chr22.vcf.gz   # bgzipped and indexed

.. code-block:: python

   phased = ds.la.phase("refs/", "panel_groups.tsv", method="reference")

``panel_groups.tsv`` holds ``sample_id`` and ``group`` columns; ``groups=``
selects which groups to use.

Phase validity of the input
---------------------------

No correction can recover haplotype phase that the input never had. A callset
run on pseudo-phased genotypes looks well formed but carries no
haplotype-resolved information. Check before you rely on it: in a truly phased
cohort, the two haplotypes have the same mean ancestry on every chromosome.
:doc:`../examples/cohort_qc` shows that check. Join local ancestry only to the
phased VCF the caller was run on; another phasing of the same samples orients
the haplotypes independently.
