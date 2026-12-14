Gene windows and QTL covariates
===============================

Three common gene-level questions, adapted from the isoform teaching module
of the rfmix-reader benchmarking study (``05_app_isoforms``):

1. What ancestry does each donor carry at a gene's TSS?
2. How is ancestry distributed across the gene body?
3. What local-ancestry covariate goes with each SNP in a cis-window?

Open one chromosome
-------------------

.. code-block:: python

   import numpy as np
   import pandas as pd
   from rfmix_reader import open_flare, open_local_ancestry

   open_flare("flare_out/", cache_dir="la_cache/")        # once
   ds = open_local_ancestry("la_cache/", chrom="chr21")    # opens one store, nothing else
   print(ds.la.ancestries)                                 # e.g. ['EUR', 'AFR']: AFR is code 1 here

Ancestry at the TSS
-------------------

FLARE (like ``.fb`` and haptools) calls ancestry at markers, and a TSS is
almost never a marker. The default ``stepwise`` match would leave it
unmatched; use ``nearest``:

.. code-block:: python

   tss = pd.DataFrame({"chrom": ["chr21"], "pos": [26_171_128], "gene": ["APP"]})

   ds.la.at_positions(tss, method="stepwise")["matched"]    # False: not a marker
   per_donor = ds.la.at_positions(tss, method="nearest", aggregate=False)
   per_donor["AFR_copies"].value_counts().sort_index()      # donors with 0 / 1 / 2 AFR copies

For ``.msp.tsv`` the opposite applies: ``stepwise`` finds the segment that
contains the TSS, which is the correct answer.

Across the gene body
--------------------

.. code-block:: python

   body = ds.la.sel_region("chr21", 25_880_550, 26_171_128)   # inclusive; a contiguous slice
   hap = body.la.haplotypes.values                             # (markers, donors, 2) int8
   k = body.la.ancestries.index("AFR")
   called = hap >= 0
   afr_fraction = (hap == k).sum(axis=(0, 2)) / called.sum(axis=(0, 2))   # per donor

``body.la.n_variants`` is the number of markers inside the span. A donor
whose ancestry switches inside the gene shows up as a fraction strictly
between 0 and 1.

cis-window covariates for QTL mapping
-------------------------------------

For thousands of genes, do not query the lazy Dataset once per gene. Load the
chromosome's counts once and index them by SNP:

.. code-block:: python

   chrom = ds.la.sel_chrom("chr21")
   counts = chrom.la.counts.values                    # (markers, donors, ancestries) int8, one read

   snps = pd.read_parquet("genotypes/chr21.snps.parquet")        # variant_id, pos
   idx = chrom.la.locus_index("chr21", snps["pos"].to_numpy(),
                              method="nearest", tolerance=50_000)  # -1 = no marker nearby

   def cis_covariate(gene_tss, window=500_000, ancestry="AFR"):
       """(snps_in_window, donors) local-ancestry dosage for one ancestry."""
       k = chrom.la.ancestries.index(ancestry)
       in_win = (np.abs(snps["pos"].to_numpy() - gene_tss) <= window) & (idx >= 0)
       la = counts[idx[in_win], :, k].astype(np.float32)
       la[la < 0] = np.nan                            # missing call
       return snps.loc[in_win, "variant_id"].to_numpy(), la

``locus_index`` returns indices *within* the chromosome when called on
``sel_chrom``, so they index ``counts`` directly. For segment callsets
(``.msp``) drop ``method``/``tolerance`` and keep the default ``stepwise``.
For a dense covariate at every genotyped SNP written to disk, use
``ds.la.interpolate`` instead (:doc:`../guide/export`).
