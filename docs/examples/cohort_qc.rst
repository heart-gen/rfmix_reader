Cohort ancestry summary and phase-validity check
================================================

Two cohort-level summaries computed from the haplotype codes alone, adapted
from the rfmix-reader benchmarking study (``application/cohort_summary.py``
and ``application/ancestry_qc.py``):

- per donor and chromosome: length-weighted ancestry fractions, missing-call
  rate and the number of ancestry switches;
- per callset: whether the two haplotypes look truly phased.

Both work for every reader. They differ only in how much genome a row stands
for.

Row spans
---------

A ``.msp.tsv`` row is a segment, so it covers ``segment_end - variant_position
+ 1`` bp. A marker row (FLARE, haptools, ``.fb``) has ``segment_end ==
variant_position``. Weighting it by 1 bp would make dense marker regions
dominate, so a marker's call is taken to hold until the next marker:

.. code-block:: python

   import numpy as np

   def row_spans(pos, end):
       """Base pairs each Dataset row stands for, and whether the callset is per-marker."""
       pos = np.asarray(pos, dtype=np.int64)
       end = np.asarray(end, dtype=np.int64)
       marker = bool(np.all(end == pos))
       if marker:
           span = np.empty(len(pos), dtype=np.int64)
           span[:-1] = np.diff(pos)
           span[-1] = 1
           return np.maximum(span, 1), True
       return np.maximum(end - pos + 1, 1), False

Per-donor summary
-----------------

One chromosome at a time, so only one chromosome's codes are in memory:

.. code-block:: python

   import pandas as pd
   from rfmix_reader import open_local_ancestry

   ds = open_local_ancestry("la_cache/")
   anc = ds.la.ancestries
   rows = []
   for c in ds.la.chromosomes:
       sub = ds.la.sel_chrom(c)
       hap = np.asarray(sub.la.haplotypes.values)                # (L, S, 2) int8
       span, _ = row_spans(sub["variant_position"].values, sub["segment_end"].values)
       w = span[:, None, None].astype(float)
       valid = hap >= 0
       called = (w * valid).sum(axis=(0, 2))                     # called bp per donor (both haplotypes)
       # a switch needs both adjacent rows called: -1 -> k and k -> -1 are missingness, not ancestry
       both_called = valid[1:] & valid[:-1]
       switches = ((hap[1:] != hap[:-1]) & both_called).sum(axis=0)   # (S, 2)
       out = {"sample_id": sub.la.samples, "chrom": c,
              "missing_rate": (w * ~valid).sum(axis=(0, 2)) / (2 * span.sum()),
              "switches_hap1": switches[:, 0],
              "switches_hap2": switches[:, 1]}
       for k, a in enumerate(anc):
           out[f"{a}_fraction"] = (w * (hap == k)).sum(axis=(0, 2)) / called
       rows.append(pd.DataFrame(out))
   summary = pd.concat(rows, ignore_index=True)

The fractions are comparable across callers because they are weighted by
genome span. ``ds.la.global_ancestry`` holds the caller's own estimate, from
``.rfmix.Q`` or ``.global.anc.gz``, which is a useful cross-check. Switch
counts are per row, so a very large count on one donor usually means noisy
calls or a sample problem rather than real admixture.

A switch is counted only between two adjacent rows that are both called, so
missing calls never add switches: the track ``[0, -1, 0]`` has none. A change
of ancestry across a gap (``[0, -1, 1]``) is not counted either, so read the
switch counts together with ``missing_rate``.

Are the haplotypes really phased?
---------------------------------

In a truly phased cohort, two invariants hold on every chromosome:

- **I1:** the cohort-mean ancestry is about the same on every chromosome;
- **I2:** haplotype 1 and haplotype 2 carry the same mean ancestry, because
  which copy is "first" is arbitrary.

A callset run on pseudo-phased input (for example, genotypes with arbitrary
phase) can pass every format check and still fail I2 badly, because the "first"
haplotype is systematically different. A chunked dask reduction computes both
invariants without loading the chromosome:

.. code-block:: python

   import dask
   import dask.array as da

   def haplotype_fractions(sub):
       """(samples, 2, ancestries) length-weighted fractions, NaN where nothing is called."""
       hap = da.asarray(sub.la.haplotypes.data)
       span, _ = row_spans(sub["variant_position"].values, sub["segment_end"].values)
       w = da.from_array(span.astype(np.float32), chunks=hap.chunks[0])[:, None, None]
       den = ((hap >= 0) * w).sum(axis=0)
       nums = [((hap == k) * w).sum(axis=0) for k in range(len(sub.la.ancestries))]
       den, *nums = dask.compute(den, *nums)                    # one pass over the chunks
       num = np.stack(nums, axis=-1)
       with np.errstate(invalid="ignore", divide="ignore"):
           return np.where(den[..., None] > 0, num / den[..., None], np.nan)

   k = ds.la.ancestries.index("AFR")
   for c in ds.la.chromosomes:
       f = haplotype_fractions(ds.la.sel_chrom(c))
       print(c, "hap1 %.3f  hap2 %.3f" % (np.nanmean(f[:, 0, k]), np.nanmean(f[:, 1, k])))

When hap1 and hap2 differ markedly on any chromosome, haplotype-resolved
analyses (:doc:`allele_ancestry`, phase correction, the LoGicAl ``phase_*``
methods) are not valid for that callset. Counts-based analyses
(``ds.la.counts``, global ancestry, diploid QTL covariates) are unaffected,
because they do not depend on which copy is which.
