Ancestry of the allele at GWAS loci
===================================

This example asks: at each risk locus, which ancestral background does each
copy of the ALT allele sit on? Answering it means joining two
haplotype-resolved sources, the local-ancestry call and the phased genotype,
on the same sample, haplotype and position. The pattern is adapted from the
application analyses in the rfmix-reader benchmarking study
(``application/common.py::join_alleles``).

Two rules make the join valid:

- **Same phasing.** Haplotype 1 of the Dataset is the first allele of the VCF
  genotype only when the local ancestry was inferred **from that phased VCF**.
  A different phasing of the same people orients haplotypes independently,
  and joining across them silently mixes backgrounds.
- **Phased calls only.** Use genotypes whose phase flag is set; an unphased
  heterozygote cannot be assigned to a haplotype.

Inputs
------

- a Dataset from any reader (here ``.fb``; ``.msp`` works the same way with
  ``method="stepwise"``);
- the phased, bgzipped and indexed VCF the caller was run on;
- a table of loci with ``chrom``, ``pos``, ``ref``, ``alt`` (in the **VCF's**
  REF/ALT orientation) and an identifier.

GWAS catalogues often report the alleles the other way round from the VCF.
Orient them first: if a locus's ``ref``/``alt`` is the VCF's ALT/REF, swap
them and note it, so you can map results back to the risk allele.
Multi-allelic records should be split (``bcftools norm -m -any``) and keyed by
``(chrom, pos, ref, alt)``.

Read the genotypes
------------------

.. code-block:: python

   import numpy as np
   import pandas as pd
   from cyvcf2 import VCF

   def read_sites_gt(vcf_path, chrom, loci):
       """
       Phased genotypes at biallelic sites.

       Returns gt (n_sites, n_vcf_samples, 2) int8 with -1 for a missing
       allele, phased (n_sites, n_vcf_samples) bool, the VCF sample names,
       and found (n_sites,) bool.
       """
       vcf = VCF(str(vcf_path))
       names = list(vcf.samples)
       n = len(loci)
       gt = np.full((n, len(names), 2), -1, dtype=np.int8)
       phased = np.zeros((n, len(names)), dtype=bool)
       found = np.zeros(n, dtype=bool)
       for i, row in enumerate(loci.itertuples(index=False)):
           for rec in vcf(f"{chrom}:{row.pos}-{row.pos}"):
               if rec.POS == row.pos and rec.REF == row.ref and rec.ALT == [row.alt]:
                   arr = rec.genotype.array()          # (samples, 3): allele 0, allele 1, phased
                   gt[i] = np.where(arr[:, :2] < 0, -1, arr[:, :2])
                   phased[i] = arr[:, 2].astype(bool)
                   found[i] = True
                   break
       vcf.close()
       return gt, phased, names, found

Join
----

.. code-block:: python

   from rfmix_reader import open_rfmix

   ds = open_rfmix("rfmix_out/", source="fb", cache_dir="la_cache_fb/")
   loci = pd.read_csv("gwas_loci.tsv", sep="\t")       # rsid, chrom, pos, ref, alt

   ancestries = np.asarray(ds.la.ancestries, dtype=object)
   frames = []
   for chrom, sub_loci in loci.groupby("chrom", sort=False):
       sub_loci = sub_loci.reset_index(drop=True)
       try:
           sub = ds.la.sel_chrom(chrom)                 # contiguous, lazy
       except KeyError:
           continue                                     # chromosome not in the Dataset

       gt, phased, vcf_names, found = read_sites_gt(f"phased/{chrom}.vcf.gz", chrom, sub_loci)

       # samples on both sides, in Dataset order
       in_vcf = {s: i for i, s in enumerate(vcf_names)}
       common = [s for s in sub.la.samples if s in in_vcf]
       sidx = np.array([sub.la.samples.index(s) for s in common])
       vidx = np.array([in_vcf[s] for s in common])

       # one variant per locus: nearest marker (.fb, FLARE), containing segment (.msp)
       idx = sub.la.locus_index(chrom, sub_loci["pos"].to_numpy(), method="nearest")
       ok = (idx >= 0) & found
       hap = np.full((len(sub_loci), len(common), 2), -1, dtype=np.int8)
       if ok.any():
           uniq, inverse = np.unique(idx[ok], return_inverse=True)
           got = np.asarray(sub.la.haplotypes.isel(variant=uniq).values)[inverse]
           hap[ok] = got[:, sidx]

       g = gt[:, vidx]                                  # (sites, samples, 2)
       use = (hap >= 0) & (g >= 0) & phased[:, vidx][..., None]
       site, samp, h = np.nonzero(use)
       frames.append(pd.DataFrame({
           "rsid": sub_loci["rsid"].to_numpy()[site],
           "chrom": chrom,
           "pos": sub_loci["pos"].to_numpy()[site],
           "sample_id": np.asarray(common, dtype=object)[samp],
           "haplotype": h,
           "ancestry": ancestries[hap[site, samp, h]],
           "alt": g[site, samp, h],                     # 1 = ALT allele on this haplotype
       }))

   long = pd.concat(frames, ignore_index=True)

``long`` has one row per locus, sample and haplotype that has both a called
ancestry and a phased, called allele. The ALT frequency on each background
follows directly:

.. code-block:: python

   freq = (long.groupby(["rsid", "ancestry"])["alt"]
               .agg(alt_count="sum", n_haplotypes="size")
               .assign(alt_freq=lambda d: d.alt_count / d.n_haplotypes))

Add a binomial interval (for example Wilson) before comparing backgrounds, and
treat loci with few haplotypes on a background as uninformative.

Variations
----------

- **Sample IDs differ** between the caller and the VCF: build a dict from
  Dataset ID to VCF ID and use it when computing ``common`` and ``vidx``.
- **Phase-corrected ancestry.** After ``phased = ds.la.phase()`` the ancestry
  haplotypes have been exchanged where ``phased["phase_swapped"]`` is ``True``,
  but the VCF alleles have not. Exchange ``g[..., 0]`` and ``g[..., 1]`` at
  the same (locus, sample) cells before joining, as
  :meth:`~rfmix_reader.core.accessor.LocalAncestryAccessor.to_logical` does.
- **Many loci.** ``sel_chrom`` plus one ``np.unique`` read per chromosome
  touches only the chunks that hold the matched variants. The cost grows with
  the number of loci, not with the chromosome, so there is no need to load
  the chromosome.
- **Ancestry-specific allele frequencies genome-wide** with uncertainty in
  both calls is what LoGicAl does; see :doc:`../guide/logical`.
