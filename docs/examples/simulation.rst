From a haptools simulation to a validated Dataset
=================================================

Simulated admixture gives local ancestry with known truth, which is the only
way to measure a caller's accuracy or to tune phase correction. This example
follows the simulation pipeline of the rfmix-reader benchmarking study
(``01_simulation_design``): simulate with haptools, call with RFMix and FLARE,
and compare everything through one Dataset API.

1. Split the reference panel
----------------------------

Draw the simulation's founders and the callers' reference panel from
**disjoint** sets of individuals. If the same haplotypes are both copied into
the admixed samples and used as reference, the problem is degenerate: RFMix's
accuracy is inflated, and FLARE's model can collapse onto a single ancestry.
Also drop close relatives of the founders from the reference.

Restrict the panel to the span of the genetic map. Variants past the map have
no cM coordinate for the callers, and haptools 0.4 leaves genotypes beyond the
last breakpoint uninitialised:

.. code-block:: bash

   MAP_START=$(awk 'NR == 1 {print $4}' chr21.map)
   MAP_END=$(awk 'END {print $4}' chr21.map)
   for half in founders ref; do
       bcftools view -r chr21:${MAP_START}-${MAP_END} -m2 -M2 -v snps -S ${half}.ids \
           --force-samples -Oz -o ${half}.chr21.vcf.gz panel.chr21.vcf.gz
       bcftools index -t ${half}.chr21.vcf.gz
   done

2. Simulate
-----------

``--pop_field`` writes the per-allele ``POP`` field, which is the truth
``open_simu`` parses. Without it the output has genotypes only.

.. code-block:: bash

   haptools simgenotype --model model.dat --mapdir maps/ --chroms 21 --seed 42 \
       --ref_vcf founders.chr21.vcf.gz --sample_info founders.pops \
       --pop_field --out sim.chr21.vcf.gz

3. Reheader and index
---------------------

haptools writes the contig without its length, and ``open_simu`` chunks the
file by that length. A missing length is an error; a wrong one silently
truncates the data. Copy the length from the reference:

.. code-block:: bash

   LEN=$(bcftools view -h ref.chr21.vcf.gz \
         | sed -n 's/^##contig=<ID=chr21,length=\([0-9]*\).*/\1/p' | head -n 1)
   bcftools view -h sim.chr21.vcf.gz \
       | sed "s/^##contig=<ID=chr21>$/##contig=<ID=chr21,length=${LEN}>/" > header.txt
   bcftools reheader -h header.txt -o simu/chr21.vcf.gz sim.chr21.vcf.gz
   tabix -p vcf simu/chr21.vcf.gz
   mv sim.chr21.bp simu/chr21.bp          # breakpoints: <vcf name>.bp, next to the VCF

``open_simu`` reads the ancestry labels from ``<name>.bp`` next to
``<name>.vcf.gz`` when it exists, and otherwise from the first records'
``POP`` values. Depending on the haptools version, the breakpoint file is
written as ``sim.chr21.bp`` or ``sim.chr21.vcf.gz.bp``.

4. Call local ancestry
----------------------

Run RFMix and FLARE on ``simu/chr21.vcf.gz`` against ``ref.chr21.vcf.gz``.
FLARE matches the map's chromosome column to the VCF contig literally, so a
map that says ``21`` must be rewritten to ``chr21`` when the VCF says
``chr21``. RFMix writes ``.msp.tsv``, ``.fb.tsv`` and ``.rfmix.Q`` side by
side; ``open_rfmix`` picks the format with ``source=``.

5. Open everything the same way
-------------------------------

.. code-block:: python

   from rfmix_reader import open_simu, open_rfmix, open_flare

   truth = open_simu("simu/", cache_dir="cache/truth/", n_threads=8)
   rfmix = open_rfmix("rfmix_out/", source="fb", keep_posteriors=True, cache_dir="cache/fb/")
   flare = open_flare("flare_out/", cache_dir="cache/flare/")

   truth.la.ancestries, rfmix.la.ancestries, flare.la.ancestries
   # haptools labels are sorted; RFMix and FLARE keep their own order

Keep each source in its own cache directory (:ref:`the-cache`). Pass
``overwrite=True`` whenever you rerun a step with the same output paths.

6. Compare to the truth
-----------------------

The callers report ancestry on their own grids, so look up the truth at each
caller variant, and map labels by **name**, never by code:

.. code-block:: python

   import numpy as np

   def agreement(call, truth, chrom="chr21"):
       """Fraction of called haplotypes whose ancestry matches the simulated truth."""
       c = call.la.sel_chrom(chrom)
       t = truth.la.sel_chrom(chrom)
       idx = t.la.locus_index(chrom, c["variant_position"].values, method="nearest")
       ok = idx >= 0
       samples = [s for s in c.la.samples if s in set(t.la.samples)]
       ci = [c.la.samples.index(s) for s in samples]
       ti = [t.la.samples.index(s) for s in samples]
       hc = np.asarray(c.la.haplotypes.values)[ok][:, ci]          # (L, S, 2)
       ht = np.asarray(t.la.haplotypes.isel(variant=idx[ok]).values)[:, ti]
       # translate the caller's codes into the truth's code space by label
       lut = np.array([t.la.ancestries.index(a) for a in c.la.ancestries], dtype=np.int8)
       hc = np.where(hc >= 0, lut[np.clip(hc, 0, None)], -1)
       valid = (hc >= 0) & (ht >= 0)
       return float((hc[valid] == ht[valid]).mean())

   agreement(rfmix, truth), agreement(flare, truth)

This compares haplotype by haplotype, so it measures phase as well as
ancestry. For a phase-free comparison, compare ``la.counts`` instead.
Run the same check before and after ``ds.la.phase()`` to see what phase
correction recovers (:doc:`../guide/phasing`).

Posterior calibration
---------------------

``rfmix.la.posterior`` is ``(variant, sample, 2, K)`` float32 and can be large.
Reduce it in tiles rather than with ``.values`` on the whole array. For
example, collect the margin between the top two posteriors of every called
haplotype:

.. code-block:: python

   post = rfmix.la.posterior
   row_bytes = int(np.prod(post.shape[1:])) * 4
   step = max(1, (64 << 20) // row_bytes)                     # ~64 MB per tile
   margins = []
   for lo in range(0, post.sizes["variant"], step):
       p = post.isel(variant=slice(lo, lo + step)).values
       top2 = np.sort(p, axis=-1)[..., -2:]
       m = top2[..., 1] - top2[..., 0]
       margins.append(m[p.sum(-1) > 0])                         # called haplotypes only
   margins = np.concatenate(margins)
