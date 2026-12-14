Ancestry-specific allele frequencies (LoGicAl)
==============================================

`LoGicAl <https://github.com/student-jw/LoGicAl>`_ (Wang & Zöllner,
*Bioinformatics* 2026, doi:10.1093/bioinformatics/btag752) estimates
ancestry-specific allele frequencies in admixed samples, modelling the
uncertainty of both the local-ancestry call and the genotype call. Its
probability-based methods take, per site and individual, the two haplotype
posteriors that only ``.fb.tsv`` carries.

``ds.la.to_logical`` aligns that posterior tensor with the phased VCF the
caller was run on and writes a per-chromosome **bundle**. The R helper copied
into the bundle turns it into ``run_logical()`` calls. The estimation itself
stays in LoGicAl. This needs the ``io`` extra, plus R packages listed in
:doc:`../install`.

Quick start
-----------

.. code-block:: python

   ds = open_rfmix("rfmix_out/", source="fb", keep_posteriors=True,
                   cache_dir="la_cache_fb/", chrom="21")
   bundle = ds.la.to_logical("phased/chr21.vcf.gz", "logical/")   # -> logical/chr21/

.. code-block:: bash

   rfmix-reader export-logical la_cache_fb/ phased/chr21.vcf.gz logical/ --chrom chr21
   Rscript logical/chr21/logical_run.R --bundle logical/chr21 --method pg --out chr21.pg.tsv

``--method`` is one of LoGicAl's ``pg``, ``ag``, ``pl``, ``al``, ``phase_pg``
or ``phase_ag``. ``phase_ag`` needs only ``arrow`` and ``jsonlite`` and makes a
useful first check. ``pl`` and ``al`` need genotype likelihoods (``PL`` or
``GL`` in the VCF). Many imputed or reference panels do not have them, and
the helper reports those methods as unsupported.

The helper writes one row per site: ``chrom``, ``pos``, ``id``, ``ref``,
``alt``, ``window``, ``distance``, ``method``, ``n_used`` (individuals),
``n_dropped``, ``n_haplotypes``, one ``<ancestry>_freq`` column per ancestry
(for the VCF **ALT** allele) and ``error`` (empty when the site was
estimated). Other options: ``--files 0,1,...`` (a subset of the bundle's
files, for parallel jobs), ``--min-n``, ``--maxiter``, ``--tol`` and
``--threads``.

Requirements
------------

**Haplotype order.** Haplotype 1 of the Dataset must be the first allele of
the VCF genotype. That holds when local ancestry was inferred from that same
phased VCF, and not otherwise. A ``phase_swapped`` mask from
:doc:`ds.la.phase <phasing>` is applied automatically
(``apply_phase_swaps=False`` / ``--ignore-phase-swaps`` keeps the VCF phase).

**Biallelic sites.** Multi-allelic records are skipped, not split. Run
``bcftools norm -m -any`` first if they matter. After splitting, several
records share one position, so key every site by
``(chrom, pos, ref, alt)`` when you join results, never by position alone.

**Missing data.** LoGicAl has no missing-value handling. For each site the
helper drops every individual with a missing input for the chosen method.
The closed-form ``phase_ag`` is evaluated per haplotype, so an individual
with one unlabelled haplotype still contributes the other.

Options of ``to_logical``
-------------------------

``chrom``
    Required when the Dataset holds several chromosomes. The CLI loops over
    every chromosome in the cache unless ``--chrom`` is given.
``samples`` / ``--samples FILE``
    Restrict to these sample IDs. Samples present on only one side are
    dropped and listed in the manifest.
``method`` / ``--method``
    How a VCF site is mapped to a grid row: ``nearest`` (default for ``.fb``,
    FLARE and haptools point grids) or ``stepwise`` (default for ``.msp``
    segments, where the distance is 0 inside the segment).
``max_distance`` / ``--max-distance``
    With ``nearest``, drop sites farther than this many bp from any CRF
    point.
``region`` / ``--region START-END``
    1-based inclusive position range.
``snps_only`` / ``--snps-only``
    Skip indels and other non-SNP records.
``sites_per_file`` / ``--sites-per-file`` (20,000)
    Sites per ``sites-<k>``/``genotypes-<k>`` pair. One file's genotype table
    is held in memory, so lower this for very large cohorts.
``windows_per_file``
    Grid rows per ``posterior-<j>`` file (default: the Dataset's chunk
    length).
``write_r_helper`` / ``--no-r-helper``
    Copy ``logical_run.R`` into the bundle.

What the bundle holds
---------------------

.. code-block:: text

   logical/chr21/
     manifest.json            provenance and layout
     samples.parquet          sample_idx, sample_id, dataset_idx, vcf_idx
     windows.parquet          window, pos, end   (one row per Dataset variant)
     posterior-<j>.parquet    window, sample_idx, hap, label (1..K, 0 = no call)[, p_<ancestry>]
     sites-<k>.parquet        site, pos, id, ref, alt, is_snp, window, distance, n_called, n_phased, file
     genotypes-<k>.parquet    site, sample_idx, g, h1, h2 (int8, -1 missing)[, gl_00, gl_10, gl_01, gl_11]
     skipped_sites.parquet    pos, ref, alt, reason
     logical_run.R

The posterior tensor stays on its native grid (one row per CRF point or
``.msp`` segment), and every site points to one grid row (``window``) with its
distance in bp. Nothing of size ``sites × samples × 2 × K`` is ever
materialised. ``g`` is the ALT dosage, and ``h1``/``h2`` are the ALT allele on
each haplotype (``-1`` for an unphased heterozygote). Skipped sites carry a
reason: ``multiallelic``, ``no_alt``, ``non_snp``, ``no_window``,
``beyond_max_distance`` or ``all_missing``.

:func:`~rfmix_reader.ops.logical.read_manifest` returns ``manifest.json`` as a
dict (it is also stamped into every table's Arrow metadata). The fields most
worth checking are:

.. code-block:: python

   from rfmix_reader.ops.logical import read_manifest

   m = read_manifest("logical/chr21")
   m["samples"]     # n_dataset, n_vcf, n_matched, dropped_dataset, dropped_vcf
   m["sites"]       # n_vcf_records, n_exported, skipped {reason: n}, distance {max, p50, p99}
   m["layout"]      # n_samples, n_windows, sites_per_file, files: [{k, n_sites, ...}]
   m["has_posterior"], m["ancestries"], m["mapping"], m["phase_swaps"]

A cohort run
------------

Across many chromosomes and methods, export once per chromosome and run the
R helper once per ``(chromosome, file, method)``. Those runs are independent,
so they suit a job array:

.. code-block:: bash

   rfmix-reader convert fb rfmix_out/ la_cache_fb/ --keep-posteriors
   rfmix-reader export-logical la_cache_fb/ phased/all.vcf.gz logical/ --snps-only

.. code-block:: python

   import itertools
   from rfmix_reader.ops.logical import read_manifest

   tasks = []
   for chrom in ["chr21", "chr22"]:
       m = read_manifest(f"logical/{chrom}")
       for f, method in itertools.product(m["layout"]["files"], ["pg", "phase_pg", "phase_ag"]):
           tasks.append(f"Rscript logical/{chrom}/logical_run.R --bundle logical/{chrom} "
                        f"--method {method} --files {f['k']} --out out/{chrom}.{f['k']}.{method}.tsv")

Check the alignment before you trust the estimates.
:func:`~rfmix_reader.ops.logical.closed_form_frequencies` computes the
``phase_ag`` estimator in numpy, and the R helper's ``phase_ag`` reproduces it
exactly. Join the two on ``(chrom, pos, ref, alt)``:

.. code-block:: python

   import numpy as np, pandas as pd
   from rfmix_reader.ops.logical import closed_form_frequencies

   ref = closed_form_frequencies("logical/chr21")                 # numpy reference
   r = pd.read_csv("out/chr21.0.phase_ag.tsv", sep="\t")          # the R helper
   key = ["chrom", "pos", "ref", "alt"]
   both = ref.merge(r, on=key, suffixes=("_py", "_r"))
   for a in m["ancestries"]:
       assert np.allclose(both[f"{a}_freq_py"], both[f"{a}_freq_r"], equal_nan=True)

``closed_form_frequencies`` returns ``chrom``, ``pos``, ``id``, ``ref``,
``alt``, ``window``, ``n_used``, ``n_haplotypes`` and ``<ancestry>_freq`` /
``<ancestry>_n`` per ancestry. ``min_haplotypes=`` sets the smallest
per-ancestry haplotype count that yields a frequency.

Workarounds in the helper
-------------------------

The helper works around three defects of LoGicAl 0.1.0, all reported
upstream:

- ``phase_ag`` is computed in the script, because
  ``run_logical(method = "phase_ag")`` references an undefined ``npop``.
- ``par0 = rep(1/K, K)`` is always passed, so the label-based methods see
  every ancestry even at sites where one has no haplotype.
- ``SQUAREM`` is attached, because LoGicAl's NAMESPACE does not import it.

Not yet supported: interpolating posteriors between CRF points (the exporter
uses the nearest point) and FLARE's ``ANP1``/``ANP2`` probabilities.
