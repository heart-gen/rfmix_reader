Command line
============

Three console scripts are installed with the package. Each logs to stderr and
exits with status 1 and an ``error:`` line on failure.

rfmix-reader
------------

Build and inspect the Zarr cache, and export LoGicAl bundles.

.. code-block:: bash

   rfmix-reader convert fb rfmix_out/ la_cache_fb/ --keep-posteriors     # one store per chromosome
   rfmix-reader convert flare flare_out/ la_cache/ --chrom 21 --overwrite
   rfmix-reader convert haptools simu/ la_cache_truth/ --threads 8
   rfmix-reader info la_cache_fb/
   rfmix-reader export-logical la_cache_fb/ phased/chr21.vcf.gz logical/ --chrom chr21 --snps-only

``convert`` prints the paths of the stores it wrote or reused, and exits
with an error when an existing store does not match the request (see the
reuse rules in :ref:`the-cache`; :ref:`cache-troubleshooting` explains each
error). ``--overwrite`` replaces the store for every process that uses the
directory: run it when no other job is reading the cache. ``export-logical`` prints one bundle directory per
chromosome.

.. argparse::
   :module: rfmix_reader.cli.main
   :func: build_parser
   :prog: rfmix-reader

prepare-reference
-----------------

Convert bgzipped, indexed reference VCF/BCF files to VCF-Zarr for the
``method="reference"`` phasing comparison (:doc:`guide/phasing`). Needs the
``reference`` extra (bio2zarr).

.. argparse::
   :module: rfmix_reader.cli.prepare_reference
   :func: build_parser
   :prog: prepare-reference

merge-phased-zarrs
------------------

Concatenate per-chromosome stores written by
:func:`~rfmix_reader.processing.phase.phase_rfmix_chromosome_to_zarr`
into one store.

.. argparse::
   :module: rfmix_reader.cli.merge_phased_zarrs
   :func: build_parser
   :prog: merge-phased-zarrs
