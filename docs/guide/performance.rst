Memory, speed and large cohorts
===============================

The memory model
----------------

**Parsing streams.** Every reader parses ``chunk_rows`` source rows at a time
and, with ``cache_dir``, appends them to the Zarr store before reading the
next block. Peak memory while building a cache is therefore one chunk, not
the file. Without ``cache_dir`` the chunks are concatenated in memory, so the
whole Dataset (including any posteriors) is resident.

**Reading is lazy.** A cached Dataset is a set of dask arrays over the Zarr
chunks. Nothing is read until ``.values``, ``.compute()`` or an export asks
for it, and then only the chunks touched.

What takes the space, per chromosome:

============================= ===============================================
Array                         Size
============================= ===============================================
``haplotype_ancestry``        ``variants × samples × 2`` bytes (int8)
``posterior`` (``.fb`` only)  ``variants × samples × 2 × ancestries × 4``
                              bytes (float32), 4 × K times the codes
counts (derived)              ``variants × samples × ancestries`` bytes,
                              computed per block, never stored
============================= ===============================================

``.msp.tsv`` has few rows (segments), so it is small even genome-wide.
Marker callsets (FLARE, haptools, ``.fb`` codes) have one row per marker. The
``.fb`` posteriors are the heavy case; keep them only when you need them,
and always with ``cache_dir``.

When to cache
-------------

- Cache whenever you will open the data more than once, and always for ``.fb``
  with posteriors. Build time is paid once; every reopen after it is lazy.
- An in-memory open is fine for a one-off look at ``.msp.tsv``.
- Cache once per source and format, then pass the directory around. See the
  reuse rule in :ref:`the-cache`.
- Build first, read afterwards. Analysis sessions and jobs open the finished
  cache with ``open_local_ancestry`` (or the same ``open_*`` call, which
  reuses it); ``overwrite=True`` is for a rebuild while nothing reads it.

Chunk size
----------

``chunk_rows`` (default 10,000) is both the parsing block and the Zarr chunk
length along ``variant``. Each chunk holds **every sample**:

- a haplotype chunk is ``chunk_rows × samples × 2`` bytes;
- a posterior chunk is ``chunk_rows × samples × 2 × K × 4`` bytes. For
  example, 10,000 rows × 10,000 samples × 2 × 3 × 4 bytes is 2.4 GB.

For large cohorts with posteriors, lower ``chunk_rows`` (``--chunk-rows`` on
the CLI) so that one chunk, and the parser's working copy of it, fits
comfortably. Smaller chunks cost more files and more per-chunk overhead on
reads; larger chunks cost memory. The default suits a few thousand samples.

Reducing large arrays
---------------------

Never call ``.values`` on a whole-chromosome posterior. Reduce per chunk with
dask, or loop over variant tiles:

.. code-block:: python

   import numpy as np

   post = ds.la.posterior                       # (variant, sample, ploidy, ancestry), lazy
   mean_max = post.max("ancestry").mean("variant").compute()   # dask reduces block by block

   # or explicitly, in tiles of ~64 MB
   row_bytes = int(np.prod(post.shape[1:])) * 4
   step = max(1, (64 << 20) // row_bytes)
   for lo in range(0, post.sizes["variant"], step):
       tile = post.isel(variant=slice(lo, lo + step)).values
       ...

The same applies to counts: ``ds.la.counts.sum("variant")`` stays lazy, while
``ds.la.counts.values.sum(0)`` materialises everything first. For per-gene
work on one chromosome, holding that chromosome's counts in memory and
indexing it (:doc:`queries`) is the fast path; whole-genome arrays are not.

dask threads
------------

Lazy reductions run on dask's threaded scheduler, which by default uses every
core of the machine and keeps about one block per thread in flight. On a
shared node or under a cgroup memory limit, pin it:

.. code-block:: python

   import dask
   dask.config.set(scheduler="threads", num_workers=4)

Also set ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` to match when timing
or running many jobs per node.

Cluster jobs
------------

Caches are per chromosome, so building them parallelises naturally: one job
per chromosome, each writing its own store into the shared directory.

.. code-block:: bash

   #SBATCH --array=1-22
   rfmix-reader convert fb rfmix_out/ la_cache_fb/ --chrom ${SLURM_ARRAY_TASK_ID} --keep-posteriors

Afterwards ``open_local_ancestry("la_cache_fb/")`` sees every chromosome. The
same pattern works for ``export-logical --chrom`` and
``phase_rfmix_chromosome_to_zarr``. For haptools, give each job
``--threads`` (``n_threads=``) equal to its CPU allocation.

Sharing one cache directory between jobs:

- Jobs may also build the cache implicitly. If every task of an array calls
  ``open_rfmix(..., cache_dir="la_cache_fb/")`` on an empty directory, each
  converts into a directory of its own, the first to finish provides the
  store, and the rest use it. The work is repeated but the result is right;
  a separate ``convert`` step avoids the repetition.
- Any number of jobs may read a finished cache at the same time.
- Do not pass ``overwrite=True`` (``--overwrite``) while other jobs use the
  directory, and do not put it in a script that many jobs run. A job that
  already has the store open keeps reading from the path, which then holds
  the new store (:ref:`overwrite-in-use`). To rebuild a cache that is in use,
  convert into a new directory and switch new jobs to it.

Operation-specific knobs
------------------------

``interpolate(max_chunk_bytes=)``
    Caps the bytes one interpolation chunk may hold (default 2 GiB), so peak
    memory depends on the machine rather than on the cohort size. ``None``
    honours ``chunk_size`` rows exactly.
``to_logical(sites_per_file=)``
    One file's genotype table (``sites_per_file × samples`` rows) is in memory
    at a time; lower it for very large cohorts or when the VCF has likelihoods.
``to_parquet(rows_per_file=)``
    Rows per output file. One file is in memory while it is written.

Logging and progress
--------------------

Diagnostics go through :mod:`logging` under the ``rfmix_reader`` logger;
nothing is printed directly. To see them:

.. code-block:: python

   import logging
   logging.basicConfig(level=logging.INFO)
   logging.getLogger("rfmix_reader").setLevel(logging.INFO)

The command-line tools log at ``INFO`` to stderr. Progress bars (tqdm, on
stderr) appear while a cache or export is written with ``verbose=True`` (the
reader default) and during interpolation. Pass ``verbose=False`` to the
readers, or set ``TQDM_DISABLE=1`` in the environment to silence every bar.

GPU
---

Parsing is CPU-bound by I/O and does not use a GPU. If CuPy is importable,
interpolation and plotting run on it automatically; see :doc:`../install` for
how to keep runs on the CPU.
