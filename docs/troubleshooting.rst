Troubleshooting
===============

.. _cache-troubleshooting:

The cache
---------

How the cache is written and when a store is reused is described in
:ref:`the-cache`. The entries below start from what you see.

``ValueError: Cannot reuse <store>: ...``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``<cache_dir>/<chrom>.zarr`` exists and does not match the call. Nothing was
overwritten. The text after the colon is the reason:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Reason
     - What to do
   * - ``it was converted from 'msp' files, not 'fb'``
     - Two formats share one cache directory, and both write
       ``<chrom>.zarr``. Give each source and format its own ``cache_dir``.
   * - ``it has no posteriors (it was built without keep_posteriors=True)``
     - Rebuild with ``keep_posteriors=True, overwrite=True``, or build the
       posterior cache in another directory.
   * - ``it was built from [...], not [...]``
     - The file set differs, for example a ``.rfmix.Q`` that was added or
       removed, or another run's prefix. Check that ``cache_dir`` belongs to
       this source; rebuild with ``overwrite=True`` if it does.
   * - ``<file> changed since it was built``
     - The source file has another size than at conversion, so the caller was
       rerun. Rebuild with ``overwrite=True``.
   * - ``it holds phase-corrected output, not a conversion of the source``
     - The directory holds phasing output. Open it with
       ``open_local_ancestry`` and convert the source into another directory.
   * - ``it is incomplete (was its conversion interrupted?)``
     - The store was written by a version before 0.8.1 whose conversion was
       interrupted, or it was damaged. Rebuild with ``overwrite=True``.
   * - ``it is not a readable Zarr store (...)``
     - Something other than a store is at that path, or the call arrived
       while another process was replacing the store. Try again; if it
       persists, rebuild with ``overwrite=True``.

Before you rebuild, read :ref:`overwrite-in-use`.

The cache returns the old calls after the caller was rerun
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A changed source is recognised by its file size. A rerun that writes files
of exactly the same size is not detected, and neither is any change for a
store written before 0.8.1, which recorded no sizes. Rebuild with
``overwrite=True`` after every rerun into the same output directory.

.. _overwrite-in-use:

Posteriors read as zero, or values changed, in a session that was already open
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Another process ran ``overwrite=True`` (``--overwrite``) on the cache
directory while this session had the Dataset open.

A Dataset is lazy: it holds the path of the store and reads chunks from it
when something is computed. After an overwrite the same path holds another
store, and the open Dataset reads from that one with the layout it remembers
from the old one:

- A rebuild from the same source with the same options reads correctly; the
  data are the same.
- If the new store has no posteriors, ``ds.la.posterior`` **reads as zeros,
  without an error**.
- If the source was rerun in between, values computed before and after the
  overwrite come from different runs.
- If the new store has another ``chunk_rows``, reads fail with an error such
  as ``cannot reshape array``.

What to do:

1. Reopen the cache (``open_local_ancestry`` or the ``open_*`` call again)
   and recompute everything derived from the Dataset since the overwrite. If
   you cannot tell when it happened, recompute.
2. Do not overwrite a cache that jobs are reading. Build the cache first,
   then start the jobs that read it. To rebuild one that is in use, convert
   into a new directory, point new jobs at it, and delete the old directory
   when the jobs reading it have finished.

Several jobs opening the same source into one *empty* cache directory at the
same time, without ``overwrite``, are safe: the first to finish provides the
store and the others use it.

``ValueError: <store> was replaced by another process while it was being rebuilt``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two calls ran ``overwrite=True`` on the same store at once. The one that
finished last provided the store, and it does not meet this call's request
(the reason follows in the message, for example ``it has no posteriors``).
Run one overwrite at a time per cache directory, then repeat this call.

Errors while opening a cache that is being rebuilt
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``FileNotFoundError``, ``KeyError``, ``Dataset is missing coordinate '...'``
or ``Dataset has no 'haplotype_ancestry' variable`` from ``open_*`` or
``open_local_ancestry`` mean the store was opened at the moment another
process replaced it. Open it again once the rebuild has finished. This does
not happen without ``overwrite``.

A chromosome is missing after a conversion job was killed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

That is intended: a conversion that does not finish leaves no
``<chrom>.zarr``, so a partial store is never opened as if it were complete.
Run the conversion for that chromosome again.

Hidden ``.<chrom>.zarr.<id>.partial`` or ``.old`` directories in the cache directory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

They belong to a conversion that is running, or to one that was killed
outright (``SIGKILL``, out of memory). ``open_local_ancestry`` ignores them.
A later conversion of the same chromosome removes those that are more than a
day old. You can delete them by hand when no conversion is running in that
directory.
