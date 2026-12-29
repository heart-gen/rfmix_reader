"""
Streaming writer / lazy opener for the per-chromosome Zarr cache.

A store is written once by :func:`write_store` from a parser's chunk stream
(constant memory: one chunk in flight) and reopened lazily with
:func:`open_store` as an :class:`xarray.Dataset` following :mod:`rfmix_reader.core.schema`.

A store only appears at its final path once it is complete: each writer
builds it in a hidden ``.<name>.<id>.partial`` directory of its own next to
it and renames that into place at the end, so a conversion that is killed
leaves no store to be reused and two writers of one chromosome cannot write
into each other's files.
:func:`reuse_problem` says whether an existing store can stand in for
converting a given source again.
"""
from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import xarray as xr
import zarr

from ..formats.base import Chunk, Header
from ..formats.global_ancestry import GlobalAncestryAccumulator
from . import schema as S

__all__ = ["write_store", "open_store", "store_path", "reuse_problem", "dataset_reuse_problem"]


def store_path(cache_dir, chrom: str) -> Path:
    """``<cache_dir>/<chrom>.zarr``."""
    return Path(cache_dir) / f"{chrom}.zarr"


#: Seconds after which a scratch directory next to a store counts as abandoned.
#: No conversion of one chromosome runs this long, so a younger one may belong
#: to a writer that is still at work and is left alone.
_STALE_AFTER = 24 * 3600


def _partial_path(path: Path) -> Path:
    """A new, writer-specific directory name to build ``path`` in before renaming it into place."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex[:12]}.partial")


def _remove_stale_scratch(path: Path) -> None:
    """Remove the scratch directories of ``path`` (``.partial``, ``.old``) that a killed writer left."""
    now = time.time()
    for p in path.parent.glob(f".{path.name}.*"):
        if not p.name.endswith((".partial", ".old")):
            continue
        try:
            if now - p.stat().st_mtime > _STALE_AFTER:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:      # removed by another writer meanwhile
            pass


def _swap_in(partial: Path, path: Path, overwrite: bool) -> None:
    """
    Move the finished ``partial`` to ``path``, which never holds part of a store.

    With ``overwrite`` an existing store is renamed aside first and deleted
    only after the new one is in place, and ``partial`` is what ``path`` holds
    when this returns: a store that another writer puts there between the two
    renames is replaced as well (the last writer to finish wins).  Without
    ``overwrite`` such a store is kept and ``partial`` is discarded.

    The clean-up is in ``finally`` so that it also runs when the swap is
    interrupted (``KeyboardInterrupt``): the old store is put back.
    """
    attempt = 0
    while True:
        old: Optional[Path] = None
        if overwrite:
            old = partial.with_name(f"{partial.stem}.{attempt}.old")
            try:
                os.rename(path, old)
            except FileNotFoundError:
                old = None
        published = collided = False
        try:
            os.rename(partial, path)
            published = True
        except OSError:
            collided = path.exists()             # another writer's store got there first
            if not collided:
                raise
        finally:
            if not published and old is not None and not path.exists():
                os.rename(old, path)             # put the old store back
                old = None
            if old is not None:
                shutil.rmtree(old, ignore_errors=True)
            if not published and not (collided and overwrite):
                shutil.rmtree(partial, ignore_errors=True)
        if published or not overwrite:
            return
        attempt += 1                             # overwrite: replace the other writer's store too


def _plain_name(f) -> str:
    """Basename of ``f`` without a trailing ``.gz``: a file and its gzipped copy are one source."""
    name = Path(f).name
    return name[:-3] if name.endswith(".gz") else name


def _file_sizes(files: Iterable[str]) -> list:
    """Size in bytes of each of ``files``, in order (``-1`` for one that does not exist)."""
    return [os.path.getsize(f) if os.path.isfile(f) else -1 for f in files]


def _string_array(group: zarr.Group, name: str, values, dims) -> zarr.Array:
    arr = group.create_array(name, shape=(len(values),), dtype=str, dimension_names=dims)
    arr[:] = np.asarray([str(v) for v in values], dtype=object)
    return arr


def write_store(
    header: Header, chunks: Iterable[Chunk], path, *,
    chunk_rows: int = 10_000, overwrite: bool = True,
    source_format: str = "unknown", verbose: bool = False,
) -> Path:
    """
    Stream ``chunks`` into a new Zarr store at ``path``.

    Parameters
    ----------
    header : rfmix_reader.formats.base.Header
        Parser header (samples, ancestries, optional global ancestry).
    chunks : iterable of rfmix_reader.formats.base.Chunk
        Variant blocks in genomic order.
    path : str or Path
        Destination store (a directory).  With ``overwrite`` an existing store
        is replaced only once the new one is complete, including one that
        another writer puts at ``path`` while this one is writing.  Without
        it, such a store is kept and this writer's copy is discarded.
    chunk_rows : int
        Zarr chunk length along ``variant``.
    source_format : str
        Recorded in the store attributes, with the source files and their
        sizes (used by :func:`reuse_problem`).
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists (pass overwrite=True).")
    path.parent.mkdir(parents=True, exist_ok=True)
    _remove_stale_scratch(path)
    partial = _partial_path(path)
    try:
        _write_group(header, chunks, partial, path.name, chunk_rows=chunk_rows,
                     source_format=source_format, verbose=verbose)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    _swap_in(partial, path, overwrite)
    return path


def _write_group(header: Header, chunks: Iterable[Chunk], target: Path, name: str, *,
                 chunk_rows: int, source_format: str, verbose: bool) -> None:
    """Write the whole store into ``target``; its attributes go last."""
    sizes = _file_sizes(header.source_files)       # before reading, so later edits show
    S_, A = header.n_samples, header.n_ancestries
    root = zarr.open_group(str(target), mode="w")

    hap = root.create_array(
        S.HAPLOTYPE_ANCESTRY, shape=(0, S_, 2), chunks=(chunk_rows, S_, 2),
        dtype="int8", dimension_names=(S.VARIANT, S.SAMPLE, S.PLOIDY),
    )
    pos = root.create_array(S.VARIANT_POSITION, shape=(0,), chunks=(chunk_rows,),
                            dtype="int32", dimension_names=(S.VARIANT,))
    end = root.create_array(S.SEGMENT_END, shape=(0,), chunks=(chunk_rows,),
                            dtype="int32", dimension_names=(S.VARIANT,))
    chrom = root.create_array(S.CHROMOSOME, shape=(0,), chunks=(chunk_rows,),
                              dtype=str, dimension_names=(S.VARIANT,))
    post = None
    if header.has_posterior:
        post = root.create_array(
            S.POSTERIOR, shape=(0, S_, 2, A), chunks=(chunk_rows, S_, 2, A),
            dtype="float32", dimension_names=(S.VARIANT, S.SAMPLE, S.PLOIDY, S.ANCESTRY),
        )

    _string_array(root, S.SAMPLE_ID, header.samples, (S.SAMPLE,))
    _string_array(root, S.ANCESTRY, header.ancestries, (S.ANCESTRY,))
    ploidy = root.create_array(S.PLOIDY, shape=(2,), dtype="int8", dimension_names=(S.PLOIDY,))
    ploidy[:] = np.array([0, 1], dtype=np.int8)

    derived = GlobalAncestryAccumulator(S_, A) if header.global_ancestry is None else None
    n_rows = 0
    contig_label: Optional[str] = header.chrom
    iterator = chunks
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(chunks, desc=f"Writing {name}", unit="chunk")
    for chunk in iterator:
        n = len(chunk)
        if n == 0:
            continue
        codes = np.asarray(chunk.codes, dtype=np.int8)
        if codes.shape != (n, S_, 2):
            raise ValueError(f"chunk codes have shape {codes.shape}; expected {(n, S_, 2)}.")
        hap.append(codes, axis=0)
        pos.append(np.asarray(chunk.pos, dtype=np.int32), axis=0)
        end.append(np.asarray(chunk.end, dtype=np.int32), axis=0)
        chrom.append(np.asarray(chunk.chrom, dtype=object), axis=0)
        if post is not None:
            if chunk.posterior is None:
                raise ValueError("Parser promised posteriors but a chunk has none.")
            post.append(np.asarray(chunk.posterior, dtype=np.float32), axis=0)
        if derived is not None:
            derived.add(chunk.chrom, chunk.pos, chunk.end, codes)
        if contig_label is None:
            contig_label = str(chunk.chrom[0])
        n_rows += n

    if contig_label is None:
        contig_label = "unknown"
    if header.global_ancestry is not None:
        ga = np.asarray(header.global_ancestry, dtype=np.float32)
    else:
        ga = derived.fractions()
    ga_arr = root.create_array(
        S.GLOBAL_ANCESTRY, shape=(1, S_, A), dtype="float32",
        dimension_names=(S.CONTIG, S.SAMPLE, S.ANCESTRY),
    )
    ga_arr[:] = ga[None, :, :]
    _string_array(root, S.CONTIG, [contig_label], (S.CONTIG,))

    hap.attrs["coordinates"] = " ".join(
        [S.CHROMOSOME, S.VARIANT_POSITION, S.SEGMENT_END, S.SAMPLE_ID, S.ANCESTRY]
    )
    root.attrs.update({
        "source_format": source_format,
        "source_files": [str(f) for f in header.source_files],
        "source_file_sizes": sizes,
        "rfmix_reader_version": S._version(),
        "n_variants": int(n_rows),
    })


def open_store(path) -> xr.Dataset:
    """Open one cache store lazily as a schema-conforming Dataset."""
    from . import accessor  # noqa: F401  (registers ``ds.la``)

    ds = xr.open_zarr(str(path), consolidated=False)
    coords = [c for c in (S.CHROMOSOME, S.VARIANT_POSITION, S.SEGMENT_END, S.SAMPLE_ID,
                          S.ANCESTRY, S.PLOIDY, S.CONTIG) if c in ds.variables]
    ds = ds.set_coords(coords)
    return S.validate(ds)


def reuse_problem(path, source_format: str, source_files: Sequence[str], *,
                  posterior: bool = False) -> Optional[str]:
    """
    Why the store at ``path`` cannot stand in for converting ``source_files``
    as ``source_format`` again, or ``None`` when it can.

    The store must not hold phase-corrected output, must be complete (its
    ``n_variants`` attribute, written last, matches its rows), must come from
    the same format and the same set of files (by name; ``x.tsv`` and
    ``x.tsv.gz`` are the same file), and must hold posteriors when
    ``posterior`` is asked for.  A source file whose size differs from the one
    recorded at conversion has changed since; stores written before sizes were
    recorded, and files compressed or decompressed since, skip that last check.
    """
    try:
        root = zarr.open_group(str(path), mode="r")
    except Exception as e:  # not a Zarr group at all
        return f"it is not a readable Zarr store ({e})"
    n_rows = (int(root[S.HAPLOTYPE_ANCESTRY].shape[0])
              if S.HAPLOTYPE_ANCESTRY in root else None)
    return _request_problem(dict(root.attrs), n_rows, S.POSTERIOR in root,
                            source_format, source_files, posterior)


def dataset_reuse_problem(ds: xr.Dataset, source_format: str, source_files: Sequence[str], *,
                          posterior: bool = False) -> Optional[str]:
    """
    :func:`reuse_problem` for a Dataset already opened from a store.

    A store can be replaced by another process between a check of its path
    and opening it; checking the opened Dataset tests what the caller is
    actually given.
    """
    n_rows = int(ds.sizes[S.VARIANT]) if S.HAPLOTYPE_ANCESTRY in ds else None
    return _request_problem(dict(ds.attrs), n_rows, S.POSTERIOR in ds,
                            source_format, source_files, posterior)


def _request_problem(attrs: dict, n_rows: Optional[int], has_posterior: bool,
                     source_format: str, source_files: Sequence[str],
                     posterior: bool) -> Optional[str]:
    """The checks of :func:`reuse_problem` on a store's attributes, row count and variables."""
    if attrs.get("phased"):
        return "it holds phase-corrected output, not a conversion of the source"
    n = attrs.get("n_variants")
    if n is None or n_rows is None or n_rows != int(n):
        return "it is incomplete (was its conversion interrupted?)"
    fmt = attrs.get("source_format")
    if fmt != source_format:
        return f"it was converted from {fmt!r} files, not {source_format!r}"
    if posterior and not has_posterior:
        return "it has no posteriors (it was built without keep_posteriors=True)"
    built = sorted(Path(f).name for f in attrs.get("source_files", []))
    wanted = sorted(Path(f).name for f in source_files)
    if sorted(map(_plain_name, built)) != sorted(map(_plain_name, wanted)):
        return f"it was built from {built}, not {wanted}"
    sizes = attrs.get("source_file_sizes")
    if not isinstance(sizes, list) or len(sizes) != len(built):
        sizes = []                               # not recorded by the version that wrote it
    recorded = dict(zip((Path(f).name for f in attrs.get("source_files", [])), sizes))
    now = dict(zip((Path(f).name for f in source_files), _file_sizes(source_files)))
    changed = [f for f in wanted
               if recorded.get(f, -1) >= 0 and now[f] >= 0 and now[f] != recorded[f]]
    if changed:
        return f"{', '.join(changed)} changed since it was built"
    return None
