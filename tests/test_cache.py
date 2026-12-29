"""Cache writes are atomic, and an existing store is reused only when it matches the request."""
import gzip
import json
import os
import shutil
import time

import numpy as np
import pytest

from rfmix_reader import convert, open_local_ancestry, open_rfmix
from rfmix_reader.cli import main as cli
from rfmix_reader.core import zarr_io
from rfmix_reader.core.zarr_io import write_store
from rfmix_reader.formats import discover, get_parser


def _msp_chr1(msp_dir):
    parser = get_parser("msp")
    filemap = discover(str(msp_dir), "msp", "chr1")[0]
    return parser, filemap, parser.scan(filemap)


def _killed_after(chunks, n):
    """Yield ``n`` chunks, then fail the way a killed job would."""
    for i, chunk in enumerate(chunks):
        if i == n:
            raise KeyboardInterrupt("job killed")
        yield chunk


# ----------------------------------------------------------------- atomic writes
def test_interrupted_write_leaves_no_store(msp_dir, tmp_path):
    parser, filemap, header = _msp_chr1(msp_dir)
    with pytest.raises(KeyboardInterrupt):
        write_store(header, _killed_after(parser.iter_chunks(filemap, header, 1), 2),
                    tmp_path / "chr1.zarr", chunk_rows=1)
    assert list(tmp_path.iterdir()) == []      # no store, and no partial directory left behind

    # the next open converts the whole chromosome instead of reusing 2 of its rows
    ref = open_rfmix(str(msp_dir), chrom="chr1", verbose=False)
    ds = open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, verbose=False)
    assert ds.sizes["variant"] == ref.sizes["variant"] == 4


def test_partial_left_by_killed_writer_is_removed_once_stale(msp_dir, tmp_path):
    # a hard kill (SIGKILL, out of memory) skips the clean-up and leaves the scratch directories
    stale = [tmp_path / ".chr1.zarr.0123456789ab.partial", tmp_path / ".chr1.zarr.0123456789ab.old"]
    fresh = tmp_path / ".chr1.zarr.ba9876543210.partial"       # another writer, still at work
    other = tmp_path / ".chr2.zarr.0123456789ab.partial"       # another chromosome's
    for d in stale + [fresh, other]:
        (d / "c").mkdir(parents=True)
    long_ago = time.time() - zarr_io._STALE_AFTER - 60
    for d in stale + [other]:
        os.utime(d, (long_ago, long_ago))

    open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, verbose=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == [fresh.name, other.name, "chr1.zarr"]
    assert open_local_ancestry(tmp_path).sizes["variant"] == 4


def test_two_writers_of_one_store_do_not_share_files(msp_dir, tmp_path):
    parser, filemap, header = _msp_chr1(msp_dir)
    target = tmp_path / "chr1.zarr"
    seen = []

    def chunks_while_another_writer_finishes():
        for i, chunk in enumerate(parser.iter_chunks(filemap, header, 1)):
            if i == 1:                         # mid-write: a second process converts the same chromosome
                seen.append(sorted(p.name for p in tmp_path.iterdir()))
                write_store(header, parser.iter_chunks(filemap, header, 1), target, chunk_rows=1,
                            overwrite=False, source_format="msp")
                seen.append(os.stat(target).st_ino)
            yield chunk

    out = write_store(header, chunks_while_another_writer_finishes(), target, chunk_rows=1,
                      overwrite=False, source_format="msp")
    # the second writer did not touch the first one's partial directory ...
    assert len(seen[0]) == 1 and seen[0][0].endswith(".partial")
    # ... and the store it finished first is kept, not deleted and replaced
    assert out == target and os.stat(target).st_ino == seen[1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chr1.zarr"]
    ds = open_local_ancestry(tmp_path)
    np.testing.assert_array_equal(
        ds.haplotype_ancestry.values,
        open_rfmix(str(msp_dir), chrom="chr1", verbose=False).haplotype_ancestry.values)


def test_failed_overwrite_keeps_the_old_store(msp_dir, tmp_path):
    parser, filemap, header = _msp_chr1(msp_dir)
    target = tmp_path / "chr1.zarr"
    write_store(header, parser.iter_chunks(filemap, header, 1), target, chunk_rows=1,
                source_format="msp")
    before = open_local_ancestry(tmp_path).haplotype_ancestry.values
    with pytest.raises(KeyboardInterrupt):
        write_store(header, _killed_after(parser.iter_chunks(filemap, header, 1), 1), target,
                    overwrite=True, chunk_rows=1)
    np.testing.assert_array_equal(open_local_ancestry(tmp_path).haplotype_ancestry.values, before)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chr1.zarr"]


def test_open_keeps_a_store_another_process_wrote_meanwhile(msp_dir, tmp_path, monkeypatch):
    from rfmix_reader.core import api

    target = tmp_path / "chr1.zarr"
    real_write, inodes = api.write_store, []

    def write_after_another_process(*args, **kwargs):
        if not inodes:                         # between this caller's look and its write
            inodes.append(None)
            convert(str(msp_dir), "msp", tmp_path, chrom="chr1", verbose=False)
            inodes[0] = os.stat(target).st_ino
        return real_write(*args, **kwargs)

    monkeypatch.setattr(api, "write_store", write_after_another_process)
    ds = open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, verbose=False)
    assert os.stat(target).st_ino == inodes[0]          # not replaced under whoever opened it
    assert ds.sizes["variant"] == 4 and sorted(p.name for p in tmp_path.iterdir()) == ["chr1.zarr"]

    # overwrite=True is still the one way to replace a store
    open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, overwrite=True, verbose=False)
    assert os.stat(target).st_ino != inodes[0]


def _publish_between_the_renames(monkeypatch, target, competitor):
    """Make ``competitor`` appear at ``target`` right after an overwrite moved the old store aside."""
    real_rename, done = os.rename, []

    def rename(src, dst):
        real_rename(src, dst)
        if not done and os.fspath(src) == os.fspath(target):
            done.append(True)
            real_rename(competitor, target)    # the other overwriter publishes first

    monkeypatch.setattr(zarr_io.os, "rename", rename)
    return done


def test_overwrite_race_publishes_this_callers_store(fb_dir, tmp_path, monkeypatch):
    # two callers overwrite at once; the other one's store has no posteriors
    cache, other = tmp_path / "cache", tmp_path / "other"
    open_rfmix(str(fb_dir), source="fb", cache_dir=cache, verbose=False)
    convert(str(fb_dir), "fb", other, verbose=False)
    done = _publish_between_the_renames(monkeypatch, cache / "chr1.zarr", other / "chr1.zarr")

    ds = open_rfmix(str(fb_dir), source="fb", keep_posteriors=True, overwrite=True,
                    cache_dir=cache, verbose=False)
    assert done and ds.la.posterior is not None        # not the competing store
    assert sorted(p.name for p in cache.iterdir()) == ["chr1.zarr"]


def test_store_replaced_after_an_overwrite_is_checked(fb_dir, tmp_path, monkeypatch):
    from rfmix_reader.core import api

    cache, other = tmp_path / "cache", tmp_path / "other"
    convert(str(fb_dir), "fb", other, verbose=False)
    real_write = api.write_store

    def write_then_lose_the_store(*args, **kwargs):
        out = real_write(*args, **kwargs)
        shutil.rmtree(out)                     # a concurrent overwrite, after this one published
        shutil.copytree(other / "chr1.zarr", out)
        return out

    monkeypatch.setattr(api, "write_store", write_then_lose_the_store)
    with pytest.raises(ValueError, match="replaced by another process.*no posteriors"):
        open_rfmix(str(fb_dir), source="fb", keep_posteriors=True, overwrite=True,
                   cache_dir=cache, verbose=False)


def test_dataset_is_checked_not_only_the_path(fb_dir, tmp_path, monkeypatch):
    # the store is replaced after its path passed the check and before it is opened
    from rfmix_reader.core import api

    cache, other = tmp_path / "cache", tmp_path / "other"
    convert(str(fb_dir), "fb", other, verbose=False)               # no posteriors
    real_open, swaps = api.open_store, []

    def open_after_a_swap(path):
        if swaps:
            swaps.pop()
            shutil.rmtree(path)
            shutil.copytree(other / "chr1.zarr", path)
        return real_open(path)

    monkeypatch.setattr(api, "open_store", open_after_a_swap)
    swaps.append(True)
    with pytest.raises(ValueError, match="replaced by another process.*no posteriors"):
        open_rfmix(str(fb_dir), source="fb", keep_posteriors=True, overwrite=True,
                   cache_dir=cache, verbose=False)

    # the same for a plain reuse of an existing store
    ds = open_rfmix(str(fb_dir), source="fb", keep_posteriors=True, overwrite=True,
                    cache_dir=cache, verbose=False)
    assert ds.la.posterior is not None
    swaps.append(True)
    with pytest.raises(ValueError, match="Cannot reuse.*no posteriors"):
        open_rfmix(str(fb_dir), source="fb", keep_posteriors=True, cache_dir=cache, verbose=False)


def test_overwrite_never_leaves_part_of_a_store(msp_dir, tmp_path, monkeypatch):
    parser, filemap, header = _msp_chr1(msp_dir)
    target = tmp_path / "chr1.zarr"
    write_store(header, parser.iter_chunks(filemap, header, 1), target, chunk_rows=1,
                source_format="msp")
    before = open_local_ancestry(tmp_path).haplotype_ancestry.values

    real_rename, real_rmtree, calls = os.rename, shutil.rmtree, []

    def rename(src, dst):
        calls.append((os.path.basename(src), os.path.basename(dst)))
        if len(calls) == 2:                    # the old store is aside, the new one not yet in place
            assert not target.exists()
            raise KeyboardInterrupt("job killed")
        return real_rename(src, dst)

    def rmtree(path, *args, **kwargs):
        assert os.fspath(path) != os.fspath(target), "the store at its final path is never deleted"
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(zarr_io.os, "rename", rename)
    monkeypatch.setattr(zarr_io.shutil, "rmtree", rmtree)
    with pytest.raises(KeyboardInterrupt):
        write_store(header, parser.iter_chunks(filemap, header, 1), target, overwrite=True,
                    chunk_rows=1, source_format="msp")
    monkeypatch.undo()

    assert calls[0][0] == "chr1.zarr" and calls[0][1].endswith(".0.old")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chr1.zarr"]     # the old store, put back
    np.testing.assert_array_equal(open_local_ancestry(tmp_path).haplotype_ancestry.values, before)

    # and a swap that is not interrupted replaces it and leaves nothing else
    write_store(header, parser.iter_chunks(filemap, header, 1), target, overwrite=True,
                chunk_rows=1, source_format="msp")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chr1.zarr"]


# ----------------------------------------------------------------- reuse checks
def test_reuse_rejects_incomplete_store(msp_dir, tmp_path):
    open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, verbose=False)
    meta = tmp_path / "chr1.zarr" / "zarr.json"
    doc = json.loads(meta.read_text())
    del doc["attributes"]["n_variants"]        # as an interrupted write left it before writes were atomic
    meta.write_text(json.dumps(doc))

    with pytest.raises(ValueError, match="incomplete"):
        open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, verbose=False)
    with pytest.raises(ValueError, match="incomplete"):
        convert(str(msp_dir), "msp", tmp_path, chrom="chr1", verbose=False)
    ds = open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, overwrite=True, verbose=False)
    assert ds.attrs["n_variants"] == ds.sizes["variant"] == 4


def test_reuse_rejects_other_format(msp_dir, fb_dir, tmp_path, capsys):
    open_rfmix(str(msp_dir), cache_dir=tmp_path, verbose=False)
    with pytest.raises(ValueError, match="converted from 'msp' files, not 'fb'"):
        open_rfmix(str(fb_dir), source="fb", cache_dir=tmp_path, verbose=False)
    with pytest.raises(ValueError, match="not 'fb'"):
        convert(str(fb_dir), "fb", tmp_path, verbose=False)
    with pytest.raises(SystemExit) as exc:
        cli.main(["convert", "fb", str(fb_dir), str(tmp_path), "--quiet"])
    assert exc.value.code == 1
    assert "Cannot reuse" in capsys.readouterr().err


def test_reuse_requires_posteriors_when_asked(fb_dir, tmp_path):
    open_rfmix(str(fb_dir), source="fb", cache_dir=tmp_path / "codes", verbose=False)
    with pytest.raises(ValueError, match="no posteriors"):
        open_rfmix(str(fb_dir), source="fb", keep_posteriors=True, cache_dir=tmp_path / "codes",
                   verbose=False)

    # a store that has posteriors also serves a request without them
    open_rfmix(str(fb_dir), source="fb", keep_posteriors=True, cache_dir=tmp_path / "post",
               verbose=False)
    ds = open_rfmix(str(fb_dir), source="fb", cache_dir=tmp_path / "post", verbose=False)
    assert ds.la.posterior is not None


def test_reuse_rejects_changed_sources(fb_dir, tmp_path):
    src = tmp_path / "src"
    shutil.copytree(fb_dir, src)
    cache = tmp_path / "cache"
    open_rfmix(str(src), source="fb", cache_dir=cache, verbose=False)
    open_rfmix(str(src), source="fb", cache_dir=cache, verbose=False)        # unchanged: reused

    q = src / "chr1.rfmix.Q"
    q.write_text(q.read_text() + "\n")         # e.g. RFMix rerun into the same directory
    with pytest.raises(ValueError, match=r"chr1\.rfmix\.Q changed since it was built"):
        open_rfmix(str(src), source="fb", cache_dir=cache, verbose=False)

    q.unlink()                                 # the file set itself differs
    with pytest.raises(ValueError, match="it was built from"):
        open_rfmix(str(src), source="fb", cache_dir=cache, verbose=False)
    ds = open_rfmix(str(src), source="fb", cache_dir=cache, overwrite=True, verbose=False)
    assert [f.rsplit("/", 1)[-1] for f in ds.attrs["source_files"]] == ["chr1.fb.tsv"]


def test_reuse_rejects_phased_store(fb_dir, tmp_path):
    from rfmix_reader.processing.phase import phase_rfmix_chromosome_to_zarr

    phase_rfmix_chromosome_to_zarr(str(fb_dir), None, None, str(tmp_path / "chr1.zarr"),
                                   chrom="1", verbose=False)
    assert open_local_ancestry(tmp_path).attrs["phased"]          # still opens as a Dataset
    with pytest.raises(ValueError, match="phase-corrected"):
        open_rfmix(str(fb_dir), source="fb", cache_dir=tmp_path, verbose=False)


def test_reuse_rejects_a_directory_that_is_not_a_store(msp_dir, tmp_path):
    (tmp_path / "chr1.zarr").mkdir()
    with pytest.raises(ValueError, match="not a readable Zarr store"):
        open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, verbose=False)


def test_reuse_survives_compressing_the_sources(fb_dir, tmp_path):
    src = tmp_path / "src"
    shutil.copytree(fb_dir, src)
    cache = tmp_path / "cache"
    ref = open_rfmix(str(src), source="fb", cache_dir=cache, verbose=False).haplotype_ancestry.values

    for f in sorted(src.glob("chr1.*[vQ]")):   # gzip the .fb.tsv and .rfmix.Q: same data, other names and sizes
        with gzip.open(f"{f}.gz", "wb") as out:
            out.write(f.read_bytes())
        f.unlink()
    ds = open_rfmix(str(src), source="fb", cache_dir=cache, verbose=False)
    np.testing.assert_array_equal(ds.haplotype_ancestry.values, ref)

    # a compressed source that changes afterwards is still noticed
    q = src / "chr1.rfmix.Q.gz"
    open_rfmix(str(src), source="fb", cache_dir=cache, overwrite=True, verbose=False)
    with gzip.open(q, "ab") as out:
        out.write(b"\n")
    with pytest.raises(ValueError, match=r"chr1\.rfmix\.Q\.gz changed since it was built"):
        open_rfmix(str(src), source="fb", cache_dir=cache, verbose=False)


def test_store_attributes_are_plain_values(msp_dir, tmp_path):
    # a dict attribute cannot be written by ds.to_netcdf(); sizes are a list aligned with the files
    convert(str(msp_dir), "msp", tmp_path, verbose=False)
    one = open_local_ancestry(tmp_path, chrom="chr1")
    both = open_local_ancestry(tmp_path)
    for ds in (one, both):
        for key, value in ds.attrs.items():
            assert isinstance(value, (str, int, float, list)), key
            if isinstance(value, list):
                assert all(isinstance(v, (str, int, float)) for v in value), key
        files, sizes = ds.attrs["source_files"], ds.attrs["source_file_sizes"]
        assert sizes == [os.path.getsize(f) for f in files]
    assert len(both.attrs["source_files"]) > len(one.attrs["source_files"])
