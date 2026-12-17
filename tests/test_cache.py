"""Cache writes are atomic, and an existing store is reused only when it matches the request."""
import json
import shutil

import numpy as np
import pytest

from rfmix_reader import convert, open_local_ancestry, open_rfmix
from rfmix_reader.cli import main as cli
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


def test_partial_left_by_killed_writer_is_replaced(msp_dir, tmp_path):
    # a hard kill (SIGKILL, out of memory) skips the clean-up and leaves the partial directory
    (tmp_path / ".chr1.zarr.partial" / "c").mkdir(parents=True)
    open_rfmix(str(msp_dir), chrom="chr1", cache_dir=tmp_path, verbose=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chr1.zarr"]
    assert open_local_ancestry(tmp_path).sizes["variant"] == 4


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
