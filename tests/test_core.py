"""Schema, accessor and Zarr store round trips on tiny synthetic data."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rfmix_reader.core import build_dataset, concat_datasets, open_store, validate, write_store
from rfmix_reader.formats.base import Chunk, Header


def _codes():
    # 5 variants, 2 samples: S1 = EUR/EUR then EUR/AFR ..., S2 has a missing hap at row 2
    codes = np.zeros((5, 2, 2), dtype=np.int8)
    codes[:, 0, 1] = [0, 1, 1, 1, 0]
    codes[:, 1, :] = [[1, 1], [1, 0], [-1, 0], [0, 0], [1, 1]]
    return codes


def _dataset(**kw):
    codes = _codes()
    return build_dataset(
        ["chr1"] * 5, np.arange(100, 600, 100), None, codes, ["S1", "S2"], ["EUR", "AFR"],
        global_ancestry=np.array([[0.7, 0.3], [0.2, 0.8]], dtype=np.float32),
        source_format="test", **kw,
    )


def test_build_dataset_schema_and_validate():
    ds = _dataset()
    validate(ds)
    assert dict(ds.sizes) == {"variant": 5, "sample": 2, "ploidy": 2, "ancestry": 2, "contig": 1}
    assert ds.haplotype_ancestry.dtype == np.int8
    assert ds.la.samples == ["S1", "S2"] and ds.la.ancestries == ["EUR", "AFR"]
    assert ds.la.chromosomes == ["chr1"]
    assert ds.contig.values.tolist() == ["chr1"]
    assert ds.attrs["source_format"] == "test"
    np.testing.assert_array_equal(ds.segment_end.values, ds.variant_position.values)


def test_build_dataset_shape_errors():
    with pytest.raises(ValueError, match="haplotype_ancestry"):
        build_dataset(["chr1"] * 5, np.arange(5), None, np.zeros((5, 3, 2), np.int8), ["S1", "S2"], ["A", "B"])
    with pytest.raises(ValueError, match="chromosome"):
        build_dataset(["chr1"] * 4, np.arange(5), None, np.zeros((5, 2, 2), np.int8), ["S1", "S2"], ["A", "B"])


def test_validate_rejects_bad_dims():
    ds = _dataset()
    bad = ds.assign(haplotype_ancestry=ds.haplotype_ancestry.astype(np.int32))
    with pytest.raises(ValueError, match="int8"):
        validate(bad)
    with pytest.raises(ValueError, match="no 'haplotype_ancestry'"):
        validate(xr.Dataset())


def test_accessor_counts_and_missing():
    ds = _dataset()
    counts = ds.la.counts
    assert tuple(counts.dims) == ("variant", "sample", "ancestry")
    c = counts.values
    assert c.dtype == np.int8
    np.testing.assert_array_equal(c[:, 0, :], [[2, 0], [1, 1], [1, 1], [1, 1], [2, 0]])
    np.testing.assert_array_equal(c[2, 1, :], [-1, -1])
    np.testing.assert_array_equal(c[0, 1, :], [0, 2])


def test_accessor_global_ancestry_and_legacy():
    ds = _dataset()
    g = ds.la.global_ancestry
    assert list(g.columns) == ["sample_id", "EUR", "AFR", "chrom"]
    assert g["chrom"].tolist() == ["chr1", "chr1"]
    loci, g2, arr = ds.la.to_legacy()
    assert list(loci.columns) == ["chromosome", "physical_position", "i"]
    assert loci["i"].tolist() == [0, 1, 2, 3, 4]
    assert loci["physical_position"].dtype == np.int32
    np.testing.assert_array_equal(arr.compute(), ds.la.counts.values)
    pd.testing.assert_frame_equal(g2, g)


def test_accessor_sel_region():
    ds = _dataset()
    sub = ds.la.sel_region("1", 200, 400)
    assert sub.variant_position.values.tolist() == [200, 300, 400]
    assert ds.la.sel_region("chr2").sizes["variant"] == 0


def _three_ancestry_dataset():
    # 4 variants, 2 samples, ancestries A/B/C: every code is used, one haplotype is missing
    codes = np.array([
        [[0, 1], [2, 2]],
        [[1, 2], [0, -1]],
        [[2, 0], [1, 1]],
        [[0, 0], [2, 1]],
    ], dtype=np.int8)
    post = np.random.default_rng(0).random((4, 2, 2, 3)).astype(np.float32)
    ga = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]], dtype=np.float32)
    return build_dataset(["chr1"] * 4, [100, 200, 300, 400], None, codes, ["S1", "S2"],
                         ["A", "B", "C"], posterior=post, global_ancestry=ga, chunk_rows=2)


def _decoded(ds):
    """Ancestry label of every haplotype (``-1`` decodes to ``"<missing>"``)."""
    return np.array(ds.la.ancestries + ["<missing>"])[ds.haplotype_ancestry.values]


@pytest.mark.parametrize("lazy", [True, False])
def test_reorder_ancestries_keeps_labels_with_data(lazy):
    ds = _three_ancestry_dataset()
    if not lazy:
        ds = ds.compute()
    out = ds.la.reorder_ancestries(["C", "A", "B"])
    validate(out)
    assert out.la.ancestries == ["C", "A", "B"]
    assert hasattr(out.haplotype_ancestry.data, "dask") == lazy
    # codes are renumbered (A: 0 -> 1, B: 1 -> 2, C: 2 -> 0), so every haplotype keeps its label
    np.testing.assert_array_equal(out.haplotype_ancestry.values[0], [[1, 2], [0, 0]])
    np.testing.assert_array_equal(_decoded(out), _decoded(ds))
    assert out.haplotype_ancestry.values[1, 1, 1] == -1
    for a in ["A", "B", "C"]:
        np.testing.assert_array_equal(out.la.counts.sel(ancestry=a).values,
                                      ds.la.counts.sel(ancestry=a).values)
        np.testing.assert_array_equal(out.la.posterior.sel(ancestry=a).values,
                                      ds.la.posterior.sel(ancestry=a).values)
    g = out.la.global_ancestry
    assert list(g.columns) == ["sample_id", "C", "A", "B", "chrom"]
    pd.testing.assert_frame_equal(g[["sample_id", "A", "B", "C", "chrom"]], ds.la.global_ancestry)
    # the source Dataset is untouched
    assert ds.la.ancestries == ["A", "B", "C"]
    np.testing.assert_array_equal(ds.haplotype_ancestry.values[0], [[0, 1], [2, 2]])


def test_reorder_ancestries_on_store(tmp_path):
    codes = _codes()
    header = Header(samples=["S1", "S2"], ancestries=["EUR", "AFR"], source_files=[], chrom="chr1")
    chunk = Chunk(np.array(["chr1"] * 5), np.arange(100, 600, 100, dtype=np.int32),
                  np.arange(100, 600, 100, dtype=np.int32), codes)
    ds = open_store(write_store(header, [chunk], tmp_path / "chr1.zarr", chunk_rows=2))
    out = ds.la.reorder_ancestries(["AFR", "EUR"])
    assert out.la.ancestries == ["AFR", "EUR"]
    np.testing.assert_array_equal(_decoded(out), _decoded(ds))
    np.testing.assert_array_equal(out.la.counts.values, ds.la.counts.values[..., ::-1])
    np.testing.assert_array_equal(out.global_ancestry.values, ds.global_ancestry.values[..., ::-1])


def test_reorder_ancestries_identity_and_errors():
    ds = _three_ancestry_dataset()
    assert ds.la.reorder_ancestries(("A", "B", "C")) is ds
    with pytest.raises(ValueError, match=r"missing \['C'\]"):
        ds.la.reorder_ancestries(["A", "B"])
    with pytest.raises(ValueError, match=r"unknown \['D'\]"):
        ds.la.reorder_ancestries(["A", "B", "C", "D"])
    with pytest.raises(ValueError, match=r"repeats \['A'\]"):
        ds.la.reorder_ancestries(["A", "A", "B", "C"])


def test_remap_codes_leaves_missing_and_out_of_range():
    from rfmix_reader.core.codes import remap_codes

    codes = np.array([0, 1, 2, -1, 5], dtype=np.int8)
    out = remap_codes(codes, [2, 0, 1])
    assert out.dtype == np.int8
    np.testing.assert_array_equal(out, [2, 0, 1, -1, 5])


def test_concat_datasets_two_chromosomes():
    a = _dataset()
    b = build_dataset(["chr2"] * 5, np.arange(10, 60, 10), None, _codes(), ["S1", "S2"], ["EUR", "AFR"],
                      global_ancestry=np.full((2, 2), 0.5, np.float32), source_format="test")
    ds = concat_datasets([a, b])
    assert ds.sizes["variant"] == 10 and ds.sizes["contig"] == 2
    assert ds.la.chromosomes == ["chr1", "chr2"]
    assert ds.la.global_ancestry["chrom"].tolist() == ["chr1"] * 2 + ["chr2"] * 2
    with pytest.raises(ValueError, match="Sample"):
        concat_datasets([a, b.assign_coords(sample_id=("sample", ["X", "Y"]))])
    with pytest.raises(ValueError, match="Ancestry"):
        concat_datasets([a, b.assign_coords(ancestry=("ancestry", ["AFR", "EUR"]))])


def test_write_store_round_trip(tmp_path):
    codes = _codes()
    header = Header(samples=["S1", "S2"], ancestries=["EUR", "AFR"], source_files=["x.msp.tsv"],
                    chrom="chr1", global_ancestry=None)
    chunks = [
        Chunk(np.array(["chr1"] * 3), np.array([100, 200, 300], np.int32),
              np.array([150, 250, 350], np.int32), codes[:3]),
        Chunk(np.array(["chr1"] * 2), np.array([400, 500], np.int32),
              np.array([450, 550], np.int32), codes[3:]),
    ]
    path = write_store(header, chunks, tmp_path / "chr1.zarr", chunk_rows=2, source_format="test")
    ds = open_store(path)
    validate(ds)
    assert ds.sizes["variant"] == 5
    assert ds.haplotype_ancestry.data.chunks[0] == (2, 2, 1)
    np.testing.assert_array_equal(ds.haplotype_ancestry.values, codes)
    assert ds.chromosome.values.tolist() == ["chr1"] * 5
    assert ds.segment_end.values.tolist() == [150, 250, 350, 450, 550]
    assert ds.la.samples == ["S1", "S2"] and ds.la.ancestries == ["EUR", "AFR"]
    assert ds.attrs["source_format"] == "test" and ds.attrs["n_variants"] == 5
    assert ds.la.posterior is None
    # global ancestry computed from the codes, weighted by base pairs: each row covers
    # its own 51 bp plus half of the 49 bp gap on each side -> 75.5, 100, 100, 100, 75.5
    # (the gap between the two chunks is split like the others)
    g = ds.la.global_ancestry
    # S1: EUR haplotypes per row 2, 1, 1, 1, 2 -> EUR 602 of 902 bp
    np.testing.assert_allclose(g.loc[0, ["EUR", "AFR"]].to_numpy(dtype=float),
                               [602 / 902, 300 / 902], atol=1e-6)
    # S2: [1,1],[1,0],[-1,0],[0,0],[1,1] -> EUR 400, AFR 402 of 802 called bp
    np.testing.assert_allclose(g.loc[1, ["EUR", "AFR"]].to_numpy(dtype=float),
                               [400 / 802, 402 / 802], atol=1e-6)


def test_write_store_with_posterior_and_overwrite(tmp_path):
    codes = _codes()[:2]
    post = np.random.default_rng(0).random((2, 2, 2, 2)).astype(np.float32)
    header = Header(samples=["S1", "S2"], ancestries=["EUR", "AFR"], source_files=[],
                    chrom="chr1", has_posterior=True,
                    global_ancestry=np.array([[0.5, 0.5], [0.5, 0.5]], np.float32))
    chunk = Chunk(np.array(["chr1"] * 2), np.array([1, 2], np.int32), np.array([1, 2], np.int32),
                  codes, posterior=post)
    path = write_store(header, [chunk], tmp_path / "chr1.zarr")
    ds = open_store(path)
    np.testing.assert_allclose(ds.la.posterior.values, post)
    with pytest.raises(FileExistsError):
        write_store(header, [chunk], path, overwrite=False)
    write_store(header, [chunk], path, overwrite=True)


def test_write_store_rejects_bad_chunk(tmp_path):
    header = Header(samples=["S1"], ancestries=["A", "B"], source_files=[], chrom="chr1")
    bad = Chunk(np.array(["chr1"]), np.array([1], np.int32), np.array([1], np.int32),
                np.zeros((1, 2, 2), np.int8))
    with pytest.raises(ValueError, match="codes have shape"):
        write_store(header, [bad], tmp_path / "x.zarr")
