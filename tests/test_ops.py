"""Dataset operations: BED, positions, Parquet, interpolation, TAGORE."""
import numpy as np
import pandas as pd
import pytest

from rfmix_reader import open_rfmix
from rfmix_reader.core.legacy import codes_from_counts, from_legacy
from rfmix_reader.ops.bed import run_boundaries, to_bed
from rfmix_reader.ops.interpolate import build_variant_grid, interpolate
from rfmix_reader.ops.parquet import to_parquet
from rfmix_reader.ops.positions import at_positions, chromosome_index, counts_at, locus_index


# ------------------------------------------------------------------ helpers
def test_codes_from_counts_round_trip():
    counts = np.array([[2, 0], [1, 1], [0, 2], [-1, -1], [1, 0]], dtype=np.int8)
    codes = codes_from_counts(counts)
    np.testing.assert_array_equal(codes, [[0, 0], [0, 1], [1, 1], [-1, -1], [-1, -1]])
    floats = np.array([[1.9, 0.1], [np.nan, 1.0]], dtype=np.float32)
    np.testing.assert_array_equal(codes_from_counts(floats), [[0, 0], [-1, -1]])
    three = np.array([[[0, 1, 1]]], dtype=np.int8)
    np.testing.assert_array_equal(codes_from_counts(three), [[[1, 2]]])


def test_from_legacy_matches_open(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)
    loci, g_anc, admix = ds.la.to_legacy()
    ds2 = from_legacy(loci, g_anc, admix)
    assert ds2.la.samples == ds.la.samples and ds2.la.ancestries == ds.la.ancestries
    np.testing.assert_array_equal(ds2.la.counts.values, ds.la.counts.values)
    assert ds2.la.chromosomes == ["chr1", "chr2"] and ds2.sizes["contig"] == 2
    pd.testing.assert_frame_equal(ds2.la.global_ancestry, ds.la.global_ancestry)


def test_from_legacy_without_g_anc():
    counts = np.zeros((3, 2, 2), dtype=np.int8) + np.array([1, 1], dtype=np.int8)
    loci = pd.DataFrame({"chromosome": ["chr1"] * 3, "physical_position": [1, 2, 3]})
    ds = from_legacy(loci, None, counts)
    assert ds.la.samples == ["Sample_1", "Sample_2"] and ds.la.ancestries == ["anc_0", "anc_1"]
    np.testing.assert_allclose(ds.la.global_ancestry[["anc_0", "anc_1"]].to_numpy(), 0.5)


def test_from_legacy_global_ancestry_is_length_weighted():
    # anc_0 at two close loci, anc_1 at one far locus: 600.5 vs 500.5 of 1101 bp
    counts = np.array([[[2, 0]], [[2, 0]], [[0, 2]]], dtype=np.int8)
    loci = pd.DataFrame({"chromosome": ["chr1"] * 3, "physical_position": [100, 200, 1200]})
    ds = from_legacy(loci, None, counts)
    np.testing.assert_allclose(ds.la.global_ancestry[["anc_0", "anc_1"]].to_numpy(),
                               [[600.5 / 1101, 500.5 / 1101]], rtol=1e-6)


# ------------------------------------------------------------------ BED
def test_run_boundaries():
    states = np.array([[2, 0], [2, 0], [1, 1], [0, 2], [0, 2], [2, 0]])
    assert run_boundaries(states) == [(0, 2, 0), (2, 3, 2), (3, 5, 3), (5, 6, 5)]
    # single-row runs (index 2 and the trailing index 5) are absorbed into the previous run
    assert run_boundaries(states, min_segment=2) == [(0, 3, 0), (3, 6, 3)]
    # a short leading run is absorbed into the following run
    assert run_boundaries(np.array([[1, 1], [2, 0], [2, 0]]), min_segment=2) == [(0, 3, 1)]
    assert run_boundaries(np.zeros((0, 2))) == []


def test_to_bed_from_reader(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)
    bed = to_bed(ds, "Sample_1")
    assert list(bed.columns) == ["chromosome", "start", "end", "Sample_1_EUR", "Sample_1_AFR"]
    chr1 = bed[bed["chromosome"] == "chr1"]
    # Sample_1 on chr1: EUR/EUR, EUR/AFR, AFR/AFR, AFR/AFR -> three runs
    assert chr1[["start", "end"]].values.tolist() == [[10000, 49999], [50000, 89999], [90000, 169999]]
    assert chr1[["Sample_1_EUR", "Sample_1_AFR"]].values.tolist() == [[2, 0], [1, 1], [0, 2]]
    chr2 = bed[bed["chromosome"] == "chr2"]
    assert chr2[["start", "end"]].values.tolist() == [[20000, 179999]]
    assert bed.equals(ds.la.to_bed(0))
    with pytest.raises(KeyError):
        to_bed(ds, "nobody")
    with pytest.raises(IndexError):
        to_bed(ds, 7)


def test_to_bed_min_segment():
    counts = np.zeros((10, 1, 2), dtype=np.int8)
    counts[:, 0, :] = [2, 0]
    counts[4, 0, :] = [1, 1]                      # one-variant blip
    loci = pd.DataFrame({"chromosome": ["chr1"] * 10, "physical_position": np.arange(10) * 100})
    ds = from_legacy(loci, None, counts)
    assert len(to_bed(ds, 0)) == 3
    bed = to_bed(ds, 0, min_segment=2)
    assert len(bed) == 1 and bed.loc[0, ["start", "end"]].tolist() == [0, 900]


# ------------------------------------------------------------------ positions
def test_at_positions_aggregate_and_sample_level(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)
    loci = pd.DataFrame({
        "variant_id": ["inside", "boundary", "outside", "other_chrom"],
        "chrom": ["1", "chr1", "chr1", "chr9"],
        "pos": [10001, 49999, 90000 + 80000, 5],
    })
    out = at_positions(ds, loci)
    assert out["variant_id"].tolist() == loci["variant_id"].tolist()
    assert out["matched"].tolist() == [True, True, False, False]
    # segment 0: S1 EUR/EUR, S2 EUR/AFR, S3 AFR/AFR -> EUR 3, AFR 3
    assert out.loc[0, "EUR_haplotypes"] == 3 and out.loc[0, "AFR_haplotypes"] == 3
    assert out.loc[0, "n_haplotypes"] == 6 and out.loc[0, "n_samples"] == 3
    assert out.loc[1, "EUR_fraction"] == pytest.approx(0.5)
    assert np.isnan(out.loc[2, "EUR_fraction"]) and out.loc[2, "n_haplotypes"] == 0

    per = at_positions(ds, loci.iloc[:1], samples=["Sample_3"], aggregate=False)
    assert per.shape[0] == 1 and per.loc[0, "sample_id"] == "Sample_3"
    assert per.loc[0, "EUR_copies"] == 0 and per.loc[0, "AFR_copies"] == 2

    allp = at_positions(ds, loci, aggregate=False)
    assert allp.shape[0] == 12 and np.isnan(allp.loc[allp["variant_id"] == "outside", "EUR_copies"]).all()

    with pytest.raises(ValueError, match="Samples not found"):
        at_positions(ds, loci, samples=["nope"])
    with pytest.raises(ValueError, match="must contain"):
        at_positions(ds, loci.drop(columns="pos"))
    assert at_positions(ds, loci.iloc[:0]).empty


def test_at_positions_nearest(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)
    loci = pd.DataFrame({"chrom": ["chr1", "chr1"], "pos": [200000, 60000]})
    out = at_positions(ds, loci, method="nearest")
    assert out["matched"].tolist() == [True, True]
    assert out.loc[0, "AFR_haplotypes"] == 3   # nearest is the last segment (130000)


def test_at_positions_nearest_tolerance(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)     # chr1 segment starts 10000/50000/90000/130000
    loci = pd.DataFrame({"chrom": ["chr1"] * 4, "pos": [50_000_000, 130500, 9000, 70500],
                         "tag": ["far", "near", "before", "between"]})
    far = at_positions(ds, loci, method="nearest")
    assert far["matched"].all()                      # no cap: 50 Mb away still matches
    capped = at_positions(ds, loci, method="nearest", tolerance=1000)
    assert capped["matched"].tolist() == [False, True, True, False]
    assert capped["tag"].tolist() == loci["tag"].tolist()
    assert np.isnan(capped.loc[0, "EUR_fraction"]) and capped.loc[0, "n_haplotypes"] == 0
    pd.testing.assert_frame_equal(capped.loc[[1, 2]], far.loc[[1, 2]])
    # same rule as locus_index
    idx = ds.la.locus_index("chr1", loci["pos"], method="nearest", tolerance=1000)
    assert (idx >= 0).tolist() == capped["matched"].tolist()
    per = ds.la.at_positions(loci, method="nearest", tolerance=1000, aggregate=False)
    assert per.loc[per["tag"] == "far", "EUR_copies"].isna().all()
    # stepwise ignores tolerance, as locus_index does
    pd.testing.assert_frame_equal(at_positions(ds, loci, tolerance=1000), at_positions(ds, loci))


# ------------------------------------------------------------------ parquet
def test_to_parquet_streaming(msp_dir, tmp_path):
    pytest.importorskip("pyarrow")
    ds = open_rfmix(str(msp_dir), verbose=False)
    files = to_parquet(ds, tmp_path, prefix="la", rows_per_file=3)
    assert [f.name for f in files] == ["la.chr1-0.parquet", "la.chr1-1.parquet", "la.chr2-0.parquet",
                                       "la.chr2-1.parquet"]
    chr1 = pd.concat([pd.read_parquet(f) for f in files[:2]], ignore_index=True)
    names = ["Sample_1_EUR", "Sample_1_AFR", "Sample_2_EUR", "Sample_2_AFR", "Sample_3_EUR", "Sample_3_AFR"]
    assert list(chr1.columns) == ["chrom", "pos", "hap", *names]
    assert chr1["hap"].iloc[0] == "chr1_10000"
    np.testing.assert_array_equal(chr1[names].to_numpy(), ds.la.counts.values[:4].reshape(4, -1))


# ------------------------------------------------------------------ interpolation
def test_build_variant_grid(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)
    variants = pd.DataFrame({"chrom": ["1", "1", "chr2", "chr7"], "pos": [12000, 50000, 25000, 1]})
    grid = build_variant_grid(ds, variants)
    assert grid["chrom"].tolist() == ["chr1"] * 5 + ["chr2"] * 5
    assert grid.loc[grid["pos"] == 12000, "i"].isna().all()
    assert grid.loc[grid["pos"] == 50000, "i"].iloc[0] == 1
    assert build_variant_grid(ds, variants, include_source=False).shape[0] == 3


def test_interpolate_stepwise_and_linear(msp_dir, tmp_path):
    ds = open_rfmix(str(msp_dir), verbose=False)
    variants = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "pos": [12000, 95000, 25000]})
    out = interpolate(ds, variants, tmp_path / "z", method="stepwise", chunk_size=4)
    assert tuple(out.dims) == ("variant", "sample", "ancestry")
    assert out.sizes["variant"] == 11
    vals = out.values
    # 12000 lies in segment 0 (EUR/EUR, EUR/AFR, AFR/AFR); 95000 in segment 2
    pos = out.variant_position.values
    np.testing.assert_array_equal(vals[pos == 12000][0], [[2, 0], [1, 1], [0, 2]])
    np.testing.assert_array_equal(vals[pos == 95000][0], ds.la.counts.values[2])
    assert not np.isnan(vals).any()
    assert ds.la.interpolate(variants, tmp_path / "z2", method="linear").sizes["variant"] == 11


def test_interpolate_uses_source_variants_as_anchors(msp_dir, tmp_path):
    """``include_source`` selects the returned rows, never the anchors.

    Requested positions between two source variants must be interpolated from
    those variants.  Regression: the grid was built without the source rows,
    so the imputer only saw requested positions that happened to coincide with
    a variant -- here none of them, which left every value NaN.
    """
    ds = open_rfmix(str(msp_dir), verbose=False)
    variants = pd.DataFrame({"chrom": ["chr1", "chr1"], "pos": [30000, 70000]})

    out = interpolate(ds, variants, tmp_path / "z", method="linear", include_source=False)
    assert out.sizes["variant"] == 2
    assert out.variant_position.values.tolist() == [30000, 70000]
    assert set(out.chromosome.values.tolist()) == {"chr1"}       # chr2 was not asked for
    assert not np.isnan(out.values).any()

    pos = ds.variant_position.values[:4].astype(float)           # the chr1 anchors
    counts = ds.la.counts.values[:4]
    expect = np.empty((2, *counts.shape[1:]), dtype=np.float32)
    for s in range(counts.shape[1]):
        for a in range(counts.shape[2]):
            expect[:, s, a] = np.interp([30000, 70000], pos, counts[:, s, a])
    np.testing.assert_allclose(out.values, expect, atol=1e-6)

    # identical to asking for the union and selecting the two requested rows
    full = interpolate(ds, variants, tmp_path / "z2", method="linear", include_source=True)
    keep = np.isin(full.variant_position.values, [30000, 70000])
    np.testing.assert_allclose(out.values, full.values[keep], atol=1e-6)


# ------------------------------------------------------------------ tagore
def test_to_tagore(msp_dir):
    pytest.importorskip("matplotlib")
    ds = open_rfmix(str(msp_dir), verbose=False)
    out = ds.la.to_tagore("Sample_1")
    for col in ("#chr", "start", "stop", "feature", "size", "color", "chrCopy"):
        assert col in out.columns
    bed = ds.la.to_bed("Sample_1")
    assert out.shape[0] == int(bed[["Sample_1_EUR", "Sample_1_AFR"]].to_numpy().sum())


# ------------------------------------------------------------------ zarr-backed inputs
def test_ops_on_cached_dataset(msp_dir, tmp_path):
    """Operations must accept the string dtypes a Zarr-backed Dataset returns."""
    pytest.importorskip("pyarrow")
    from rfmix_reader import open_local_ancestry

    mem = open_rfmix(str(msp_dir), verbose=False)
    open_rfmix(str(msp_dir), cache_dir=tmp_path / "c", verbose=False)
    ds = open_local_ancestry(tmp_path / "c")

    pd.testing.assert_frame_equal(to_bed(ds, "Sample_1"), to_bed(mem, "Sample_1"))
    loci = pd.DataFrame({"chrom": ["chr1", "chr2"], "pos": [10001, 25000]})
    pd.testing.assert_frame_equal(at_positions(ds, loci), at_positions(mem, loci))
    files = to_parquet(ds, tmp_path / "pq", prefix="la")
    assert [f.name for f in files] == ["la.chr1-0.parquet", "la.chr2-0.parquet"]
    out = interpolate(ds, loci, tmp_path / "z", method="stepwise")
    assert out.sizes["variant"] == 10 and out.chromosome.values.tolist()[:5] == ["chr1"] * 5
    assert ds.la.to_legacy()[0]["chromosome"].astype(str).tolist() == mem.la.to_legacy()[0]["chromosome"].astype(str).tolist()


# ------------------------------------------------------- chromosome / locus index
def test_sel_chrom_and_chromosome_index(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)
    np.testing.assert_array_equal(chromosome_index(ds, "chr1"), [0, 1, 2, 3])
    np.testing.assert_array_equal(chromosome_index(ds, "2"), [4, 5, 6, 7])       # label normalised
    sub = ds.la.sel_chrom("chr2")
    assert sub.sizes["variant"] == 4 and set(sub.chromosome.values) == {"chr2"}
    np.testing.assert_array_equal(sub.la.counts.values, ds.la.counts.values[4:8])
    with pytest.raises(KeyError, match="chr9"):
        ds.la.sel_chrom("chr9")

    # non-contiguous / unsorted layouts still resolve, in position order
    shuffled = ds.isel(variant=[5, 0, 4, 2, 1, 3, 7, 6])
    np.testing.assert_array_equal(shuffled.la.sel_chrom("chr1").variant_position.values,
                                  ds.la.sel_chrom("chr1").variant_position.values)
    np.testing.assert_array_equal(shuffled.la.counts_at("chr2", [20000, 60000]),
                                  ds.la.counts_at("chr2", [20000, 60000]))


def test_sel_region_is_a_slice_and_matches_mask(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)
    sub = ds.la.sel_region("chr1", 50000, 129999)
    assert sub.variant_position.values.tolist() == [50000, 90000]
    assert ds.la.sel_region("chr1", 200000, 300000).sizes["variant"] == 0
    assert ds.la.sel_region("chr9").sizes["variant"] == 0
    pos = ds.variant_position.values
    end = ds.segment_end.values
    chrom = ds.chromosome.values
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = sorted(rng.integers(0, 200000, 2))
        mask = (chrom == "chr1") & (end >= a) & (pos <= b)      # rows overlapping [a, b]
        np.testing.assert_array_equal(ds.la.sel_region("chr1", a, b).variant_position.values, pos[mask])


def test_sel_region_returns_segments_overlapping_the_region(msp_dir):
    """A segment that covers the region, or straddles one of its ends, is returned whole."""
    ds = open_rfmix(str(msp_dir), verbose=False)     # chr1: 10000-49999, 50000-89999, 90000-129999, 130000-169999

    def starts(a, b):
        return ds.la.sel_region("chr1", a, b).variant_position.values.tolist()

    assert starts(20000, 30000) == [10000]                # inside one segment
    assert starts(40000, 60000) == [10000, 50000]         # straddles a boundary
    assert starts(49999, 50000) == [10000, 50000]         # last base of one, first of the next
    assert starts(169999, 200000) == [130000]             # touches the last base
    assert starts(5000, 9999) == [] and starts(170000, 200000) == []
    assert starts(None, 10000) == [10000] and starts(160000, None) == [130000]
    assert starts(30000, 20000) == []                     # start after end
    sub = ds.la.sel_region("chr1", 20000, 30000)
    np.testing.assert_array_equal(sub.la.counts.values, ds.la.counts.values[:1])
    assert ds.la.sel_region("1", 20000, 30000).sizes["variant"] == 1


def test_sel_region_on_markers_keeps_positions_in_range(fb_dir):
    ds = open_rfmix(str(fb_dir), source="fb", verbose=False)   # markers 5030578 ... 5032000
    got = ds.la.sel_region("chr1", 5030960, 5031455).variant_position.values.tolist()
    assert got == [5030960, 5031200, 5031455]
    assert ds.la.sel_region("chr1", 5030961, 5031199).sizes["variant"] == 0


def test_locus_index_stepwise_and_nearest(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)     # chr1 segments start 10000/50000/90000/130000, 40 kb each
    q = [10000, 49999, 50000, 200000, 5000]
    np.testing.assert_array_equal(ds.la.locus_index("chr1", q), [0, 0, 1, -1, -1])
    np.testing.assert_array_equal(ds.la.locus_index("chr1", q, method="nearest"), [0, 1, 1, 3, 0])
    np.testing.assert_array_equal(ds.la.locus_index("chr1", q, method="nearest", tolerance=1000),
                                  [0, 1, 1, -1, -1])
    np.testing.assert_array_equal(ds.la.locus_index("chr9", q), [-1] * 5)
    # global on the whole Dataset, local on the chromosome subset
    assert ds.la.locus_index("chr2", [20000]).tolist() == [4]
    assert ds.la.sel_chrom("chr2").la.locus_index("chr2", [20000]).tolist() == [0]
    with pytest.raises(ValueError):
        locus_index(ds, "chr1", q, method="linear")


def test_counts_at_matches_at_positions(msp_dir):
    ds = open_rfmix(str(msp_dir), verbose=False)
    q = [10000, 200000, 130000]
    out = counts_at(ds, "chr1", q)
    assert out.shape == (3, 3, 2) and out.dtype == np.int8
    np.testing.assert_array_equal(out[0], ds.la.counts.values[0])
    np.testing.assert_array_equal(out[2], ds.la.counts.values[3])
    assert (out[1] == -1).all()
    ref = at_positions(ds, pd.DataFrame({"chrom": ["chr1"] * 3, "pos": q}), aggregate=False)
    got = out.reshape(-1, 2).astype(float)
    got[got < 0] = np.nan
    np.testing.assert_array_equal(np.nan_to_num(ref[["EUR_copies", "AFR_copies"]].to_numpy(), nan=-9),
                                  np.nan_to_num(got, nan=-9))
