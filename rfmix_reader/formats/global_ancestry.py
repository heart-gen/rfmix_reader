"""
Global-ancestry tables (RFMix ``.rfmix.Q``, FLARE ``.global.anc.gz``) as
arrays, and the fallback that derives global ancestry from the local calls
when a source has no such table.

The fallback is weighted by length.  Every base pair from the first row's
start to the last row's end of a chromosome counts once: the bases inside a
row's closed interval ``[variant_position, segment_end]`` belong to that row,
and the uncovered bases between two consecutive rows are split equally
between them (:func:`row_weights`).  For contiguous ``.msp`` segments a row's
weight is its length; for marker callsets it is half the distance between the
markers on either side.  The fraction of ancestry ``k`` for a sample is then
the weight of its haplotypes called ``k`` over the weight of its called
haplotypes.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .common import read_rfmix_q

__all__ = [
    "read_rfmix_q", "read_flare_global", "frame_to_array", "fractions_from_counts",
    "row_weights", "GlobalAncestryAccumulator",
]

#: Elements (rows x samples) per tile when weighting a chunk; bounds temporaries to ~32 MB.
_TILE_ELEMENTS = 4_000_000


def read_flare_global(fn: str) -> pd.DataFrame:
    """FLARE ``.global.anc.gz`` as ``sample_id`` + one float32 column per ancestry."""
    from .flare_vcf import _read_anc_noi

    return _read_anc_noi(fn)


def frame_to_array(df: Optional[pd.DataFrame], samples: Sequence[str],
                   ancestries: Sequence[str]) -> Optional[np.ndarray]:
    """
    ``(S, A)`` float32 array of ``df`` aligned to ``samples`` / ``ancestries``.

    Returns ``None`` when ``df`` is None.  Raises if a sample or ancestry is
    missing from the table.
    """
    if df is None:
        return None
    missing_anc = [a for a in ancestries if a not in df.columns]
    if missing_anc:
        raise ValueError(
            f"Global ancestry table lacks columns {missing_anc}; "
            f"expected {list(ancestries)} (found {list(df.columns)})."
        )
    table = df.set_index(df["sample_id"].astype(str))
    missing_samples = [s for s in samples if s not in table.index]
    if missing_samples:
        raise ValueError(
            f"Global ancestry table lacks {len(missing_samples)} sample(s), "
            f"e.g. {missing_samples[:3]}."
        )
    return table.loc[list(samples), list(ancestries)].to_numpy(dtype=np.float32)


def fractions_from_counts(counts: np.ndarray) -> np.ndarray:
    """``(S, A)`` haplotype counts or weights -> per-sample fractions (0 where a sample has none)."""
    counts = np.asarray(counts, dtype=np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(totals > 0, counts / totals, 0.0)
    return frac.astype(np.float32)


def _half_gaps(prev_end, next_pos) -> np.ndarray:
    """Half the uncovered bases between consecutive rows (0 when they touch or overlap)."""
    gap = np.asarray(next_pos, dtype=np.int64) - np.asarray(prev_end, dtype=np.int64) - 1
    return 0.5 * np.maximum(gap, 0).astype(np.float64)


def row_weights(pos, end, chrom=None) -> np.ndarray:
    """
    Base pairs each row stands for (float64, one per row).

    A row's weight is the length of its closed interval ``[pos, end]`` (at
    least 1) plus half of the uncovered gap to each neighbouring row, so the
    weights of a chromosome sum to its span from the first ``pos`` to the
    last ``end``.  Gaps are not bridged where ``chrom`` changes.
    """
    pos = np.asarray(pos, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    w = np.maximum(end - pos + 1, 1).astype(np.float64)
    if pos.size > 1:
        half = _half_gaps(end[:-1], pos[1:])
        if chrom is not None:
            chrom = np.asarray(chrom)
            half = np.where(chrom[1:] == chrom[:-1], half, 0.0)
        w[:-1] += half
        w[1:] += half
    return w


class GlobalAncestryAccumulator:
    """
    Length-weighted global ancestry from streamed haplotype codes.

    Feed consecutive blocks with :meth:`add`, in genomic order, and read the
    ``(S, A)`` float32 fractions from :meth:`fractions`.  The gap between two
    blocks is split like any other (the last row of the previous block is
    carried over), so the result does not depend on where blocks end.
    """

    def __init__(self, n_samples: int, n_ancestries: int):
        self.n_ancestries = int(n_ancestries)
        self.totals = np.zeros((int(n_samples), self.n_ancestries), dtype=np.float64)
        self._last = None   # (chrom, end, (S, A) haplotype counts of the previous block's last row)

    def _row_counts(self, codes: np.ndarray) -> np.ndarray:
        """``(S, 2)`` codes of one row -> ``(S, A)`` haplotype counts per ancestry."""
        return np.stack([(codes == a).sum(axis=-1) for a in range(self.n_ancestries)],
                        axis=-1).astype(np.float64)

    def add(self, chrom, pos, end, codes) -> None:
        """Add a block: ``chrom``/``pos``/``end`` ``(n,)`` and int8 ``codes`` ``(n, S, 2)``."""
        codes = np.asarray(codes)
        n = codes.shape[0]
        if n == 0:
            return
        chrom = np.asarray(chrom)
        w = row_weights(pos, end, chrom)
        if self._last is not None:
            last_chrom, last_end, last_counts = self._last
            if last_chrom == str(chrom[0]):
                half = float(_half_gaps(last_end, int(pos[0])))
                self.totals += half * last_counts
                w[0] += half
        step = max(1, _TILE_ELEMENTS // max(1, codes.shape[1]))
        for lo in range(0, n, step):
            block, wb = codes[lo:lo + step], w[lo:lo + step]
            for a in range(self.n_ancestries):
                hits = (block[..., 0] == a).astype(np.float64) + (block[..., 1] == a)
                self.totals[:, a] += wb @ hits
        self._last = (str(chrom[-1]), int(np.asarray(end)[-1]), self._row_counts(codes[-1]))

    def fractions(self) -> np.ndarray:
        """``(S, A)`` float32 fractions (0 for a sample without any called haplotype)."""
        return fractions_from_counts(self.totals)
