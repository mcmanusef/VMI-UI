"""Optional corrections for a multi-chip (e.g. quad) Timepix3 detector, on
top of chip_layout's tiling. Both are off by default and switched on in the
Hardware > "chip layout" tab; neither does anything on a single chip.

1. Seam correction. The layout butts the chips' tiles together, but there
   is a physical gap between neighbouring chips, and the pixels along it
   collect charge from about twice the normal area. With it on, cluster
   centroids are computed from gap-corrected hit coordinates: everything
   beyond a seam is shifted out by the gap, and the two pixel rows / columns
   facing the seam sit at the centre of (own pixel + half the gap). Their
   ToT is not rescaled. Cluster coordinates then span the canvas plus one
   gap per seam (512 + gap on a quad). Raw-hit (pixel) images keep integer
   pixel coordinates; there, the counts of the seam rows / columns are
   divided by (1 + gap / 2) instead.

2. Chip time offsets. Each chip's ToA carries its own offset, which changes
   at every acquisition start (in steps of about 12.5 ns). They are measured
   from clusters that straddle a chip boundary -- per adjacent chip pair,
   the median difference of the two sides' mean hit time -- solved by
   weighted least squares with the first chip fixed at 0, and subtracted
   from the pixel hit times before cluster times are computed. An estimate
   is kept per acquisition (raw file folder + file-name stem without its
   running number) and reused for that acquisition's other files.
"""
import dataclasses
import pathlib
import re

import numpy as np

import app_settings
import chip_layout

SEAM_KEY = "chip_correction.seam"
GAP_X_KEY = "chip_correction.gap_x"
GAP_Y_KEY = "chip_correction.gap_y"
TIME_OFFSETS_KEY = "chip_correction.time_offsets"

# Inter-chip gaps of this lab's quad, in pixels.
DEFAULT_GAP_X = 2.5
DEFAULT_GAP_Y = 2.2

# The cv4 root attribute recording which corrections a file's clusters used.
CORRECTION_ATTR = "Chip Correction"

# A straddling cluster needs this many (ToT >= median) hits on each chip,
# and a chip pair this many such clusters, to count.
MIN_STRADDLE_HITS = 5
MIN_STRADDLE_CLUSTERS = 30


@dataclasses.dataclass(frozen=True)
class ChipCorrection:
    seam: bool = False
    gap_x: float = DEFAULT_GAP_X
    gap_y: float = DEFAULT_GAP_Y
    time_offsets: bool = False

    def describe(self):
        parts = []
        if self.seam:
            parts.append(f"seam gap {self.gap_x:g} x {self.gap_y:g} px")
        if self.time_offsets:
            parts.append("chip time offsets")
        return ", ".join(parts) or "none"


OFF = ChipCorrection()


def _gap(key, default):
    try:
        value = float(str(app_settings.get(key, default)).strip())
    except ValueError:
        return default
    return value if np.isfinite(value) and value >= 0 else default


def get_settings():
    """The corrections saved by the "chip layout" tab."""
    return ChipCorrection(
        seam=bool(app_settings.get(SEAM_KEY, False)),
        gap_x=_gap(GAP_X_KEY, DEFAULT_GAP_X),
        gap_y=_gap(GAP_Y_KEY, DEFAULT_GAP_Y),
        time_offsets=bool(app_settings.get(TIME_OFFSETS_KEY, False)),
    )


# ---- seam correction ----------------------------------------------------------


def seams(layout):
    """(x seams, y seams): the canvas columns / rows that start a new chip
    right against another chip's tile -- [256], [256] on a butted quad."""
    chip_map = chip_layout.chip_index_map(layout)

    def along(m):
        differs = (m[:-1] >= 0) & (m[1:] >= 0) & (m[:-1] != m[1:])
        return np.nonzero(differs.any(axis=1))[0] + 1

    return along(chip_map), along(chip_map.T)


def _coord_table(n, seam_list, gap):
    table = np.arange(n, dtype=np.float64)
    for s in seam_list:
        table[s:] += gap
        table[s - 1] += gap / 4
        table[s] -= gap / 4
    return table


def _weight_table(n, seam_list, gap):
    table = np.ones(n, dtype=np.float64)
    for s in seam_list:
        table[s - 1:s + 1] /= 1 + gap / 2
    return table


def _lookup(table_fn, values, seam_list, gap):
    values = np.asarray(values)
    if len(values) == 0 or len(seam_list) == 0 or gap <= 0:
        return None
    lo, hi = int(values.min()), int(values.max())
    if lo < 0:
        return None
    return table_fn(max(hi, int(seam_list[-1])) + 1, seam_list, gap)[values]


def seam_coords(x, y, layout, correction):
    """Integer canvas pixel coordinates -> float coordinates with the
    inter-chip gaps put back, for ToT-weighted centroids."""
    x_seams, y_seams = seams(layout)
    xf = _lookup(_coord_table, x, x_seams, correction.gap_x)
    yf = _lookup(_coord_table, y, y_seams, correction.gap_y)
    return (np.asarray(x, dtype=np.float64) if xf is None else xf,
            np.asarray(y, dtype=np.float64) if yf is None else yf)


def cluster_canvas(layout=None, correction=None):
    """(width, height) px that cluster positions span: the layout's canvas,
    plus one gap per seam while the seam correction is on."""
    if layout is None:
        layout = chip_layout.get_active_layout()
    if correction is None:
        correction = get_settings()
    width, height = float(layout.width), float(layout.height)
    if correction.seam:
        x_seams, y_seams = seams(layout)
        width += correction.gap_x * len(x_seams)
        height += correction.gap_y * len(y_seams)
    return width, height


def cluster_extent(layout=None, correction=None):
    """Side of the square range a cluster position plot should span."""
    return max(cluster_canvas(layout, correction))


def pixel_weights(x, y, layout, correction):
    """Per-hit weight for a raw-hit image: 1 / (1 + gap / 2) on the rows and
    columns facing a seam, 1 elsewhere. None if nothing needs weighting."""
    x_seams, y_seams = seams(layout)
    wx = _lookup(_weight_table, x, x_seams, correction.gap_x)
    wy = _lookup(_weight_table, y, y_seams, correction.gap_y)
    if wx is None:
        return wy
    return wx if wy is None else wx * wy


# ---- chip time offsets ----------------------------------------------------------


def adjacent_pairs(layout):
    """Sorted (a, b) chip pairs, a < b, whose tiles share an edge."""
    chip_map = chip_layout.chip_index_map(layout)
    pairs = set()
    for m in (chip_map, chip_map.T):
        a, b = m[:-1], m[1:]
        touching = (a >= 0) & (b >= 0) & (a != b)
        pairs.update(zip(a[touching].tolist(), b[touching].tolist()))
    return sorted({(min(a, b), max(a, b)) for a, b in pairs})


def straddle_pairs(cluster_id, chip, t, tot, pairs, min_hits=MIN_STRADDLE_HITS,
                   min_clusters=MIN_STRADDLE_CLUSTERS):
    """{(a, b): (median over straddling clusters of mean t on chip a - mean t
    on chip b, number of clusters)} for the chip `pairs` with enough
    clusters. cluster_id is each hit's cluster (-1: none); only hits with
    ToT at or above the clustered hits' median are used."""
    cluster_id = np.asarray(cluster_id)
    tot = np.asarray(tot)
    clustered = cluster_id >= 0
    if not clustered.any():
        return {}
    use = clustered & (tot >= np.median(tot[clustered]))
    c = cluster_id[use]
    ch = np.asarray(chip)[use]
    tt = np.asarray(t, dtype=np.float64)[use]
    n = int(cluster_id.max()) + 1
    # Only clusters with hits on more than one chip matter.
    first_chip = np.full(n, -1, dtype=np.int64)
    first_chip[c] = ch
    mixed = np.zeros(n, dtype=bool)
    mixed[c[ch != first_chip[c]]] = True
    sel = mixed[c]
    c, ch, tt = c[sel], ch[sel], tt[sel]
    if len(c) == 0:
        return {}
    resid = tt - (np.bincount(c, tt, minlength=n) / np.maximum(np.bincount(c, minlength=n), 1))[c]
    count, mean = {}, {}
    for k in sorted({k for pair in pairs for k in pair}):
        on = ch == k
        count[k] = np.bincount(c[on], minlength=n)
        mean[k] = np.bincount(c[on], resid[on], minlength=n) / np.maximum(count[k], 1)
    out = {}
    for a, b in pairs:
        both = (count[a] >= min_hits) & (count[b] >= min_hits)
        if both.sum() >= min_clusters:
            out[(a, b)] = (float(np.median(mean[a][both] - mean[b][both])), int(both.sum()))
    return out


def solve_offsets(measured, chips):
    """{chip: offset ns} by weighted least squares from straddle_pairs
    output, with chips[0] fixed at 0. None unless the measured pairs tie
    every chip to it."""
    chips = list(chips)
    index = {chip: i for i, chip in enumerate(chips)}
    rows, rhs = [], []
    for (a, b), (diff, n) in measured.items():
        row = np.zeros(len(chips))
        row[index[a]], row[index[b]] = 1.0, -1.0
        w = np.sqrt(n)
        rows.append(row * w)
        rhs.append(diff * w)
    if not rows or np.linalg.matrix_rank(np.array(rows)) < len(chips) - 1:
        return None
    anchor = np.zeros(len(chips))
    anchor[0] = 1e3
    solution = np.linalg.lstsq(np.vstack(rows + [anchor]), np.r_[rhs, 0.0], rcond=None)[0]
    return {chip: float(solution[i] - solution[0]) for chip, i in index.items()}


def acquisition_key(path):
    """What identifies a raw file's acquisition: its folder plus its file
    name without the trailing running number (acq_000012.tpx3 -> acq)."""
    path = pathlib.Path(path)
    return str(path.parent / re.sub(r"_\d+$", "", path.stem))


_OFFSETS = {}  # acquisition key -> {chip: offset ns}
_MAX_CACHED = 256
_last = None  # (acquisition key or None, {chip: offset ns}, {(a, b): n clusters})


def last_estimate():
    """The most recent offsets estimate, as (acquisition key or None,
    {chip: ns}, {(a, b): clusters used}), or None if there hasn't been one."""
    return _last


def hit_time_offsets(layout, x, y, t, tot, cluster_id, acquisition=None):
    """Per-hit ns to subtract from pixel hit times `t` (any time base common
    to a cluster's hits), or None if no correction applies: the layout has
    one chip, or the offsets can't be measured from these hits and none are
    known for `acquisition` yet. A successful estimate is remembered for
    `acquisition` (see acquisition_key) and reused from then on."""
    global _last
    if len(layout.chips) < 2 or len(x) == 0:
        return None
    chip_map = chip_layout.chip_index_map(layout)
    x = np.asarray(x)
    y = np.asarray(y)
    inside = (x >= 0) & (x < chip_map.shape[0]) & (y >= 0) & (y < chip_map.shape[1])
    chip = np.full(len(x), -1, dtype=np.int64)
    chip[inside] = chip_map[x[inside], y[inside]]

    offsets = _OFFSETS.get(acquisition) if acquisition is not None else None
    if offsets is None:
        measured = straddle_pairs(np.where(chip >= 0, cluster_id, -1), chip, t, tot, adjacent_pairs(layout))
        offsets = solve_offsets(measured, sorted(p.chip for p in layout.chips))
        if offsets is None:
            return None
        _last = (acquisition, offsets, {pair: n for pair, (_, n) in measured.items()})
        if acquisition is not None:
            if len(_OFFSETS) >= _MAX_CACHED:
                _OFFSETS.pop(next(iter(_OFFSETS)))
            _OFFSETS[acquisition] = offsets

    table = np.zeros(max(offsets) + 2)  # last slot: hits on no chip (-1)
    for k, ns in offsets.items():
        table[k] = ns
    return table[chip]


def describe_last_estimate():
    if _last is None:
        return "No chip time offsets measured yet."
    key, offsets, counts = _last
    name = pathlib.Path(key).name if key else "last file"
    values = ", ".join(f"chip {k}: {ns:+.2f} ns" for k, ns in sorted(offsets.items()))
    pairs = ", ".join(f"{a}-{b}: {n}" for (a, b), n in sorted(counts.items()))
    return f"{name}: {values}\n  straddling clusters per chip pair: {pairs}"
