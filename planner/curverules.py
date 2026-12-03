"""Workload-curve rules and peak/valley detection.

Plan Control equivalents
------------------------
* ``WorkloadCurveRulesPC`` grid (curve-based planning): per resource type,
  weekday, month, date range and clock window: *Adjust % incl./excl.
  rounding*, *Adjust offset*, *Min./Max. demand*, *Cut peaks of width [min]*
  and *Smoothing granularity [min]* with operator Average / Minimum /
  Maximum.  :func:`apply_curve_rules` applies them in the same order.
* ``optPeakDetectionDll`` (``PeakDetector::Search``): the curve is Haar
  wavelet transformed, small detail coefficients are dropped
  (``haar_compress`` with a relative error from the *peak sensitivity*
  1..10 → 0.09 … 0.00), the curve is rebuilt and scanned for level
  changes; rising→falling runs are peaks, falling→rising runs valleys.
  :func:`detect_peaks` reproduces that and is used by task pre-splitting
  (*avoid split points in peaks*).

All curves are numpy arrays of 5-minute intervals over the planning week.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

INTERVAL = 5
PER_DAY = 1440 // INTERVAL

# sensitivity 1..10 → max relative reconstruction error (table in the DLL's
# .rdata: 0.10, 0.09 … 0.01, 0.00 indexed by clamp(sensitivity, 1, 10))
_MAX_REL_ERROR = [0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0]


def sensitivity_to_max_rel_error(sensitivity: int) -> float:
    return _MAX_REL_ERROR[min(10, max(1, int(sensitivity)))]


# ── Haar wavelet compression ────────────────────────────────────────────────
def _haar_forward(x: np.ndarray) -> List[np.ndarray]:
    """Full Haar decomposition: [approx, detail_coarsest, …, detail_finest]."""
    a = x.astype(float)
    details = []
    while len(a) > 1:
        even, odd = a[0::2], a[1::2]
        details.append((even - odd) / 2.0)
        a = (even + odd) / 2.0
    return [a] + details[::-1]


def _haar_inverse(coeffs: List[np.ndarray]) -> np.ndarray:
    a = coeffs[0]
    for d in coeffs[1:]:
        out = np.empty(len(a) * 2)
        out[0::2] = a + d
        out[1::2] = a - d
        a = out
    return a


def haar_smooth(curve: Sequence[float], max_rel_error: float) -> np.ndarray:
    """Drop the smallest detail coefficients while the reconstruction error
    stays within ``max_rel_error`` × the curve's L2 norm.

    Mirrors ``haar_compress`` → ``haar_retransform``: the result is a
    piecewise-constant approximation whose steps are the curve's real
    level changes; narrow spikes and noise disappear.
    """
    x = np.asarray(curve, dtype=float)
    n = len(x)
    if n < 2 or max_rel_error <= 0:
        return x.copy()
    m = 1 << (n - 1).bit_length()
    pad = np.concatenate([x, np.full(m - n, x[-1])])
    coeffs = _haar_forward(pad)
    # energy of each detail coefficient (orthonormal weight per level)
    flat = []
    for lvl, d in enumerate(coeffs[1:]):
        w = m / len(d)                          # samples covered per coefficient
        for i, v in enumerate(d):
            flat.append((v * v * w, lvl, i))
    flat.sort()
    budget = (max_rel_error * float(np.linalg.norm(pad))) ** 2
    used = 0.0
    for e, lvl, i in flat:
        if used + e > budget:
            break
        used += e
        coeffs[lvl + 1][i] = 0.0
    return _haar_inverse(coeffs)[:n]


def detect_peaks(curve: Sequence[float], sensitivity: int = 5,
                 min_step: float = 0.1) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Peaks and valleys as (start, end) interval index pairs (end exclusive).

    A peak is a run that the smoothed curve enters by rising and leaves by
    falling; a valley the opposite.  ``sensitivity`` 1 (coarse, only big
    peaks) … 10 (every bump).
    """
    s = haar_smooth(curve, sensitivity_to_max_rel_error(sensitivity))
    n = len(s)
    # level-change points of the smoothed curve
    changes = []                           # (index, rising?)
    for i in range(1, n):
        d = s[i] - s[i - 1]
        if abs(d) > min_step:
            changes.append((i, d > 0))
    peaks, valleys = [], []
    for (i0, up0), (i1, up1) in zip(changes, changes[1:]):
        if up0 and not up1:
            peaks.append((i0, i1))
        elif not up0 and up1:
            valleys.append((i0, i1))
    return peaks, valleys


# ── curve rules ─────────────────────────────────────────────────────────────
def _hm(v, default: int) -> int:
    if v in (None, ""):
        return default
    if isinstance(v, (int, float)):
        return int(v)
    s = str(v).strip()
    if ":" in s:
        h, m = s.split(":")[:2]
        return int(h) * 60 + int(m)
    if s.isdigit() and len(s) in (3, 4):
        return int(s[:-2]) * 60 + int(s[-2:])
    return int(float(s))


def _num(v, default=None):
    try:
        if v in (None, ""):
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _days(v) -> List[int]:
    """'*' / '' → all; '1,2,3' or '135' → Plan Control weekday numbers 1=Mon."""
    s = str(v if v is not None else "*").strip()
    if s in ("", "*"):
        return list(range(7))
    out = []
    for ch in s.replace(",", " ").split():
        if ch.isdigit():
            out += [int(c) - 1 for c in ch] if len(ch) > 1 else [int(ch) - 1]
    return sorted({d for d in out if 0 <= d < 7})


def rule_mask(rule: dict, n: int = 7 * PER_DAY) -> np.ndarray:
    """Boolean mask of the intervals a curve rule applies to."""
    mask = np.zeros(n, dtype=bool)
    a = _hm(rule.get("start"), 0) // INTERVAL
    b = _hm(rule.get("end"), 1440) // INTERVAL
    if b == 0:
        b = PER_DAY
    for d in _days(rule.get("weekdays", "*")):
        base = d * PER_DAY
        if b > a:
            mask[base + a: base + b] = True
        else:                                    # window over midnight
            mask[base + a: base + PER_DAY] = True
            mask[(base + PER_DAY) % n: (base + PER_DAY) % n + b] = True
    return mask[:n]


def cut_peaks(curve: np.ndarray, width_min: int, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Remove plateaus narrower than ``width_min``: every level that is held
    for less than the width is lowered to the higher of its neighbours
    (a morphological opening with a flat structuring element)."""
    w = max(1, int(math.ceil(width_min / INTERVAL)))
    if w <= 1:
        return curve.copy()
    x = np.asarray(curve, dtype=float)
    n = len(x)
    opened = _opening(x, w)                      # circular week
    out = x.copy()
    m = mask if mask is not None else np.ones(n, dtype=bool)
    out[m] = np.minimum(x[m], opened[m])
    return out


def _opening(x: np.ndarray, w: int) -> np.ndarray:
    """Morphological opening with a flat window of w samples on a circular
    array: keeps every level held for at least w samples, removes narrower
    peaks (same as scipy.ndimage.grey_opening(mode='wrap'))."""
    n = len(x)
    idx = np.arange(n)
    # erosion: min over window [k - h, k - h + w)
    h = w // 2
    ero = np.min(np.stack([x[(idx - h + j) % n] for j in range(w)]), axis=0)
    # dilation of the erosion with the reflected window
    return np.max(np.stack([ero[(idx + h - j) % n] for j in range(w)]), axis=0)


def smooth_granularity(curve: np.ndarray, gran_min: int, op: str = "Maximum",
                       mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Replace each block of ``gran_min`` minutes (aligned to midnight) by its
    average / minimum / maximum."""
    g = max(1, int(round(gran_min / INTERVAL)))
    x = np.asarray(curve, dtype=float)
    out = x.copy()
    m = mask if mask is not None else np.ones(len(x), dtype=bool)
    f = {"average": np.mean, "avg": np.mean, "minimum": np.min, "min": np.min}.get(
        str(op).lower(), np.max)
    for i in range(0, len(x), g):
        blk = slice(i, min(len(x), i + g))
        if m[blk].any():
            out[blk] = np.where(m[blk], f(x[blk]), x[blk])
    return out


def apply_curve_rules(curve: Sequence[float], rules: Iterable[dict], rt: Optional[str] = None,
                      qual: Optional[str] = None) -> np.ndarray:
    """Apply the active workload-curve rules of resource type ``rt`` in grid
    order.  Each rule: ``active``, ``rt`` ('*' = all), ``qual`` ('*'),
    ``weekdays``, ``start``/``end``, ``adj_pct_round`` (applied then rounded
    up), ``adj_pct`` (applied, no rounding), ``offset``, ``min_demand``,
    ``max_demand``, ``cut_peaks_min``, ``smooth_min`` + ``smooth_op``.
    """
    x = np.asarray(curve, dtype=float).copy()
    for r in rules or []:
        if str(r.get("active", True)).lower() in ("false", "0", "no", "n"):
            continue
        if rt and str(r.get("rt", "*") or "*") not in ("*", "", rt):
            continue
        if qual and str(r.get("qual", "*") or "*") not in ("*", "", qual):
            continue
        m = rule_mask(r, len(x))
        if not m.any():
            continue
        w = _num(r.get("cut_peaks_min"))
        if w:
            x = cut_peaks(x, int(w), m)
        g = _num(r.get("smooth_min"))
        if g:
            x = smooth_granularity(x, int(g), r.get("smooth_op", "Maximum"), m)
        p = _num(r.get("adj_pct_round"))
        if p:
            x[m] = np.ceil(x[m] * (1 + p / 100.0) - 1e-9)
        p = _num(r.get("adj_pct"))
        if p:
            x[m] = x[m] * (1 + p / 100.0)
        o = _num(r.get("offset"))
        if o:
            x[m] = np.where(x[m] > 0, x[m] + o, x[m])
        lo = _num(r.get("min_demand"))
        if lo is not None:
            x[m] = np.maximum(x[m], lo)
        hi = _num(r.get("max_demand"))
        if hi is not None and hi > 0:
            x[m] = np.minimum(x[m], hi)
    return np.maximum(0, np.ceil(x - 1e-9))


def default_curve_rules() -> List[dict]:
    return [{"id": 1, "active": False, "desc": "Example: cut 15-min spikes", "rt": "*",
             "qual": "*", "weekdays": "*", "start": "00:00", "end": "24:00",
             "adj_pct_round": "", "adj_pct": "", "offset": "", "min_demand": "",
             "max_demand": "", "cut_peaks_min": 15, "smooth_min": "", "smooth_op": "Maximum"}]
