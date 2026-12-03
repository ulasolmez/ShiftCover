"""Task pre-splitting before shift planning.

Plan Control equivalent: *Task Pre-Splitting* parameters
(``TaskPreSplittingParameters``): for static, single-flight and multi-flight
tasks separately a *min./preferred/max. split* length and *prolongation*;
*evenly distribute split points* with a granularity; *avoid split points in
peaks* with *automatic peak/valley detection* and a *peak sensitivity*
(``optPeakDetectionDll``).

Long tasks (a check-in counter open for 9 hours, a coordinator desk for a
whole day) cannot be done by one person in one shift; splitting them up
front gives the shift optimiser pieces it can cover with normal shifts.
Cut points are placed near the even positions but moved out of peaks —
a hand-over at the busiest moment is what planners avoid.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List

import numpy as np

from .curverules import detect_peaks

INTERVAL = 5


def _cfg(p: dict, kind: str) -> dict:
    c = dict(p.get("default") or {})
    c.update(p.get(kind) or {})
    return c


def presplit(tasks: List[dict], p: dict) -> List[dict]:
    """Split / prolong tasks according to ``p``:

    {"static": {"min": 60, "pref": 240, "max": 480, "prolong": False},
     "single": {...}, "multi": {...},
     "avoid_peaks": True, "sensitivity": 5, "granularity": 15}
    A kind without a config (or max 0) is left untouched.
    """
    gran = max(INTERVAL, int(p.get("granularity", 15) or 15))
    peaks_by_rt: Dict[str, np.ndarray] = {}
    if p.get("avoid_peaks", True):
        from .workload import curve
        by_rt = defaultdict(list)
        for t in tasks:
            by_rt[t["rt"]].append(t)
        for rt, lst in by_rt.items():
            c = curve(lst)
            peaks, _ = detect_peaks(c, int(p.get("sensitivity", 5) or 5))
            mask = np.zeros(len(c), dtype=bool)
            for a, b in peaks:
                mask[a:b] = True
            peaks_by_rt[rt] = mask
    out = []
    for t in tasks:
        cfg = _cfg(p, t.get("kind", "single"))
        mx = int(cfg.get("max") or 0)
        mn = int(cfg.get("min") or 0)
        dur = t["e"] - t["s"]
        if cfg.get("prolong") and mn and dur < mn:
            t = {**t, "e": t["s"] + mn, "prolonged": True}
            dur = mn
        if not mx or dur <= mx:
            out.append(t)
            continue
        pref = int(cfg.get("pref") or mx)
        n = max(math.ceil(dur / mx), round(dur / max(pref, 1)), 1)
        while n > 1 and mn and dur / n < mn:
            n -= 1
        cuts = []
        mask = peaks_by_rt.get(t["rt"])
        for k in range(1, n):
            ideal = t["s"] + dur * k / n
            best = None
            for delta in range(0, int(pref // 2) + gran, gran):
                for c in (ideal - delta, ideal + delta):
                    c = int(round(c / gran) * gran)
                    lo_ok = c - (cuts[-1] if cuts else t["s"]) >= max(mn, gran)
                    hi_ok = t["e"] - c >= max(mn, gran) * (n - k)
                    if not (lo_ok and hi_ok):
                        continue
                    if mx and c - (cuts[-1] if cuts else t["s"]) > mx:
                        continue
                    in_peak = mask is not None and mask[(c // INTERVAL) % len(mask)]
                    if not in_peak:
                        best = c
                        break
                    if best is None:
                        best = c                       # fallback: least-bad position
                if best is not None and not (mask is not None and mask[(best // INTERVAL) % len(mask)]):
                    break
            cuts.append(best if best is not None else int(ideal))
        bounds = [t["s"]] + cuts + [t["e"]]
        for k in range(n):
            out.append({**t, "s": int(bounds[k]), "e": int(bounds[k + 1]), "piece": k + 1,
                        "pieces": n, "label": f"{t.get('label', '')} ({k + 1}/{n})"})
    return out


def default_params() -> dict:
    return {"static": {"min": 60, "pref": 240, "max": 480, "prolong": False},
            "single": {"min": 0, "pref": 0, "max": 0, "prolong": False},
            "multi": {"min": 60, "pref": 240, "max": 360, "prolong": False},
            "avoid_peaks": True, "sensitivity": 5, "granularity": 15}
