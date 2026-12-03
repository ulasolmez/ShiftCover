"""Traffic network, distances and travel times between task locations.

Plan Control equivalent
-----------------------
Base data *Locations and Distances*: *Traffic Network Points*, *Neighbour
Network-point Distances* (metres between adjacent points) and every stand /
location linked to a network point; the resource type's *speed* turns
distances into travel minutes (``PBDistanceMatrix``, ``PBTrafficNetwork``).
Task assignment and post-optimisation (``TravelTimeConstraint`` in
optDemandSmoothing / optShiftPostOpt) then require the gap between two
consecutive tasks of a shift to be at least the travel time.

Shortest paths are computed once (Floyd–Warshall), so the matrix
satisfies the triangle inequality — which is what lets the assignment check
travel pairwise (see :func:`planner.shiftplan.assign_tasks_exact`).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np


def import_network(db, rows, loc_id) -> Optional[dict]:
    pts = {r.get("AutoId"): str(r.get("TRAFFIC NETWORK POINT") or "").strip()
           for r in rows(db, "Traffic Network Points")}
    pts = {k: v for k, v in pts.items() if v}
    if not pts:
        return None
    edges = []
    for r in rows(db, "Neighbour Networkpoint Distances"):
        a, b = pts.get(r.get("From")), pts.get(r.get("To"))
        if a and b and r.get("Distance") is not None:
            edges.append([a, b, float(r["Distance"])])
    stand_point = {}
    for r in rows(db, "Stands"):
        name = str(r.get("NAME") or "").strip()
        p = pts.get(r.get("Traffic Network Point"))
        if name and p:
            stand_point[name] = p
    speeds = {}
    for r in rows(db, "Resource Types"):
        if r.get("ABBREVIATION") and r.get("SPEED"):
            speeds[str(r["ABBREVIATION"]).strip()] = float(r["SPEED"])
    return {"points": sorted(set(pts.values())), "edges": edges, "stand_point": stand_point,
            "speed_kmh": speeds}


def distance_matrix(net: dict):
    """All-pairs shortest distances (metres) → (index, matrix).

    Floyd–Warshall in numpy (a few hundred network points at most)."""
    names = list(net.get("points") or [])
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    dm = np.full((n, n), np.inf)
    np.fill_diagonal(dm, 0.0)
    for a, b, d in net.get("edges") or []:
        if a in idx and b in idx:
            i, j = idx[a], idx[b]
            dm[i, j] = min(dm[i, j], max(0.0, float(d)))
    for k in range(n):
        dm = np.minimum(dm, dm[:, k:k + 1] + dm[k:k + 1, :])
    return idx, dm


class TravelTimes:
    """travel(a, b) in minutes between two task locations (stand or point)."""

    def __init__(self, net: Optional[dict], rt: Optional[str] = None,
                 default_speed_kmh: float = 12.0, fixed_min: float = 0.0):
        self.ok = bool(net and net.get("points"))
        self.fixed = fixed_min
        if not self.ok:
            return
        self.idx, self.dm = distance_matrix(net)
        self.stand_point = net.get("stand_point") or {}
        sp = (net.get("speed_kmh") or {}).get(rt or "", default_speed_kmh) or default_speed_kmh
        self.m_per_min = sp * 1000.0 / 60.0
        self._cache: Dict[tuple, int] = {}

    def point(self, loc: str) -> Optional[int]:
        if not loc:
            return None
        p = self.stand_point.get(loc, loc)
        return self.idx.get(p)

    def __call__(self, a: str, b: str) -> int:
        if not self.ok or not a or not b or a == b:
            return 0
        k = (a, b)
        if k in self._cache:
            return self._cache[k]
        i, j = self.point(a), self.point(b)
        if i is None or j is None or not math.isfinite(self.dm[i, j]):
            v = 0
        else:
            v = int(math.ceil(self.dm[i, j] / self.m_per_min + self.fixed))
        self._cache[k] = v
        return v
