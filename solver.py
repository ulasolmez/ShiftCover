"""
ShiftCover – Weekly Shift-Covering Optimiser (OR-Tools CP-SAT)
==============================================================
Supports 1-5 occupation curves with SHARED shift structures.

Two-phase solver
  Phase 1 – Multi-curve Set Covering via CP-SAT.
             Shift activation (z[s]) is shared across occupations so every
             occupation's workers enter/exit at the same boundaries
             (same shuttle schedule).
  Phase 2 – Per-occupation greedy worker assignment respecting weekly-hour
             windows and minimum-rest constraints.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import io as _io
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

# ── Constants ────────────────────────────────────────────────────────────────
INTERVALS_PER_HOUR = 12          # 60 / 5
INTERVALS_PER_DAY  = 288         # 24 * 12
TOTAL_INTERVALS    = 2016        # 7 * 288
DAY_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]
DAY_ABBR = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]
OCC_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
              "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


# ── Data classes ─────────────────────────────────────────────────────────────
@dataclass
class CandidateShift:
    idx: int
    day: int                     # 0-6
    start_interval: int          # 0-287 within the day
    duration_intervals: int      # e.g. 36-144

    @property
    def duration_hours(self) -> float:
        return self.duration_intervals / INTERVALS_PER_HOUR

    @property
    def global_start(self) -> int:
        return self.day * INTERVALS_PER_DAY + self.start_interval

    @property
    def global_end(self) -> int:
        return self.global_start + self.duration_intervals

    @property
    def start_time_str(self) -> str:
        h, m = divmod(self.start_interval * 5, 60)
        return f"{h:02d}:{m:02d}"

    @property
    def end_time_str(self) -> str:
        total_min = (self.start_interval + self.duration_intervals) * 5
        h, m = divmod(total_min, 60)
        if h >= 24:
            h -= 24
        return f"{h:02d}:{m:02d}"

    @property
    def shift_code(self) -> str:
        sh, sm = divmod(self.start_interval * 5, 60)
        total_end = (self.start_interval + self.duration_intervals) * 5
        eh, em = divmod(total_end, 60)
        if eh >= 24:
            eh -= 24
        return f"{sh:02d}{sm:02d}-{eh:02d}{em:02d}"

    def covers(self, global_interval: int) -> bool:
        if self.global_end <= TOTAL_INTERVALS:
            return self.global_start <= global_interval < self.global_end
        # Wrapping shift (Sunday → Monday)
        return (global_interval >= self.global_start or
                global_interval < self.global_end - TOTAL_INTERVALS)


@dataclass
class SolverParams:
    min_shift_hours: float        = 3.0
    max_shift_hours: float        = 12.0
    shift_start_granularity_min: int = 30
    shift_duration_step_min: int  = 30
    # Not used by the shift plan (person-level rules; the roster step that
    # used them was removed). Kept so existing scripts/tests still construct.
    min_weekly_hours: float       = 40.0
    max_weekly_hours: float       = 50.0
    min_rest_hours: float         = 12.0
    max_unique_shifts: int        = 0          # 0 = unlimited
    transition_penalty: int       = 50
    solver_time_limit_sec: int    = 120
    # Per-day limits on distinct entry/exit times (0 = unlimited)
    # Each is a list of 7 ints (Mon–Sun). If None → no constraint.
    max_entries_per_day: Optional[List[int]] = None
    max_exits_per_day: Optional[List[int]] = None
    # Per-day max workers entering shifts (0 = unlimited). List of 7 ints.
    # Counts total workers whose shift STARTS on that day (entry-based, not simultaneous).
    max_headcount_per_day: Optional[List[int]] = None
    # Per-day min workers entering shifts combined across ALL occupations (0 = no minimum). List of 7 ints.
    min_headcount_per_day: Optional[List[int]] = None
    # Per-occupation per-day max workers entering shifts.
    # List of length n_occ; each element is a list of 7 ints (0 = unlimited) or None.
    occ_max_headcount_per_day: Optional[List[Optional[List[int]]]] = None
    # Per-occupation per-day min workers entering shifts.
    # List of length n_occ; each element is a list of 7 ints (0 = no minimum) or None.
    occ_min_headcount_per_day: Optional[List[Optional[List[int]]]] = None
    # Per-occupation per-shift-code per-day max/min workers.
    # List of length n_occ; each element is None or a dict:
    #   {"HHMM-HHMM": [max_mon, ..., max_sun]}  or
    #   {"HHMM-HHMM": {"max": [7 ints], "min": [7 ints]}}  or None.
    # 0 = unlimited/no minimum.  Only codes present are constrained.
    occ_headcount_per_shift_code: Optional[List[Optional[Dict]]] = None
    # Exclude shifts that fall entirely within the 20:00–06:00 window
    exclude_night_shifts: bool = False
    # Circular week: Sunday shifts can wrap into Monday
    circular_week: bool = False
    # Force include/exclude specific shift codes (e.g. ["0630-1430"])
    force_include_shifts: Optional[List[str]] = None
    force_exclude_shifts: Optional[List[str]] = None
    # Allowed start/end minutes-of-day (e.g. [0, 60, 120, ...] for every hour).
    # Shifts are only generated when BOTH start and end fall in this set.
    # None = all times allowed.
    allowed_slot_minutes: Optional[List[int]] = None
    # ── Operational buffers (minutes, 0 = off) ───────────────────────────
    # prep_lead_min:   workers must be ON SHIFT this long before workload
    #                  rises (briefing, equipment pickup, walking to stand).
    #                  E.g. operation starts 08:30, lead 30 → shift starts 08:00.
    # exit_lag_min:    workers stay this long after workload drops
    #                  (close-out, equipment return).  Op ends 17:00 → 17:30.
    # handover_overlap_min: an outgoing worker and their replacement overlap
    #                  this long while the operation continues.  A newcomer
    #                  only counts toward coverage after this overlap, so a
    #                  leaver at 14:00 is replaced by someone starting ≤13:30.
    # Effective entry lead before a workload rise is max(prep, handover).
    prep_lead_min: int = 0
    exit_lag_min: int = 0
    handover_overlap_min: int = 0
    # ── Planner integration (all optional) ───────────────────────────────
    # Fixed shift-type catalogue: list of (start_minute_of_day, duration_min).
    # When set, only these shifts are candidates (on every day) instead of
    # the generated start/length grid.
    candidate_shift_types: Optional[List[Tuple[int, int]]] = None
    # (start interval, duration intervals) -> weekdays 0..6 (Mon..Sun) the type may start on
    candidate_shift_days: Optional[Dict[Tuple[int, int], set]] = None
    # Extra objective cost per 5-min interval of the day (len 288), e.g. the
    # Plan Control "penalties per hour"; and a fixed cost per shift.
    # Costs are in the objective's unit (one 5-min worker interval = 1).
    interval_cost: Optional[List[float]] = None
    fixed_shift_cost: float = 0.0
    # Shift-class rules: list of {"codes": [...], "max": [7], "min": [7]}
    # limiting how many shifts of the class START per day (0 = no limit).
    class_limits: Optional[List[Dict]] = None
    # Task windows per occupation: list (len n_occ) of lists of
    # (start_interval, end_interval, count) in global 5-min intervals.
    # Each window needs at least ``count`` workers whose shift spans the
    # WHOLE window (a task is done by one person start to finish).  This is
    # what makes a curve plan assignable task by task.
    task_windows: Optional[List[Optional[List[Tuple[int, int, int]]]]] = None
    # Breaks per shift type for the task-window check: {(start_interval,
    # duration_intervals): (after_start, before_end, break_len)} in intervals.
    # A shift only counts for a task window if its break can be placed
    # entirely before or after the window.
    shift_breaks: Optional[Dict[Tuple[int, int], Tuple[int, int, int]]] = None
    # Place breaks inside the optimisation (break-variable model): every
    # worker on a shift with a break rule takes it at a start time on a
    # ``break_step_min`` grid inside the window; coverage excludes workers on
    # break.  Needs ``shift_breaks``.
    model_breaks: bool = False
    break_step_min: int = 15
    # Raw task spans per occupation [(start_interval, end_interval), ...].
    # Adds, for every interval t, a Hall-type constraint: the tasks active at
    # t need that many workers whose shifts can do at least one of them from
    # start to finish (and who are not on break at t).
    task_spans: Optional[List[Optional[List[Tuple[int, int]]]]] = None
    # Warm start: per occupation {(day, start_interval, duration_intervals): count}
    hint: Optional[List[Optional[Dict[Tuple[int, int, int], int]]]] = None
    # Plan Control shift restrictions / head-count rules (see
    # planner.restrictions).  Each spec: codes (None = all), days, multi_days,
    # window (min_from, min_to) + mode starts|ends|overlaps, point (minute),
    # unit count|minutes|paid_minutes|break_count|start_times|end_times|types,
    # min, max, min_pct, max_pct, min_avg_len, max_avg_len (minutes), cost
    # (0 = hard rule, else penalty per unit of violation in hours-equivalent).
    restrictions: Optional[List[Dict]] = None
    # Planning stability (Plan Control *Planning by Analogy* / previous plan):
    # {(day, start_interval, duration_intervals): count} of a reference plan;
    # every shift of the new plan that repeats one of them earns
    # ``previous_bonus`` objective units (one 5-min worker interval = 1).
    previous_counts: Optional[Dict[Tuple[int, int, int], int]] = None
    previous_bonus: float = 0.0


# ── Operational buffer helpers ───────────────────────────────────────────────
def _min_to_intervals(minutes: int) -> int:
    return max(0, int(round(minutes / 5)))


def productive_offset_intervals(params: SolverParams) -> int:
    """Intervals at the start of each shift that do NOT count as coverage.

    This is the handover overlap: a newcomer must overlap the person they
    relieve before taking over, so they are only "productive" after it.
    """
    off = _min_to_intervals(params.handover_overlap_min)
    min_dur = int(params.min_shift_hours * INTERVALS_PER_HOUR)
    return min(off, max(0, min_dur - 1))


def required_curve(demand: np.ndarray, params: SolverParams) -> np.ndarray:
    """Demand dilated by the prep lead and exit lag.

    required[t] = max(demand[t - exit_lag .. t + extra_lead]) where
    extra_lead = prep_lead - handover_overlap (the handover offset already
    supplies that much lead, because a shift's first ``handover`` minutes
    do not count as coverage).

    The result is the number of *productive* workers needed at each interval.
    """
    lead = max(0, _min_to_intervals(params.prep_lead_min)
               - productive_offset_intervals(params))
    lag = _min_to_intervals(params.exit_lag_min)
    d = np.asarray(demand)
    if lead == 0 and lag == 0:
        return d.copy()
    n = len(d)
    out = d.copy()
    for k in range(1, lead + 1):          # look ahead → be there early
        if params.circular_week:
            out = np.maximum(out, np.roll(d, -k))
        else:
            shifted = np.zeros_like(d)
            shifted[:n - k] = d[k:]
            out = np.maximum(out, shifted)
    for k in range(1, lag + 1):           # look back → stay late
        if params.circular_week:
            out = np.maximum(out, np.roll(d, k))
        else:
            shifted = np.zeros_like(d)
            shifted[k:] = d[:n - k]
            out = np.maximum(out, shifted)
    return out


def _productive_range(s: "CandidateShift", offset: int, circular: bool) -> range:
    """Global interval range in which shift ``s`` counts toward coverage."""
    start = s.global_start
    # Non-circular week: a shift starting Monday 00:00 is assumed to have
    # done its handover before the planning horizon.
    if not (start == 0 and not circular):
        start += offset
    return range(start, s.global_end)


@dataclass
class PhaseOneResult:
    shifts: List[CandidateShift]
    counts: List[int]
    total_worker_intervals: int
    coverage: np.ndarray
    status: str
    elapsed_sec: float
    # Planned breaks when params.model_breaks is on:
    # {shift idx: [(global break start interval, break length, workers)]}
    breaks: Optional[Dict[int, List[Tuple[int, int, int]]]] = None


def daily_entry_headcount(p1: PhaseOneResult) -> List[int]:
    """Workers entering per day = sum of shift counts whose start day == d."""
    daily = [0] * 7
    for s, cnt in zip(p1.shifts, p1.counts):
        daily[s.day] += cnt
    return daily


def peak_daily_simultaneous(p1: PhaseOneResult) -> List[int]:
    """Peak simultaneous workers per day from the coverage array."""
    peaks = []
    for day in range(7):
        s = day * INTERVALS_PER_DAY
        e = s + INTERVALS_PER_DAY
        peaks.append(int(p1.coverage[s:e].max()))
    return peaks


def max_headcount(p1: PhaseOneResult) -> int:
    """Max daily entry headcount across the week (sum of workers starting shift each day)."""
    if p1.counts:  # non-empty result
        entries = daily_entry_headcount(p1)
        return max(entries) if entries else 0
    return 0


@dataclass
class OccupationResult:
    name: str
    demand: np.ndarray
    phase1: PhaseOneResult


@dataclass
class MultiCurveResult:
    occupations: List[OccupationResult]
    combined_phase1: PhaseOneResult
    combined_demand: np.ndarray
    params: SolverParams
    # Demand after prep-lead / exit-lag dilation (productive staff needed).
    # None when no buffers are configured.
    combined_required: Optional[np.ndarray] = None


# backward-compat alias
FullResult = MultiCurveResult


# ── Night / break helpers ────────────────────────────────────────────────────
_NIGHT_START = 240   # 20:00  (within-day interval)
_NIGHT_END   = 72    # 06:00  (within-day interval)


def night_overlap_intervals(start: int, end: int) -> int:
    """Return how many 5-min intervals of [start, end) overlap 20:00-06:00.

    ``start`` is a within-day interval [0, 288); ``end`` = start + duration,
    may exceed 288 for overnight shifts.
    """
    total = 0
    # Split into current-day [start, min(end,288)) and next-day [0, end-288)
    ranges = [(start, min(end, INTERVALS_PER_DAY))]
    if end > INTERVALS_PER_DAY:
        ranges.append((0, end - INTERVALS_PER_DAY))
    for a, b in ranges:
        # Night windows: morning [0, 72) and evening [240, 288)
        total += max(0, min(b, _NIGHT_END) - max(a, 0))
        total += max(0, min(b, INTERVALS_PER_DAY) - max(a, _NIGHT_START))
    return total


def night_overlap_hours(start: int, end: int) -> float:
    return night_overlap_intervals(start, end) / INTERVALS_PER_HOUR


def break_hours(duration_hours: float) -> float:
    """Mandatory break: 30 min for 4-7.5 h shifts, 1 h for ≥8 h shifts."""
    if duration_hours >= 8.0:
        return 1.0
    if duration_hours >= 4.0:
        return 0.5
    return 0.0


def effective_hours(duration_hours: float) -> float:
    return duration_hours - break_hours(duration_hours)


def is_night_shift(start: int, dur: int) -> bool:
    """True when duration > 8.5 h AND night overlap >= half the shift duration."""
    dur_h = dur / INTERVALS_PER_HOUR
    if dur_h <= 8.5:
        return False
    night_h = night_overlap_hours(start, start + dur)
    return night_h >= dur_h / 2.0


# ── Candidate-shift generation ───────────────────────────────────────────────
def _shift_code_from(start: int, dur: int) -> str:
    """Compute HHMM-HHMM code from start interval and duration intervals."""
    sh, sm = divmod(start * 5, 60)
    total_end = (start + dur) * 5
    eh, em = divmod(total_end, 60)
    if eh >= 24:
        eh -= 24
    return f"{sh:02d}{sm:02d}-{eh:02d}{em:02d}"


def list_possible_shift_codes(params: SolverParams) -> List[str]:
    """Return sorted list of unique HHMM-HHMM shift codes for given params."""
    start_step = max(1, params.shift_start_granularity_min // 5)
    dur_step   = max(1, params.shift_duration_step_min // 5)
    min_dur    = int(params.min_shift_hours * INTERVALS_PER_HOUR)
    max_dur    = int(params.max_shift_hours * INTERVALS_PER_HOUR)
    _allowed_mins = set(params.allowed_slot_minutes) if params.allowed_slot_minutes is not None else None
    codes: set = set()
    for start in range(0, INTERVALS_PER_DAY, start_step):
        for dur in range(min_dur, max_dur + 1, dur_step):
            if params.exclude_night_shifts and is_night_shift(start, dur):
                continue
            if _allowed_mins is not None:
                if (start * 5) % 1440 not in _allowed_mins:
                    continue
                if ((start + dur) * 5) % 1440 not in _allowed_mins:
                    continue
            codes.add(_shift_code_from(start, dur))
    return sorted(codes)


def generate_candidate_shifts(params: SolverParams) -> List[CandidateShift]:
    start_step = max(1, params.shift_start_granularity_min // 5)
    dur_step   = max(1, params.shift_duration_step_min // 5)
    min_dur    = int(params.min_shift_hours * INTERVALS_PER_HOUR)
    max_dur    = int(params.max_shift_hours * INTERVALS_PER_HOUR)

    _excl_set = set(params.force_exclude_shifts) if params.force_exclude_shifts else set()
    _allowed_mins = set(params.allowed_slot_minutes) if params.allowed_slot_minutes is not None else None

    shifts: List[CandidateShift] = []
    idx = 0
    if params.candidate_shift_types:
        pairs = sorted({(int(st) // 5 % INTERVALS_PER_DAY, max(1, int(du) // 5))
                        for st, du in params.candidate_shift_types})
    else:
        pairs = [(start, dur)
                 for start in range(0, INTERVALS_PER_DAY, start_step)
                 for dur in range(min_dur, max_dur + 1, dur_step)]
    for day in range(7):
        for start, dur in pairs:
            end_interval = start + dur
            is_overnight = end_interval > INTERVALS_PER_DAY
            is_sun_wrap = (day == 6 and is_overnight)

            if is_sun_wrap and not params.circular_week:
                continue
            if is_overnight and not is_sun_wrap:
                if day >= 6:
                    continue  # Sunday without circular

            if params.exclude_night_shifts and is_night_shift(start, dur):
                continue

            if params.candidate_shift_days:
                allowed_days = params.candidate_shift_days.get((start, dur))
                if allowed_days is not None and day not in allowed_days:
                    continue

            if (params.force_exclude_shifts
                    and _shift_code_from(start, dur)
                    in _excl_set):
                continue

            if _allowed_mins is not None:
                if (start * 5) % 1440 not in _allowed_mins:
                    continue
                if ((start + dur) * 5) % 1440 not in _allowed_mins:
                    continue

            shifts.append(CandidateShift(idx, day, start, dur))
            idx += 1
    return shifts


def build_coverage_map(
    shifts: List[CandidateShift],
    productive_offset: int = 0,
    circular: bool = False,
) -> Dict[int, List[int]]:
    """Map interval → shifts that count as (productive) coverage there.

    With ``productive_offset`` > 0 the first N intervals of each shift are
    handover/prep time and are excluded.
    """
    cov: Dict[int, List[int]] = {t: [] for t in range(TOTAL_INTERVALS)}
    for s in shifts:
        for t in _productive_range(s, productive_offset, circular):
            cov[t % TOTAL_INTERVALS].append(s.idx)
    return cov


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1 – Multi-Curve Model Builder
# ══════════════════════════════════════════════════════════════════════════════

def _build_multi_curve_model(
    demands: List[np.ndarray],
    params: SolverParams,
    cov: Dict[int, List[int]],
    shifts: List[CandidateShift],
    n_occ: int,
    day_shift_idxs: Dict[int, List[int]],
    callback=None,
) -> Tuple[cp_model.CpModel, Dict[int, Dict[int, object]], Dict[int, object]]:
    """
    Build the CP-SAT model with all Phase 1 constraints.

    Returns:
        model: The configured CpModel.
        x:      x[occ][s_idx] = integer variable for workers of occupation occ
                assigned to shift s.
        z:      z[s_idx] = boolean activation variable (shared across occupations).
    """
    model = cp_model.CpModel()

    # Per-occupation decision vars: x[occ][s] = workers of that occ on shift s
    x: Dict[int, Dict[int, object]] = {}
    for occ in range(n_occ):
        x[occ] = {}
        peak_d = int(demands[occ].max()) if demands[occ].max() > 0 else 1
        bound = peak_d
        # respect per-occ min/max headcount limits when setting variable domain
        if params.occ_max_headcount_per_day and params.occ_max_headcount_per_day[occ]:
            vals = [v for v in params.occ_max_headcount_per_day[occ] if v > 0]
            if vals:
                bound = max(bound, max(vals))
        if params.occ_min_headcount_per_day and params.occ_min_headcount_per_day[occ]:
            vals = [v for v in params.occ_min_headcount_per_day[occ] if v > 0]
            if vals:
                bound = max(bound, max(vals))
        # Combined daily minimum may have to be met by a single shift
        if params.min_headcount_per_day:
            bound = max(bound, max(params.min_headcount_per_day))
        # Shift-code minimums apply to one (day, code) variable directly
        if (params.occ_headcount_per_shift_code
                and params.occ_headcount_per_shift_code[occ]):
            for spec in params.occ_headcount_per_shift_code[occ].values():
                if isinstance(spec, dict) and spec.get("min"):
                    bound = max(bound, max(spec["min"]))
        for s in shifts:
            x[occ][s.idx] = model.new_int_var(0, bound, f"x_{occ}_{s.idx}")

    # Shared activation vars:  z[s] = 1  iff  any occupation uses shift s
    z: Dict[int, object] = {}
    for s in shifts:
        z[s.idx] = model.new_bool_var(f"z_{s.idx}")
        total_on = sum(x[occ][s.idx] for occ in range(n_occ))
        model.add(total_on >= 1).only_enforce_if(z[s.idx])
        model.add(total_on == 0).only_enforce_if(z[s.idx].negated())

    # Enforce: x[occ][s] > 0 only if z[s] = 1
    for occ in range(n_occ):
        for s in shifts:
            model.add(x[occ][s.idx] == 0).only_enforce_if(z[s.idx].negated())

    # ── Warm start ────────────────────────────────────────────────────────
    if params.hint:
        for occ in range(n_occ):
            hd = params.hint[occ] if occ < len(params.hint) else None
            if hd is None:
                continue
            for s in shifts:
                v = int(hd.get((s.day, s.start_interval, s.duration_intervals), 0))
                model.add_hint(x[occ][s.idx], v)
        for s in shifts:
            on = any((params.hint[o] or {}).get((s.day, s.start_interval, s.duration_intervals), 0) > 0
                     for o in range(min(n_occ, len(params.hint))))
            model.add_hint(z[s.idx], 1 if on else 0)
        if callback:
            callback("Warm start from previous solution")

    # ── Break variables (worker counts per break start) ───────────────────
    brk_vars: Dict[int, Dict[int, List[Tuple[int, int, object]]]] = {}
    brk_cov: Dict[int, Dict[int, List[object]]] = {}
    if params.model_breaks and params.shift_breaks:
        step = max(1, int(params.break_step_min) // 5)
        n_b = 0
        for occ in range(n_occ):
            brk_vars[occ] = {}
            brk_cov[occ] = defaultdict(list)
            for s in shifts:
                spec = params.shift_breaks.get((s.start_interval, s.duration_intervals))
                if not spec:
                    continue
                after, before, blen = spec
                lo = s.global_start + after
                hi = s.global_end - before - blen
                if hi < lo:
                    continue
                pos = list(range(lo, hi + 1, step))
                lst = []
                for g in pos:
                    y = model.new_int_var(0, 1000, f"b_{occ}_{s.idx}_{g}")
                    lst.append((g, blen, y))
                    for t in range(g, g + blen):
                        brk_cov[occ][t % TOTAL_INTERVALS].append(y)
                model.add(sum(v for _, _, v in lst) == x[occ][s.idx])
                brk_vars[occ][s.idx] = lst
                n_b += len(lst)
        if callback:
            callback(f"Break placement variables: {n_b}")
    model._brk_vars = brk_vars

    # ── Force-include shift codes ─────────────────────────────────────────
    if params.force_include_shifts:
        incl_set = set(params.force_include_shifts)
        code_to_idxs: Dict[str, List[int]] = {}
        for s in shifts:
            if s.shift_code in incl_set:
                code_to_idxs.setdefault(s.shift_code, []).append(s.idx)
        for code, idxs in code_to_idxs.items():
            model.add(sum(z[i] for i in idxs) >= 1)
        if callback:
            callback(f"Force-include {len(code_to_idxs)} shift code(s)")

    # ── Max unique shifts (distinct shift CODES across the week) ──────────
    # A code such as 0800-1600 used on all 7 days counts once, matching the
    # "Shift types" table and the ERP Shifttype export.
    if params.max_unique_shifts > 0:
        code_idxs: Dict[str, List[int]] = defaultdict(list)
        for s in shifts:
            code_idxs[s.shift_code].append(s.idx)
        u_vars = []
        for code, idxs in code_idxs.items():
            u = model.new_bool_var(f"code_{code}")
            for i in idxs:
                model.add_implication(z[i], u)
            u_vars.append(u)
        model.add(sum(u_vars) <= params.max_unique_shifts)
        if callback:
            callback(f"Max unique shift codes ≤ {params.max_unique_shifts}")

    # ── Per-day max distinct entry times ──────────────────────────────────
    if params.max_entries_per_day:
        day_starts: Dict[int, set] = {d: set() for d in range(7)}
        for s in shifts:
            day_starts[s.day].add(s.start_interval)
        for day in range(7):
            limit = params.max_entries_per_day[day]
            if limit <= 0:
                continue
            starts = sorted(day_starts[day])
            if len(starts) <= limit:
                continue
            e_vars = []
            for si in starts:
                e = model.new_bool_var(f"entry_d{day}_s{si}")
                matching = [s.idx for s in shifts
                            if s.day == day and s.start_interval == si]
                model.add(sum(z[idx] for idx in matching) >= 1).only_enforce_if(e)
                model.add(sum(z[idx] for idx in matching) == 0).only_enforce_if(e.negated())
                e_vars.append(e)
            model.add(sum(e_vars) <= limit)
        if callback:
            callback(f"Max entries/day: {params.max_entries_per_day}")

    # ── Per-day max distinct exit times ───────────────────────────────────
    if params.max_exits_per_day:
        # Group exits by the day the worker actually LEAVES (the day of the
        # last worked interval) and the clock time of the exit.  A Mon
        # 20:00–06:00 shift is a Tuesday 06:00 exit, so it shares that exit
        # time with Tuesday's other 06:00 exits.  A 16:00–24:00 shift stays a
        # 24:00 exit on its own day.  Sunday-wrap exits land on Monday.
        def _exit_key(s):
            last = (s.global_end - 1) % TOTAL_INTERVALS
            ed = last // INTERVALS_PER_DAY
            return ed, last % INTERVALS_PER_DAY + 1
        day_ends: Dict[int, Dict[int, List[int]]] = {d: defaultdict(list) for d in range(7)}
        for s in shifts:
            ed, ei = _exit_key(s)
            day_ends[ed][ei].append(s.idx)
        for day in range(7):
            limit = params.max_exits_per_day[day]
            if limit <= 0:
                continue
            ends = sorted(day_ends[day])
            if len(ends) <= limit:
                continue
            x_vars = []
            for ei in ends:
                ev = model.new_bool_var(f"exit_d{day}_e{ei}")
                matching = day_ends[day][ei]
                model.add(sum(z[idx] for idx in matching) >= 1).only_enforce_if(ev)
                model.add(sum(z[idx] for idx in matching) == 0).only_enforce_if(ev.negated())
                x_vars.append(ev)
            model.add(sum(x_vars) <= limit)
        if callback:
            callback(f"Max exits/day: {params.max_exits_per_day}")

    # ── Per-occupation daily headcount limits (entry-based) ───────────────
    if params.occ_max_headcount_per_day:
        for occ in range(n_occ):
            occ_limits = params.occ_max_headcount_per_day[occ]
            if occ_limits is None:
                continue
            for day in range(7):
                limit = occ_limits[day]
                if limit <= 0:
                    continue
                idxs = day_shift_idxs[day]
                if not idxs:
                    continue
                model.add(
                    sum(x[occ][si] for si in idxs) <= limit
                )
        if callback:
            callback(f"Per-occ headcount limits set for {sum(1 for l in params.occ_max_headcount_per_day if l is not None)} occupation(s)")

    # ── Per-occupation daily minimum headcount (entry-based) ─────────────
    if params.occ_min_headcount_per_day:
        for occ in range(n_occ):
            occ_mins = params.occ_min_headcount_per_day[occ]
            if occ_mins is None:
                continue
            for day in range(7):
                min_limit = occ_mins[day]
                if min_limit <= 0:
                    continue
                idxs = day_shift_idxs[day]
                if not idxs:
                    continue
                model.add(
                    sum(x[occ][si] for si in idxs) >= min_limit
                )
        if callback:
            callback(f"Per-occ min headcount set for {sum(1 for l in params.occ_min_headcount_per_day if l is not None)} occupation(s)")

    # ── Per-occupation per-shift-code headcount limits ───────────────────
    if params.occ_headcount_per_shift_code:
        for occ in range(n_occ):
            sc_limits = params.occ_headcount_per_shift_code[occ]
            if sc_limits is None:
                continue
            for code, spec in sc_limits.items():
                # spec can be: list[7] (max only) or dict {"max": [...], "min": [...]}
                if isinstance(spec, list):
                    max_limits = spec
                    min_limits = None
                else:
                    max_limits = spec.get("max")
                    min_limits = spec.get("min")
                # Collect matching shift indices per day
                per_day: Dict[int, List[int]] = {d: [] for d in range(7)}
                for s in shifts:
                    if s.shift_code == code:
                        per_day[s.day].append(s.idx)
                for day in range(7):
                    idxs = per_day[day]
                    if not idxs:
                        continue
                    if max_limits:
                        limit = max_limits[day]
                        if limit > 0:
                            model.add(sum(x[occ][si] for si in idxs) <= limit)
                    if min_limits:
                        min_req = min_limits[day]
                        if min_req > 0:
                            model.add(sum(x[occ][si] for si in idxs) >= min_req)
        if callback:
            n_constrained = sum(1 for sc in params.occ_headcount_per_shift_code if sc is not None)
            callback(f"Shift-code headcount limits set for {n_constrained} occupation(s)")

    # ── Per-day max headcount (combined, entry-based) ────────────────────
    if params.max_headcount_per_day:
        for day in range(7):
            limit = params.max_headcount_per_day[day]
            if limit <= 0:
                continue
            idxs = day_shift_idxs[day]
            if not idxs:
                continue
            total_terms = []
            for occ in range(n_occ):
                total_terms.extend(x[occ][si] for si in idxs)
            model.add(sum(total_terms) <= limit)
        if callback:
            callback(f"Max headcount/day: {params.max_headcount_per_day}")

    # ── Per-day min headcount (combined, entry-based) ────────────────────
    if params.min_headcount_per_day:
        for day in range(7):
            min_limit = params.min_headcount_per_day[day]
            if min_limit <= 0:
                continue
            idxs = day_shift_idxs[day]
            if not idxs:
                continue
            total_terms = []
            for occ in range(n_occ):
                total_terms.extend(x[occ][si] for si in idxs)
            model.add(sum(total_terms) >= min_limit)
        if callback:
            callback(f"Min headcount/day: {params.min_headcount_per_day}")

    # ── Shift-class rules (starts per day of a set of shift codes) ───────
    if params.class_limits:
        for k, rule in enumerate(params.class_limits):
            codes = set(rule.get("codes") or [])
            for day in range(7):
                idxs = [i for i in day_shift_idxs[day] if shifts[i].shift_code in codes]
                if not idxs:
                    continue
                terms = [x[occ][i] for occ in range(n_occ) for i in idxs]
                mx = (rule.get("max") or [0] * 7)[day]
                mn = (rule.get("min") or [0] * 7)[day]
                if mx and mx > 0:
                    model.add(sum(terms) <= int(mx))
                if mn and mn > 0:
                    model.add(sum(terms) >= int(mn))
        if callback:
            callback(f"Shift-class rules: {len(params.class_limits)}")

    # ── Plan Control shift restrictions / head-count rules ───────────────
    soft_terms = []
    if params.restrictions:
        n_r = _add_restrictions(model, params, shifts, x, z, n_occ, day_shift_idxs, soft_terms)
        if callback:
            callback(f"Shift restrictions: {n_r} constraint(s)")

    # ── Task-window constraints (one person per task, start to finish) ────
    if params.task_windows:
        off = productive_offset_intervals(params)
        spans = []
        sb = params.shift_breaks or {}
        brk_of = {}
        for s in shifts:
            a = s.global_start + (0 if (s.global_start == 0 and not params.circular_week) else off)
            spans.append((a, s.global_end, s.idx))
            b = sb.get((s.start_interval, s.duration_intervals))
            if b:
                after, before, blen = b
                brk_of[s.idx] = (s.global_start + after, s.global_end - before - blen, blen)
        spans.sort()
        starts_sorted = [a for a, _, _ in spans]
        import bisect as _bisect
        n_win = 0
        for occ in range(n_occ):
            wins = params.task_windows[occ] if occ < len(params.task_windows) else None
            if not wins:
                continue
            for (wa, wb, cnt) in wins:
                if cnt <= 0:
                    continue
                cover = []
                for shift_w in ((wa, wb), (wa + TOTAL_INTERVALS, wb + TOTAL_INTERVALS)):
                    a, b = shift_w
                    hi = _bisect.bisect_right(starts_sorted, a)
                    for sa, se, idx in spans[:hi]:
                        if se < b:
                            continue
                        bv = brk_vars.get(occ, {}).get(idx)
                        if bv is not None:
                            # only workers whose break lies outside the window
                            cover.extend(v for g, bl, v in bv if g + bl <= a or g >= b)
                            continue
                        bw = brk_of.get(idx)
                        if bw:
                            lo, bh, blen = bw
                            if not (lo + blen <= a or bh >= b):
                                continue       # break would fall inside the task
                        cover.append(x[occ][idx])
                if cover:
                    uniq = list({id(v): v for v in cover}.values())
                    model.add(sum(uniq) >= int(cnt))
                    n_win += 1
        if callback:
            callback(f"Task-window constraints: {n_win}")

    # ── Task-point (Hall) constraints ─────────────────────────────────────
    if params.task_spans:
        off2 = productive_offset_intervals(params)
        spans2 = sorted(
            (s.global_start + (0 if (s.global_start == 0 and not params.circular_week) else off2),
             s.global_end, s.idx) for s in shifts)
        st2 = [a for a, _, _ in spans2]
        import bisect as _bis2
        n_pt = 0
        for occ in range(n_occ):
            sp = params.task_spans[occ] if occ < len(params.task_spans) else None
            if not sp:
                continue
            # shifts able to do each distinct span (whole span inside shift)
            can = {}
            for (a, b) in set(sp):
                c = set()
                for (wa, wb) in ((a, b), (a + TOTAL_INTERVALS, b + TOTAL_INTERVALS)):
                    hi = _bis2.bisect_right(st2, wa)
                    c.update(idx for sa, se, idx in spans2[:hi] if se >= wb)
                can[(a, b)] = c
            act = defaultdict(int)
            uni = defaultdict(set)
            for (a, b) in sp:
                c = can[(a, b)]
                for t in range(a, b):
                    tt = t % TOTAL_INTERVALS
                    act[tt] += 1
                    uni[tt] |= c
            bv = brk_vars.get(occ, {})
            last_key = None
            for tt in sorted(act):
                U = uni[tt]
                if not U:
                    continue
                key = (frozenset(U), act[tt])
                if key == last_key and not bv:
                    continue
                last_key = key
                terms = [x[occ][i] for i in U]
                minus = [v for i in U for g, bl, v in bv.get(i, ())
                         if g <= tt < g + bl or g <= tt + TOTAL_INTERVALS < g + bl]
                if minus:
                    model.add(sum(terms) - sum(minus) >= act[tt])
                else:
                    model.add(sum(terms) >= act[tt])
                n_pt += 1
        if callback:
            callback(f"Task-point constraints: {n_pt}")

    # ── Per-occupation coverage constraints ───────────────────────────────
    for occ in range(n_occ):
        for t in range(TOTAL_INTERVALS):
            if demands[occ][t] <= 0:
                continue
            covering = cov[t]
            if not covering:
                continue
            on_break = brk_cov.get(occ, {}).get(t) if brk_cov else None
            if on_break:
                model.add(sum(x[occ][si] for si in covering) - sum(on_break)
                          >= int(demands[occ][t]))
            else:
                model.add(
                    sum(x[occ][si] for si in covering) >= int(demands[occ][t])
                )
    if callback:
        callback(f"Coverage constraints added for {n_occ} occupation(s)")

    # ── Objective ─────────────────────────────────────────────────────────
    obj_terms = []

    def _shift_cost(s):
        c = float(s.duration_intervals) + float(params.fixed_shift_cost or 0)
        if params.interval_cost:
            ic = params.interval_cost
            c += sum(ic[(s.start_interval + k) % INTERVALS_PER_DAY]
                     for k in range(s.duration_intervals))
        return max(1, int(round(c)))

    for occ in range(n_occ):
        for s in shifts:
            obj_terms.append(x[occ][s.idx] * _shift_cost(s))

    tp = params.transition_penalty
    if tp > 0:
        for s in shifts:
            obj_terms.append(z[s.idx] * tp * 2)
        if callback:
            callback(f"Transition penalty {tp} on shared shift activation")

    obj_terms.extend(soft_terms)
    if params.previous_counts and params.previous_bonus > 0:
        bonus = int(round(params.previous_bonus))
        n_keep = 0
        for s in shifts:
            pc = int(params.previous_counts.get((s.day, s.start_interval, s.duration_intervals), 0))
            if pc > 0:
                y = model.new_int_var(0, pc, f"keep_{s.idx}")
                model.add(y <= sum(x[occ][s.idx] for occ in range(n_occ)))
                obj_terms.append(-bonus * y)
                n_keep += 1
        if callback:
            callback(f"Planning stability: {n_keep} shift(s) of the reference plan rewarded")
    model.minimize(sum(obj_terms))
    if callback:
        callback("Model built – starting Phase 1 solve …")

    return model, x, z


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1 – Solver Runner
# ══════════════════════════════════════════════════════════════════════════════

def _solve_cp_sat(
    model: cp_model.CpModel,
    params: SolverParams,
    t0: float,
) -> Tuple[cp_model.CpSolver, int, str, float]:
    """
    Configure and run the CP-SAT solver.

    Returns:
        solver:     The CpSolver instance (can query .value() to extract results).
        status_code:  cp_model.OPTIMAL, FEASIBLE, INFEASIBLE, etc.
        status_str:   Human-readable status string.
        elapsed_sec:  Wall-clock seconds from t0 to solve completion.
    """
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = params.solver_time_limit_sec
    import os as _os
    solver.parameters.num_workers = max(4, min(16, _os.cpu_count() or 4))
    solver.parameters.log_search_progress = False

    status_code = solver.solve(model)
    status_str  = solver.status_name(status_code)
    elapsed     = time.time() - t0
    return solver, status_code, status_str, elapsed


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1 – Result Extractor
# ══════════════════════════════════════════════════════════════════════════════

def _extract_phase1_results(
    solver: cp_model.CpSolver,
    status_code: int,
    status_str: str,
    elapsed: float,
    x: Dict[int, Dict[int, object]],
    shifts: List[CandidateShift],
    n_occ: int,
    occ_names: List[str],
    callback=None,
) -> Tuple[List[PhaseOneResult], PhaseOneResult]:
    """
    Extract per-occupation and combined PhaseOneResult from a solved model.

    If the model is not OPTIMAL/FEASIBLE, returns empty results with the
    solver status preserved.

    Returns:
        per_occ:      List of n_occ PhaseOneResults.
        combined_p1:  Single PhaseOneResult aggregating all occupations.
    """
    from ortools.sat.python import cp_model as _cp

    if status_code not in (_cp.OPTIMAL, _cp.FEASIBLE):
        empty = PhaseOneResult(shifts, [], 0,
                               np.zeros(TOTAL_INTERVALS, dtype=int),
                               status_str, elapsed)
        per_occ_empty = [
            PhaseOneResult(shifts, [], 0,
                           np.zeros(TOTAL_INTERVALS, dtype=int),
                           status_str, elapsed)
            for _ in range(n_occ)
        ]
        return per_occ_empty, empty

    per_occ: List[PhaseOneResult] = []
    combined_counts   = [0] * len(shifts)
    combined_coverage = np.zeros(TOTAL_INTERVALS, dtype=int)

    for occ in range(n_occ):
        counts   = [solver.value(x[occ][s.idx]) for s in shifts]
        coverage = np.zeros(TOTAL_INTERVALS, dtype=int)
        for s, cnt in zip(shifts, counts):
            if cnt > 0:
                for t in range(s.global_start, s.global_end):
                    coverage[t % TOTAL_INTERVALS] += cnt
        total_wi = sum(c * s.duration_intervals
                       for s, c in zip(shifts, counts))
        per_occ.append(PhaseOneResult(
            shifts, counts, total_wi, coverage, status_str, elapsed))
        for i, c in enumerate(counts):
            combined_counts[i] += c
        combined_coverage += coverage

    combined_wi = sum(c * s.duration_intervals
                      for s, c in zip(shifts, combined_counts))
    combined_p1 = PhaseOneResult(
        shifts, combined_counts, combined_wi, combined_coverage,
        status_str, elapsed)

    if callback:
        for occ in range(n_occ):
            wh = per_occ[occ].total_worker_intervals / INTERVALS_PER_HOUR
            callback(f"  {occ_names[occ]}: {wh:.0f} worker-hours")
        n_active = sum(1 for c in combined_counts if c > 0)
        callback(f"Phase 1 done: status={status_str}, "
                 f"total worker-hours={combined_wi/INTERVALS_PER_HOUR:.0f}, "
                 f"unique shifts={n_active}")

    return per_occ, combined_p1


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1 – Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def solve_phase1_multi(
    demands: List[np.ndarray],
    occ_names: List[str],
    params: SolverParams,
    callback=None,
) -> Tuple[List[PhaseOneResult], PhaseOneResult]:
    """
    Solve all occupation curves simultaneously with SHARED shift activation.

    Orchestrates the three pipeline stages:
      1. _build_multi_curve_model  – construct CP-SAT model
      2. _solve_cp_sat              – run the solver
      3. _extract_phase1_results    – materialise results

    Returns (per_occ_results, combined_result).
    """
    n_occ = len(demands)
    for i, d in enumerate(demands):
        assert d.shape == (TOTAL_INTERVALS,), \
            f"Demand[{i}] must have length {TOTAL_INTERVALS}"

    t0 = time.time()

    # ── Stage 1: generate shifts + coverage map ──────────────────────────
    shifts = generate_candidate_shifts(params)
    if callback:
        callback(f"Generated {len(shifts):,} candidate shifts")

    offset = productive_offset_intervals(params)
    cov = build_coverage_map(shifts, offset, params.circular_week)
    if callback:
        callback("Built coverage map")

    # Apply prep-lead / exit-lag buffers to the workload curves
    req_demands = [required_curve(d, params) for d in demands]
    if callback and (params.prep_lead_min or params.exit_lag_min
                     or params.handover_overlap_min):
        callback(f"Operational buffers: prep {params.prep_lead_min} min, "
                 f"exit {params.exit_lag_min} min, "
                 f"handover {params.handover_overlap_min} min "
                 f"(+{sum(r.sum() - d.sum() for r, d in zip(req_demands, demands)) / INTERVALS_PER_HOUR:,.0f} "
                 f"required worker-hours)")

    # Precompute: for each day, list of shift indices that start on that day
    day_shift_idxs: Dict[int, List[int]] = {d: [] for d in range(7)}
    for s in shifts:
        day_shift_idxs[s.day].append(s.idx)

    # ── Stage 2: build model ─────────────────────────────────────────────
    model, x, z = _build_multi_curve_model(
        req_demands, params, cov, shifts, n_occ, day_shift_idxs, callback)

    # ── Stage 3: solve ───────────────────────────────────────────────────
    solver, status_code, status_str, elapsed = _solve_cp_sat(model, params, t0)

    # ── Stage 4: extract results ─────────────────────────────────────────
    per_occ, combined = _extract_phase1_results(
        solver, status_code, status_str, elapsed,
        x, shifts, n_occ, occ_names, callback)
    bv = getattr(model, "_brk_vars", None)
    if bv and status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for occ in range(n_occ):
            out = {}
            for idx, lst in bv.get(occ, {}).items():
                got = [(g, bl, int(solver.value(v))) for g, bl, v in lst]
                got = [r for r in got if r[2] > 0]
                if got:
                    out[idx] = got
            per_occ[occ].breaks = out
    return per_occ, combined


# ── Convenience entry points ─────────────────────────────────────────────────
def solve_multi(
    demands: List[np.ndarray],
    occ_names: List[str],
    params: Optional[SolverParams] = None,
    callback=None,
) -> MultiCurveResult:
    if params is None:
        params = SolverParams()

    per_occ_p1, combined_p1 = solve_phase1_multi(
        demands, occ_names, params, callback)

    occ_results = [
        OccupationResult(n, d, p)
        for n, d, p in zip(occ_names, demands, per_occ_p1)
    ]
    has_buffers = bool(params.prep_lead_min or params.exit_lag_min
                       or params.handover_overlap_min)
    combined_req = (sum(required_curve(d, params) for d in demands)
                    if has_buffers else None)
    return MultiCurveResult(occ_results, combined_p1,
                            sum(demands), params, combined_req)


def solve(
    demand: np.ndarray,
    params: Optional[SolverParams] = None,
    callback=None,
) -> MultiCurveResult:
    """Backward-compatible single-curve wrapper."""
    return solve_multi([demand], ["Staff"], params, callback)


# ── Buffer verification ─────────────────────────────────────────────────────
def productive_coverage(p1: PhaseOneResult, params: SolverParams) -> np.ndarray:
    """Workers past their handover overlap at each interval."""
    off = productive_offset_intervals(params)
    cov = np.zeros(TOTAL_INTERVALS, dtype=int)
    for s, cnt in zip(p1.shifts, p1.counts):
        if cnt > 0:
            for t in _productive_range(s, off, params.circular_week):
                cov[t % TOTAL_INTERVALS] += cnt
    return cov


def buffer_violations(result: "MultiCurveResult",
                      params: Optional[SolverParams] = None) -> Dict[str, object]:
    """Check every occupation against its prep / exit / handover requirement.

    ``params`` defaults to the params the result was solved with; pass other
    params to score a schedule against a different buffer rule.

    Returns dict with total violating intervals, short worker-hours and a
    per-occupation breakdown.  All zeros → buffers fully respected.
    """
    params = params or result.params
    per_occ = {}
    tot_iv, tot_short = 0, 0
    for occ in result.occupations:
        req = required_curve(occ.demand, params)
        prod = productive_coverage(occ.phase1, params)
        short = np.maximum(req - prod, 0)
        n_iv = int(np.count_nonzero(short))
        per_occ[occ.name] = {"intervals": n_iv,
                             "short_wh": float(short.sum()) / INTERVALS_PER_HOUR}
        tot_iv += n_iv
        tot_short += int(short.sum())
    return {"intervals": tot_iv,
            "short_wh": tot_short / INTERVALS_PER_HOUR,
            "per_occupation": per_occ}


def fte(p1: PhaseOneResult, weekly_hours: float = 45.0) -> float:
    """Full-time equivalents = paid worker-hours / weekly contract hours."""
    return p1.total_worker_intervals / INTERVALS_PER_HOUR / weekly_hours


# ── Result → DataFrames ─────────────────────────────────────────────────────
def shifts_to_dataframe(p1: PhaseOneResult, label: str = "") -> pd.DataFrame:
    rows = []
    for s, cnt in zip(p1.shifts, p1.counts):
        if cnt > 0:
            row = {
                "Day": DAY_NAMES[s.day],
                "DayNum": s.day,
                "Start": s.start_time_str,
                "End": s.end_time_str,
                "DurationHrs": s.duration_hours,
                "Workers": cnt,
            }
            if label:
                row["Occupation"] = label
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.sort_values(["DayNum", "Start"], inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df


def coverage_dataframe(result: MultiCurveResult) -> pd.DataFrame:
    times = []
    for t in range(TOTAL_INTERVALS):
        day = t // INTERVALS_PER_DAY
        intra = t % INTERVALS_PER_DAY
        h, m = divmod(intra * 5, 60)
        times.append(f"{DAY_NAMES[day]} {h:02d}:{m:02d}")

    data: Dict = {
        "Interval": range(TOTAL_INTERVALS),
        "Time": times,
        "TotalDemand": result.combined_demand.astype(int),
        "TotalCoverage": result.combined_phase1.coverage.astype(int),
    }
    if result.combined_required is not None:
        data["TotalRequired_withBuffers"] = result.combined_required.astype(int)
    for occ in result.occupations:
        data[f"Demand_{occ.name}"]    = occ.demand.astype(int)
        data[f"Coverage_{occ.name}"]  = occ.phase1.coverage.astype(int)

    return pd.DataFrame(data)


# ERP day mapping: 0=Sunday, 1=Monday, ..., 6=Saturday
_ERP_DAY = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 0}  # solver day → ERP day

_SHIFTTYPE_HEADER = (
    '<Version=7.9.73082/><Class Name=CShifttype/>'
    '<Block Name=Shifttype/><Tab Name=Shifttype/>'
)


def _build_shifttype_rows(result: MultiCurveResult) -> List[Dict]:
    """Build ERP Shifttype rows from combined Phase 1 results."""
    p1 = result.combined_phase1

    # Collect per shift-code: days used (ERP numbering) + timing info
    code_days: Dict[str, set] = defaultdict(set)
    code_info: Dict[str, Dict] = {}

    for s, cnt in zip(p1.shifts, p1.counts):
        if cnt <= 0:
            continue
        code = s.shift_code
        code_days[code].add(_ERP_DAY[s.day])
        if code not in code_info:
            begin_min = s.start_interval * 5
            end_min = (s.start_interval + s.duration_intervals) * 5
            if end_min >= 1440:
                end_min -= 1440
            dur_min = s.duration_intervals * 5
            code_info[code] = {
                "begin": begin_min,
                "end": end_min,
                "duration": dur_min,
            }

    rows = []
    all_days = {0, 1, 2, 3, 4, 5, 6}
    for code in sorted(code_info):
        info = code_info[code]
        days_used = code_days[code]
        if days_used == all_days:
            multi = ""
        else:
            multi = "".join(str(d) for d in sorted(days_used, reverse=True))
        rows.append({
            "begin": info["begin"],
            "BGColor": 18,
            "code": code,
            "duration": info["duration"],
            "end": info["end"],
            "FGColor": 24,
            "fullTime": 1,
            "multiDays": multi,
        })
    return rows

def shift_type_summary(
    p1: PhaseOneResult,
    label: str = "",
) -> pd.DataFrame:
    type_day: Dict[str, Dict[int, int]] = defaultdict(
        lambda: {d: 0 for d in range(7)})
    type_dur: Dict[str, float] = {}

    for s, cnt in zip(p1.shifts, p1.counts):
        if cnt > 0:
            code = s.shift_code
            type_day[code][s.day] += cnt
            type_dur[code] = s.duration_hours

    rows = []
    for code in sorted(type_day):
        days_used = [DAY_ABBR[d] for d in range(7) if type_day[code][d] > 0]
        total = sum(type_day[code].values())
        row = {
            "ShiftType": code,
            "Duration(h)": type_dur[code],
            "Days": ",".join(days_used),
            "Total": total,
        }
        if label:
            row["Occupation"] = label
        rows.append(row)
    return pd.DataFrame(rows)


def build_weekly_report_xlsx(result: MultiCurveResult) -> bytes:
    buf = _io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:

        # ── Shift Types ──────────────────────────────────────────────────
        all_st = [shift_type_summary(o.phase1, o.name)
                  for o in result.occupations]
        if all_st:
            pd.concat(all_st, ignore_index=True).to_excel(
                writer, sheet_name="Shift Types", index=False)

        # ── Coverage ─────────────────────────────────────────────────────
        coverage_dataframe(result).to_excel(
            writer, sheet_name="Coverage", index=False)

        # ── ERP Shifttype ────────────────────────────────────────────────
        st_rows = _build_shifttype_rows(result)
        if st_rows:
            st_df = pd.DataFrame(st_rows)
            st_df.to_excel(writer, sheet_name="Shifttype",
                           index=False, startrow=1)
            ws_st = writer.sheets["Shifttype"]
            ws_st.write(0, 0, _SHIFTTYPE_HEADER)

    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# Plan Control shift restrictions (optSPAlgData: Abs/Rel/Avg Min/Max
# restrictions, start/end-time counts, shift types used, head count %)
# ══════════════════════════════════════════════════════════════════════════════
def _restr_selects(spec, s: "CandidateShift", day: int) -> bool:
    if s.day != day and not spec.get("_any_day"):
        return False
    codes = spec.get("codes")
    if codes is not None and s.shift_code not in codes:
        return False
    st = s.start_interval * 5
    en = st + s.duration_intervals * 5
    dr = spec.get("dur_range")
    if dr and not (dr[0] <= en - st <= dr[1]):
        return False
    pt = spec.get("point")
    if pt is not None:
        p = int(pt)
        return st <= p < en or st <= p + 1440 < en
    w = spec.get("window")
    if w:
        a, b = int(w[0]), int(w[1])
        if b <= a:
            b += 1440
        mode = spec.get("mode", "starts")
        if mode == "starts":
            return a <= st < b or a <= st + 1440 < b
        if mode == "ends":
            return a < en <= b or a < en - 1440 <= b
        return st < b and en > a                     # overlaps
    return True


def _add_restrictions(model, params, shifts, x, z, n_occ, day_shift_idxs, soft_terms) -> int:
    sb = params.shift_breaks or {}

    def brk_len(s):
        b = sb.get((s.start_interval, s.duration_intervals))
        return b[2] if b else 0

    def unit_value(unit, s):
        if unit == "minutes":
            return s.duration_intervals * 5
        if unit == "paid_minutes":
            return (s.duration_intervals - brk_len(s)) * 5
        if unit == "break_count":
            return 1 if brk_len(s) else 0
        return 1

    n_added = 0
    for k, spec in enumerate(params.restrictions):
        unit = spec.get("unit", "count")
        days = spec.get("days") or list(range(7))
        groups = [days] if spec.get("multi_days") else [[d] for d in days]
        cost = float(spec.get("cost") or 0)
        for g in groups:
            sel = [s for d in g for s in (shifts[i] for i in day_shift_idxs[d])
                   if _restr_selects(spec, s, d)]
            allday = [shifts[i] for d in g for i in day_shift_idxs[d]]
            if unit in ("start_times", "end_times", "types"):
                buckets = defaultdict(list)
                for s in sel:
                    key = (s.day, s.start_interval) if unit == "start_times" else \
                          (s.global_end % (7 * INTERVALS_PER_DAY)) if unit == "end_times" else s.idx
                    buckets[key].append(s.idx)
                used = []
                for key, idxs in buckets.items():
                    if len(idxs) == 1:
                        used.append(z[idxs[0]])
                        continue
                    u = model.new_bool_var(f"ru_{k}_{len(used)}")
                    for i in idxs:
                        model.add_implication(z[i], u)
                    model.add_bool_or([z[i] for i in idxs]).only_enforce_if(u)
                    used.append(u)
                expr = sum(used) if used else 0
            else:
                expr = sum(x[o][s.idx] * unit_value(unit, s) for o in range(n_occ) for s in sel)

            def bound(lhs_minus_rhs_le_zero, name, factor=1.0):
                nonlocal n_added
                if cost > 0:
                    sl = model.new_int_var(0, 10 ** 7, f"rs_{k}_{name}_{n_added}")
                    model.add(lhs_minus_rhs_le_zero <= sl)
                    # cost is per shift (or per hour for minute units), in
                    # hours of shift time: one hour = 12 objective units
                    w = cost * 12 / (60 if unit in ("minutes", "paid_minutes") else 1)
                    soft_terms.append(sl * max(1, int(round(w / factor))))
                else:
                    model.add(lhs_minus_rhs_le_zero <= 0)
                n_added += 1

            if not sel and unit not in ("start_times", "end_times", "types"):
                if spec.get("min") not in (None, "") and float(spec["min"]) > 0 and cost == 0:
                    continue                         # nothing can satisfy it; skip
            mx, mn = spec.get("max"), spec.get("min")
            if mx not in (None, ""):
                bound(expr - int(round(float(mx))), "max")
            if mn not in (None, "") and float(mn) > 0:
                bound(int(round(float(mn))) - expr, "min")
            if unit not in ("start_times", "end_times", "types"):
                tot = sum(x[o][s.idx] * unit_value(unit, s) for o in range(n_occ) for s in allday)
                p = spec.get("max_pct")
                if p not in (None, ""):
                    bound(expr * 100 - tot * int(round(float(p))), "maxpct", 100)
                p = spec.get("min_pct")
                if p not in (None, "") and float(p) > 0:
                    bound(tot * int(round(float(p))) - expr * 100, "minpct", 100)
            cnt = sum(x[o][s.idx] for o in range(n_occ) for s in sel)
            mins = sum(x[o][s.idx] * s.duration_intervals * 5 for o in range(n_occ) for s in sel)
            a = spec.get("max_avg_len")
            if a not in (None, "") and sel:
                bound(mins - cnt * int(round(float(a))), "maxavg")
            a = spec.get("min_avg_len")
            if a not in (None, "") and sel:
                bound(cnt * int(round(float(a))) - mins, "minavg")
    return n_added
