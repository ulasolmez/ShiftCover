# Plan Control modules in Simplex Planner

These modules were built from a study of the Plan Control 7.9 installation and
its manuals. The study used the exported C++ symbols of the program's DLLs
(class and method names, parameter getters), the strings in the optimiser
executables, the field definition files (`System/*.fdl*`), the Python transfer
scripts, the base-data `.mdb` and the two manuals (GS Planning Base Data
Description, Base Data Editor). Where it mattered, the code was disassembled
offline with `objdump`.

No Plan Control code was copied. Each module below is a new implementation of
the same function. Where Plan Control uses an older heuristic, the
re-implementation uses an exact optimiser (OR-Tools CP-SAT / GLOP).
Licensing DLLs and the encrypted XML configuration files were not touched.
Nothing connects to the internet.

| Plan Control part | What it does | Simplex Planner | How it is done here |
|---|---|---|---|
| `planbase.dll` NetplanningParameters, PBTaskGenerator | Static / single-flight / multi-flight task generation | `planner/workload.py` (existing) | Rule engine with rule groups & priorities |
| Base data *Multi-Flight Rules* + `optMFsmoothingDll` | Check-in / multi-flight demand from markets, arrival profiles, service times or factors, deductions, team sizes, queue length, min./max. demand | `planner/mfdemand.py` | Same base-data tables (imported from the .mdb). The counter curve is solved as one network-flow LP (GLOP), then rounded up. Exact, solves in seconds. |
| `optPeakDetectionDll` (Haar wavelet) | Peaks & valleys of a curve, sensitivity 1–10 | `planner/curverules.py: detect_peaks` | Same method: Haar transform, drop small coefficients within the sensitivity's error (0.09 … 0.00, the DLL's table), scan for level changes |
| *Workload Curve Rules* (`WorkloadCurveRulesPC.fdli`) | Adjust % (with/without rounding), offset, min./max. demand, cut peaks of width, smoothing granularity (avg/min/max) | `planner/curverules.py: apply_curve_rules`; Model → Curve Rules | Grey-scale opening for peak cutting; block operators for smoothing |
| `TaskPreSplittingParameters` | Split long static / single / multi tasks (min./pref./max.), prolongation, avoid split points in peaks, even split points | `planner/presplit.py`; Model → Pre-Splitting | Cut points start at even positions and move out of detected peaks on a granularity grid |
| `DemandSmoothingParameters` / `optDemandSmoothingDll` | Move movable tasks within early/late start to flatten demand (randomised LNS) | `planner/smoothing.py`; workload wizard | Exact CP-SAT (Σ load²) for small sets; for large sets a best-improvement local search with exact deltas (≈2 s for 4,700 tasks) |
| *Shift Restrictions* (`ShiftRestrictionsPC.fdli`, `optSPAlgData` Abs/Rel/Avg Min/Max restrictions) | Shift count, minutes, paid minutes/hours, break count, start times, end times, shift types used; per interval (starts/ends/overlaps) or point in time; min/max, min/max %, min/max average length; multi days; additional costs | `planner/restrictions.py` → `solver.py: _add_restrictions`; Model → Shift Restrictions | Linear constraints inside the Simplex model (hard, or soft with penalty), so the optimum respects them |
| *Head Count Rules* (`HeadCountRulesPC.fdli`, `HeadCountRelMin/MaxConstraintSystem`) | Min./max. % full-time / part-time | same; Model → Head Count | Share constraint on shift counts (part time = shorter than *n* hours) |
| `optExactShiftPlanning` (branch & price), `QPGraph`, max. qualification profile | Task-based assignment with qualification profiles | `planner/shiftplan.py: assign_tasks_exact(max_q=…)` | Per-day CP-SAT, each shift chooses ≤ *n* qualifications |
| Traffic network, distances, resource speed (`PBDistanceMatrix`, `TravelTimeConstraint`) | Travel time between consecutive tasks | `planner/travel.py`; `assign_tasks_exact(travel=…)` | Dijkstra all-pairs from the .mdb network (33 points, 540 links, 232 stands at AYT); pairwise exact because shortest paths obey the triangle inequality |
| `ShiftPostOptParameters` / `optShiftPostOptDll` | Release shifts / tasks, additional shifts (max., per day), cost per unassigned minute | `planner/postopt.py`; shift wizard | Shift release + additional-shift moves, each checked by insertion, final optimal re-assignment |
| `PBJoinFlights` | Join arrivals & departures (criteria, min./max. ground time) | `planner/flights.py: auto_join`; Flights → Join Flights | Minimum-cost assignment of all candidates at once (Hungarian), not greedy |
| `optCyclicRosters` + `optCyclicRosterFairness` | Cyclic roster lines: days on, weekly hours, rest, fairness (B&P + tabu search) | `planner/rosters.py`; Planning → Roster | One CP-SAT model: cover every shift, days on, hours, min. rest also across line borders, max. consecutive days, isolated days off, start-time jumps, backward rotation, weekend spread |
| Python `cmd_exp_shift_plan_wfp.py`, `cmd_exp_mros_wfp.py` | Work Force Plus "Staffing Level" and "Modified Roster" files | `planner/exports.py: wfp_staffing_level_csv, wfp_modified_roster_csv` | Same columns, order, header block, utf-8-sig, comma separated |

## Not implemented (and why)

* **Stands & Terminal planning** (`optSTDP`, `optStandsCommon`: gates, check-in
  counter allocation, minimum time between aircraft). This is a separate
  product, not part of Staff & Equipment planning.
* **Crew task LP** (`optCrewTaskLP`). This covers crew-linked tasks, which the
  DIY/AYT rule sets don't use.
* **Arrival profile files (.prf).** They are kept on the Plan Control server and
  are not in the base data. Paste or load them under Model → Multi-Flight
  Rules → Arrival Profiles. Until then a default profile is used and the
  workload log says so.

## Base data used (AYT .mdb)

* Markets (10), Service Times (10), Queue Lengths (3), Occupations (3),
  Reference Fields, Marketfield / ServiceTimeField priorities.
* Traffic Network Points (33), Neighbour Networkpoint Distances (540), Stands
  (232, each linked to a network point), Resource Types (speed per type).
