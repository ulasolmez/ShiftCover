# Simplex Planner

A Plan Control–style workload and shift planning tool for ground handling,
with the **Simplex** optimiser (OR-Tools CP-SAT) built in. It runs on your
own PC: a small local server does the work and your browser is the screen.
No data leaves the machine.

```
Base data (.mdb) ─┐
Flights (INFORM)  ├─► Task rules ─► Workload (tasks + curve) ─► Simplex ─► Shift plan ─► Reports / Excel
Shift model ──────┘                                              ▲            │
                                                                 └ replan ────┘ (locked shifts kept)
```

## Run it

**Windows, first time:** double-click `start_planner.bat` in the repository
folder. It creates a private Python environment, installs the packages and
opens the app at `http://127.0.0.1:8765`. Next time it starts straight away.

**Any OS:**

```bash
pip install -r requirements-planner.txt
python run_planner.py            # or: python -m planner
```

**Stand-alone .exe:** run `build_exe.bat` on a Windows PC with Python. It
produces `dist\SimplexPlanner\SimplexPlanner.exe`; zip that folder to give
the app to someone without Python.

Scenarios are saved as `.simplex` files in `%USERPROFILE%\SimplexPlanner\scenarios`
(set `SIMPLEX_DATA` to use another folder). The last session is restored
automatically.

## Plan Control → Simplex Planner

| Plan Control | Here | Notes |
|---|---|---|
| Base Data Editor (`.mdb`) | Scenario → Import Base Data, Model → Base Data | Reads the Access file directly (no ODBC driver): airlines/groups, A/C types/groups, routings/groups, resource types, qualifications, locations/groups, service groups/classes |
| Flights → Import | Home → Import Flights | INFORM semicolon file; rotations from the link columns; ground time; pax (col. 28) and seats (col. 24) |
| Flight View / Flight Filters | Flights → Flight View / Flight List | Rotations on help locations `<1>…`; filter row on every column |
| Model → Static / Single-Flight / Multi-Flight task rules | Model → Task Rules | Same columns: phase, has flight link, airline (group), handling type, A/C (group), routing (group), ground time and pax bands, start/end, count, setup/cleanup, qualification, rule group, priority |
| Workload Calculation Wizard | Home → Workload | Resource selection, subselection (qualifications/days), surcharge, circular week |
| Shift Types / Breaks / Classes / Rules / Penalties | Model → Shifts | Break rules: window + duration, paid/unpaid; classes by start window; shift rules = max/min starts of a class per day; penalties per shift and per hour |
| Shift Planning Wizard | Home → Shifts / Planning → New | Create or replan (locked shifts kept), task or curve based, shift types manual or auto-generated, plus station rules Plan Control does not have: operational buffers, entry/exit (shuttle) limits, daily headcount |
| Shift plan Gantt, "Not assigned" | Planning | Drag tasks between shifts; click a shift to edit time/qualification/lock; add/duplicate/delete shifts; reassign; KPI bar |
| Standard reports (flight, task, shift) | Reports | 01–07 flight reports, task reports, 00–08 shift reports (shift minutes, overview by type, day profile, qualifications, penalties, utilization, start/end times, coverage) |
| Export: Workload Curve, Shift Curve | Home / Planning → Export | GroundStar "Curve Data" layout; the workload export imports back into Simplex unchanged |
| Manpower workbook | Planning → Export → Manpower | Same sheets, live formulas and named ranges as the GroundStar workbook (`PS = MAX(P, P') × (1 + buffer)`) |
| For Rostering | Planning → Export → For Rostering | Shifts, shift types per day, task assignment and unassigned tasks |
| Multi-Flight Rules (markets, service times, queue length, min./max. demand, team sizes, deductions) + MF smoothing | Model → Multi-Flight Rules; workload wizard | Imported from the .mdb; counters per 5 min solved as a network-flow LP |
| Workload Curve Rules | Model → Curve Rules | Adjust %, offset, min./max., cut peaks of width, smoothing granularity |
| Task Pre-Splitting, peak detection | Model → Pre-Splitting; workload wizard | Haar-wavelet peak detection (sensitivity 1–10) |
| Demand Smoothing | Workload wizard | Move movable tasks inside their window (CP-SAT / exact local search) |
| Shift Restrictions, Head Count Rules | Model → Restrictions | Constraints inside the Simplex model (hard or soft) |
| Max. qualification profile, traffic network & distances | Shift wizard → Plan Control Rules | Exact task assignment with qualification profiles and travel times |
| Shift Post-Optimisation | Shift wizard → Plan Control Rules | Release weak shifts, add shifts for unassigned tasks |
| Join Flights | Flights → Join Flights | Minimum-cost matching of unlinked arrivals/departures |
| Cyclic rosters (+ fairness) | Planning → Roster | Roster lines, rest, days on, weekly hours, weekend spread |
| Work Force Plus interface | Planning → Roster / Export | "Staffing Level" and "Modified Roster" CSV in Plan Control's layout |

| Edit Flights (new, copy, delete, exclude, split/join/swap, default/adjust load data, ground times, filters, check, export, comparison) | Flights | Every edit can be undone by re-importing; the active flight filter drives the workload |
| Edit Shifts / Edit Tasks (select, freeze, reserve, crews, breaks, overtime, copy, split/join tasks, check & resolve, undo/redo) | Planning (plan view) | Ctrl+click / Shift+click select, Ctrl+Z / Ctrl+Y |
| Static shifts, surcharges, reserve / extra shifts, previous plan, import roster, convert task ↔ curve, build shift class | Model / Planning | Static and previous-plan shifts are frozen and placed before Simplex runs |
| Compare flights / tasks / shifts, historical database | Reports | Historical database = `history.sqlite` next to the scenarios |
| Batch editor, Script Center | Scenario → Batch / Scripts | `python run_planner.py batch script.txt` or `SimplexPlanner.exe batch script.txt` |

See `docs/PLAN_CONTROL_MODULES.md` for how each module maps to Plan Control's
optimiser DLLs and what was done differently, and `docs/PLAN_CONTROL_FEATURES.md`
for the full menu-by-menu feature list.

## How a task-based plan is built

1. **Workload.** Task rules turn flights into tasks. Within a rule group, only
   the matching rules with the highest priority apply, so an airline-specific
   rule overrides the generic one.
2. **Simplex sizing.** CP-SAT picks how many of each shift type start each
   day, at minimum cost, so that:
   * coverage ≥ workload at every 5 minutes, after operational buffers;
   * **breaks are placed by the optimiser**, on a 15-minute grid inside the
     break window, and people on break don't count as coverage;
   * the **Hall check** holds: for every time range, the people on duty for
     the whole range, with their break outside it, are at least the number of
     tasks that contain the range. A task is done by one person from start to
     finish, so this is what makes a curve-covering plan staffable task by
     task. Violated ranges are found in each solution and added as cuts, then
     the plan is re-solved (`Hall-check rounds`);
   * shift-class rules, entry/exit limits, daily headcount and the number of
     shift types are respected; Plan Control penalties can be added to the cost.
3. **Assignment.** Tasks go to people greedily (earliest-ending shift that can
   take the task, with breaks planned by Simplex), then CP-SAT improves each
   day where the model is small enough. Long tasks that still don't fit can be
   handed over between two people (pieces of at least the minimum duration),
   as Plan Control's "task splitting" option does.
4. **Manual work.** What is left shows under *Not assigned*. Drag tasks, edit
   shifts, lock what you like, and run *Replan* to re-optimise around the
   locked shifts.

KPIs use Plan Control's definitions:

* **Over coverage** = shift time above workload ÷ shift time.
* **Under coverage** = workload not covered ÷ workload.
* **Unassigned** = tasks not in any shift.

## Validation on the AYT data (week 03–09.08.2026)

| Check | Result |
|---|---|
| OPS workload vs GroundStar export | 2,064 h vs 2,102 h (−1.8 %), peaks 29 vs 28. The OPS rule was fitted on Mon 10.08 |
| Current OPS plan (0830–1730 ×16–25/day) | under 59.5 %, unassigned 1,010; Plan Control screen showed 56 % / 942 |
| Manpower for that plan | 37.85, identical to the GroundStar workbook (also with live Excel formulas) |
| Simplex OPS task-based plan (fast quality) | 0 % under coverage, ~5 % of tasks left for manual handling |

The OPS, TRF and RAMP rules in a new scenario are a starting point: OPS is
fitted to the export, TRF is taken from the check-in/boarding bands on the
Plan Control screen, RAMP/DRIVER are the DIY ramp rules. Copy your real rule
sets in with *Paste rows* (the grids accept rows copied from Excel).

## Tests

```bash
python planner/tests/test_planner.py
python planner/tests/test_modules.py
python planner/tests/test_features.py
```

These use synthetic flights. If `planner/sample/` holds the AYT files, they
also check the OPS curve against the GroundStar export. Sample data is
git-ignored.
