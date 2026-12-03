# Plan Control 7.9 feature inventory → Simplex Planner

How this list was made (offline, nothing was decrypted and the licence DLL was not touched):

* **Menus, dialogs and messages**: the resource tables (RT_MENU, RT_DIALOG, RT_STRING) of
  `plancontrol.exe` and `planbase.dll`, read with a small PE resource reader.
* **Classes**: the 15,898 exported symbols of `planbase.dll` (684 classes).
* **Logic**: Ghidra 11.4 headless decompilation of `planbase.dll` (1,140 functions of the
  editing, batch, comparison, undo, service-pool and join classes) and of the optimiser DLLs.
* **Behaviour**: the 686 pages of the English help (`pc_bin/help/En`), the batch syntax
  (`PlanControlBatchSyntax.xml`), the parameter pages (`GuiConfig/include/*.ini`) and the manuals.

Status: ✅ implemented · 🔁 implemented differently (better fit for a web app or a faster method)
· ➖ not applicable (Windows/MFC plumbing, licensing, Stands & Terminal module).

## Scenario

| Plan Control | Simplex Planner | |
|---|---|---|
| New / Open / Close / Save / Save As | Scenario → File | ✅ |
| Move / Rename / Delete scenario | Scenario → Move / Rename / Delete (deleted files go to `_deleted`) | ✅ |
| Import / Export scenario | Scenario → Transfer (.simplex), batch `ExportScenario` | ✅ |
| Save copy as (Non) Pattern, Stand-Alone/Model | one scenario type (cyclic or linear week is a planning option) | 🔁 |
| Training Preparation / Cleanup | – | ➖ |
| Print / Page Setup / Print Preview | Scenario → Print View (browser print, print stylesheet) | 🔁 |
| Scenario Settings | Scenario → Scenario Settings | ✅ |
| Database / Changing the database | Base Data → Import Base Data (.mdb), Browse | ✅ |
| Flight Schedule Interface Parameters | Scenario → Import Columns (column, separator, date format) | ✅ |
| Historical Database: Export, Administration | Scenario → Historical Database (SQLite next to the scenarios), Reports → History | ✅ |
| Script Center / Script Editor / Batch Editor / Run Script 1–50 | Scenario → Batch / Scripts (editor, check, run, saved scripts), `SimplexPlanner.exe batch script.txt` | ✅ |
| User Rights, Customize, Toolbars, Window menu | single-user web app | ➖ |

## Edit Flights

| Plan Control | Simplex Planner | |
|---|---|---|
| Import Flight Schedule from File / from Scenario | Flights → Import, From Scenario / File (replace or append) | ✅ |
| Incomplete Flight Data, Checking the schedule for errors | Flights → Check Schedule; Flight report 09 | ✅ |
| Export Flight Schedule (text / XML) | Flights → Export: INFORM text (re-importable), CSV, Excel | 🔁 |
| Default Load Data New/Open/Apply/Apply for selection | Flights → Load Data → Defaults (seats, pax, load factor, delay; priority / most specific rule) | ✅ |
| Load Data Adjustments New/Open/Apply/Apply for selection | Flights → Load Data → Adjustments (pax/seats ±%, cap, delay), Restore load data | ✅ |
| Flight Filters New/Open/Activate/Deactivate | Flights → Filters (include / exclude rows); the active filter drives the workload | ✅ |
| Ground Time rules New/Open/Set | Flights → Ground Time → Rules (single legs, default) | ✅ |
| Create New flight, Inspector, Delete, Copy | Flights → Edit Flights (editable grid), New Flight, Copy by days (links kept) | ✅ |
| Drop (to help location) | Exclude / Include from planning (no stands in staff planning) | 🔁 |
| Set to Default Ground Time | Edit Flights → Default ground time | ✅ |
| Split / Join / Join automatically / Swap Departures / Flight Links | Edit Flights → Split, Join, Swap dep.; Rotations → Join Automatically (min-cost flow) | ✅ |
| Select All/None/Invert/Links/Arrival/Departure/User defined | grid selection + filter row on every column | 🔁 |
| Tows (multiple / single, tow tasks) | – (Stands & Terminal) | ➖ |
| Find (Ctrl+F) | filter row of every grid | 🔁 |

## Edit Shifts / Edit Tasks / Edit Workload

| Plan Control | Simplex Planner (plan view) | |
|---|---|---|
| Undo / Redo (Ctrl+Z / Ctrl+Y) | ↶ ↷ and Ctrl+Z / Ctrl+Y, 30 steps per plan | ✅ |
| Create New shift / Add Shifts | Add shifts (per day counts) | ✅ |
| Select All/None/Invert/Assigned/Reserve/Extra/Frozen/Static/Foreign/Full-time/User defined | Select… (plus Ctrl+click, Shift+click ranges, same day / same type) | ✅ |
| Inspector / Edit Selection (Change Multiple Shifts) | side panel; Edit selection… (code, start, end, move, qualification, overtime) | ✅ |
| Delete / Copy shifts | Delete, Copy… (to days) | ✅ |
| Add Break / Edit Break / Delete Break | shift panel → Break Set / Remove | ✅ |
| Freeze / Freeze Function / Normal / Reserve | Freeze, Unfreeze, Normal, Reserve, kind selector | ✅ |
| Combine to Crew / Remove Crew Info / Set Crew Lead | Crew, No crew, Set lead (crew id shown in the row) | ✅ |
| Clear Staff Info, Change to Assigned Shift | staff from imported rosters, cleared with the plan action | ✅ |
| Overtime (pre / post) | Edit selection… pre/post overtime (orange bar) | ✅ |
| Check Inconsistencies / resolve | Check (outside shift, overlaps, break, double, qualification, missing break, crews) → Resolve drops tasks | ✅ |
| Tasks: Create New, Delete, Copy, Drop, Freeze, Split, Join | task panel actions; drag to *Not assigned* = drop | ✅ |
| Task chains split / join, Go to next/previous | – (task chains are not modelled) | ➖ |
| Edit Workload: Edit…, Restore Original, Select, From/To File | Workload → Edit…, At time…, Restore original, Import curve, Export curve | ✅ |

## Planning model

| Plan Control | Simplex Planner | |
|---|---|---|
| Single-flight / Static / Multi-flight task rules | Model → Task Rules | ✅ (earlier) |
| Arrival profiles | Model → Multi-Flight Rules (profiles) | ✅ (earlier) |
| Shift types, Shift classes, Penalties, Restrictions, Head count rules | Model → Shifts / Restrictions | ✅ (earlier) |
| Static Shift Definition | Model → Static Shifts (code or times, weekdays, dates, count, task rule) | ✅ |
| Surcharges New/Open/Set | Model → Surcharges + cost per paid hour; report 09 | ✅ |
| Work stretches / pattern rules | Roster options (max consecutive days, rest, weekends) | 🔁 |

## Planning

| Plan Control | Simplex Planner | |
|---|---|---|
| Start Net Planning / Current Workload | Planning → Workload; Current Workload (re-imports the workload into the open plan) | ✅ |
| Start Shift Planning / Replan | Planning → Shifts (wizard), Replan Open Plan (frozen shifts kept) | ✅ |
| Apply Static Shifts | Planning → Apply Static (and placed first in every run) | ✅ |
| Create Reserve Shifts (X %, period, function) | Planning → Reserve Shifts (per-minute demand covered with the fewest legal shifts) | ✅ |
| Calculate Extra Shifts | Planning → Extra Shifts (shifts the workload does not need) | ✅ |
| Previous Shift Plan Define / Activate / Deactivate | Planning → Previous Plan (foreign frozen shifts reaching into Monday); wizard option | ✅ |
| Planning by Analogy | wizard → Reference plan + stability bonus (Simplex repeats the reference shifts where it costs little) | 🔁 |
| Import roster into new / existing plan | Planning → Import Roster (CSV / Excel: day, start, end, code, staff, break) | ✅ |
| Create task based ↔ curve based plan | Planning → Convert Task/Curve | ✅ |
| Build Shift Class from Shift Plan | Planning → Build Shift Class | ✅ |
| Export Shift Pattern / Staffing Level | Roster → Excel, WFP Modified Roster, WFP Staffing Level | ✅ (earlier) |
| Shift pattern view: insert/append/delete week, freeze, violations, details | Roster view: click-to-swap days, Insert, Append, Delete empty week, Freeze, Violations | ✅ |

## Reports

| Plan Control | Simplex Planner | |
|---|---|---|
| Compare Flights | Reports → Compare → Flights (matched / changed / new / gone) | ✅ |
| Compare Tasks (NP/NP, NP/SP, SP/NP, SP/SP) | Reports → Compare → Tasks (any workload or plan against any other) | ✅ |
| Compare Shifts | Reports → Compare → Shifts | ✅ |
| Flights Without Task Rules | Flight report 08 | ✅ |
| Penalty Report | Shift report 04 | ✅ (earlier) |
| Shift Rule Violations | Shift report 10; batch `ExportShiftPlanRuleViolations` | ✅ |
| Manpower | Reports → Manpower | ✅ (earlier) |
| Export Workload Curve | Workload → Export curve | ✅ (earlier) |
| Flight / Shift / Shift Pattern / Task reports | Standard reports (flight 01–09, task 01–05, shift 00–11) | ✅ |
| Task Report per Flight / per Shift | Task report 04, Shift report 11 | ✅ |
| Multi-Flight Report | Task report 05 | ✅ |
| Smart View reports, ReportControl export | – | ➖ |

## View

| Plan Control | Simplex Planner | |
|---|---|---|
| Zoom in/out, Zoom to fit, 24 hours | − / + , 24h, Fit | ✅ |
| Go to day / rotate days | day buttons Mo–Su | ✅ |
| Go to max. peak (first / previous / next / last) | ⇤pk ‹pk pk› | ✅ |
| Sort shift rows (start, end, type, …) | Sort: start / end / shift type / qualification / tasks / crew / kind | ✅ |
| Cell format (shift type / type & time / time & type) | Time / Shift type / Type & time | ✅ |
| Distances between locations / network points | Base Data → Distances (metres or travel minutes per resource type) | ✅ |
| Hard rule violation list, Selection list (F12) | Check dialog, status bar selection count | 🔁 |

## Batch commands

All commands of the Plan Control batch list that apply to staff planning are available
(`Scenario → Batch / Scripts` lists them with help). Selection files are replaced by filters
(`DeleteFlights airline=KTK ad=A`, `FreezeShifts kind=static`). `SystemCommand` is refused on
purpose.
