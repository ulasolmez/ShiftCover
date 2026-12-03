# Simplex Planner — Streamlit edition

Ground-handling workload and shift planner (GroundStar-style), running in Streamlit with
OR-Tools. Every planner feature has its own page, and everything can be imported and exported.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pages

| Section | Page | What it does |
|---|---|---|
| Scenario | Overview | Status of the scenario, quick-start checklist |
| | Scenario | `.simplex` files (open/save/download/upload), scenario settings, import column mapping, settings file, historical database |
| | Base data | **GroundStar `.mdb` import**, editable planner tables, every raw `.mdb` table, flight-number groups, distances, Excel export of all tables |
| Flights | Flights | Schedule import (Inform / CSV / Excel), flight list and actions, edit table, Gantt view, load data, ground times, filters, rotations, check, comparison |
| Model | Rules | Single-flight, static, multi-flight and curve rules; multi-flight demand tables; pre-splitting; GroundStar engage-rule import (CSV/TXT and GRule) |
| | Shift model | Shift types (with weekdays), static shifts, breaks, classes, shift rules, restrictions, head count, penalties, surcharges, manpower; GroundStar shift-type import |
| Workload | Workload | Calculate (all wizard options), import a curve, view curves/tasks/day Gantt, edit and export |
| Planning | Planning | Wizard → OR-Tools plan, empty plan, plan import (`.simplexplan`, `.pls`) |
| | Plan | Coverage, Gantt, shifts and tasks with every plan-control action, undo/redo, check/resolve, exports |
| | Roster | Build, view, swap/freeze/insert/delete/append, violations, exports |
| Reports | Reports / Compare | Flight, workload and shift reports with Excel export; plan comparison and historical trend |
| Automation | Batch | Batch scripts run on the scenario |

The sidebar has the resource-type selector, the open plan and the scenario download.

## GroundStar `.mdb` base data

Upload a station's base-data `.mdb` on **Base data → Import .mdb**. The importer keeps:

- **every table** as raw data (viewable and exportable on *All .mdb tables*);
- mapped planner tables: airlines, aircraft types and groups, stands, positions/distances,
  resource types (team size, colour), qualifications (with priority and substitutes), depots,
  flight-number groups, weekday groups, handling-type, flight-type and flight-function groups,
  engage-rule groups, flight modes, minimum ground times, managed stations.

Rule filters accept these group names directly (e.g. `htype = NO_MILITARY`, `weekdays = WEEKEND`,
`fn_group = AYZ ADRIYATIK`), plus negations (`not_airline`, `not_htype`, `not_service`,
`not_actype_group`).

The `.mdb` does **not** contain engage rules, shift types or break rules. Import those on the
Rules and Shift model pages from GroundStar exports (engage-rule CSV/TXT, GRule files,
shift-type lists) or from a saved settings file.

## Sessions and data

- Each browser session gets its own scenario. The session id is kept in the URL (`?sid=…`), so a
  page reload keeps your work for 24 hours. Download the `.simplex` file to keep it longer.
- `SIMPLEX_START_SCENARIO=/path/file.simplex` — scenario loaded into every new session.
- `SIMPLEX_DATA=/path` — folder for saved scenarios and the historical database.

## Deploying

- **Streamlit Community Cloud:** main file `app.py`, branch `simplex-streamlit`, Python 3.11+.
- **Docker:** `docker build -t simplex . && docker run -p 8501:8501 simplex`.

The previous curve-only app is kept as `app_curve_legacy.py`
(`streamlit run app_curve_legacy.py`). The Flask planner (`run_planner.py`) still works and
uses the same engine.

## Tests

```bash
python planner/tests/test_planner.py
python planner/tests/test_modules.py
python planner/tests/test_features.py
python planner/tests/test_streamlit_edition.py   # needs planner/sample/*.mdb and an Inform file
```
