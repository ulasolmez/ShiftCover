"""Historical database — *Export Scenario to Historical Database* and
*Administration of Exported Scenarios*.

Plan Control writes the shifts and tasks of a scenario's shift plans to a
central database so planners can follow key figures over seasons.  Here it
is one SQLite file next to the scenarios (no server needed).
"""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
from typing import List, Optional

from .shiftplan import paid_minutes

SCHEMA = """
create table if not exists exports(
  id integer primary key autoincrement, ts text, scenario text, station text, week_start text,
  plan text, rt text, mode text, shifts int, paid_hours real, fte real, under_pct real,
  over_pct real, unassigned int, tasks int, flights int, pax int, demand_hours real, note text);
create table if not exists shifts(export_id int, day int, start int, end int, code text, qual text,
  kind text, tasks int, paid_min int);
create table if not exists tasks(export_id int, day int, start int, end int, descr text, qual text,
  assigned int);
"""


def _db(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    c = sqlite3.connect(path)
    c.executescript(SCHEMA)
    return c


def export(path: str, scn: dict, plan_ids: Optional[List[str]] = None, note: str = "") -> List[int]:
    """Export the chosen (default: all) shift plans of the scenario.  As in
    Plan Control, only one plan per resource type may be exported at once."""
    plans = [p for p in scn["plans"] if plan_ids is None or p["id"] in plan_ids]
    rts = [p["rt"] for p in plans]
    dup = {r for r in rts if rts.count(r) > 1}
    if dup:
        raise ValueError("For the referenced resource types more than one shift plan exists "
                         f"({', '.join(sorted(dup))}). Choose one plan per resource type.")
    fl = [f for f in scn["flights"] if f.get("in_week")]
    ids = []
    with _db(path) as c:
        for p in plans:
            k = p.get("kpi", {})
            cur = c.execute(
                "insert into exports(ts, scenario, station, week_start, plan, rt, mode, shifts, paid_hours, fte,"
                " under_pct, over_pct, unassigned, tasks, flights, pax, demand_hours, note)"
                " values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (dt.datetime.now().isoformat(timespec="seconds"), scn["name"], scn.get("station", ""),
                 scn["week_start"], p["name"], p["rt"], p.get("mode"), k.get("shifts"), k.get("paid_hours"),
                 k.get("fte"), k.get("under_pct"), k.get("over_pct"), k.get("unassigned"),
                 len(p.get("tasks", [])), len(fl), sum(int(f.get("pax") or 0) for f in fl),
                 k.get("demand_hours"), note))
            eid = cur.lastrowid
            c.executemany("insert into shifts values(?,?,?,?,?,?,?,?,?)",
                          [(eid, s["day"], s["s"], s["e"], s["code"], s.get("qual"), s.get("kind", "normal"),
                            len(s["tasks"]), paid_minutes(s)) for s in p["shifts"]])
            on = {t for s in p["shifts"] for t in s["tasks"]}
            c.executemany("insert into tasks values(?,?,?,?,?,?,?)",
                          [(eid, int(t["s"] // 1440) % 7, t["s"], t["e"], t.get("desc"), t.get("qual"),
                            int(t["id"] in on)) for t in p.get("tasks", [])])
            ids.append(eid)
    return ids


def listing(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with _db(path) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("select * from exports order by week_start desc, id desc")]


def delete(path: str, ids: List[int]) -> int:
    with _db(path) as c:
        q = ",".join("?" * len(ids))
        c.execute(f"delete from shifts where export_id in ({q})", ids)
        c.execute(f"delete from tasks where export_id in ({q})", ids)
        return c.execute(f"delete from exports where id in ({q})", ids).rowcount


def trend(path: str, rt: Optional[str] = None) -> dict:
    rows = [r for r in listing(path) if not rt or r["rt"] == rt]
    rows.sort(key=lambda r: (r["week_start"], r["id"]))
    return {"title": "Historical database — key figures", "notes": f"{len(rows)} exported plan(s)",
            "columns": ["Week", "Scenario", "Plan", "RT", "Flights", "Pax", "Workload h", "Shifts", "Paid h", "FTE",
                        "Under %", "Unassigned", "Exported"],
            "rows": [[r["week_start"], r["scenario"], r["plan"], r["rt"], r["flights"], r["pax"], r["demand_hours"],
                      r["shifts"], r["paid_hours"], r["fte"], r["under_pct"], r["unassigned"], r["ts"]] for r in rows]}
