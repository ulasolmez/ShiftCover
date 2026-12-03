"""HTTP API for the Plan Control features of flightops / planops /
analysis / history / batch (registered on the main Flask app)."""
from __future__ import annotations

import copy
import io
import json
import os
import threading
import time
import traceback
import uuid

from flask import request, send_file

from . import analysis, batch, exports, flightops, history, planops, scenario, shiftplan
from .server import (DATA_DIR, JOBS, LOCK, SCN_DIR, STATE, _np, _plan, _summary, app, err, ok, scn,
                     touched)

HISTORY = os.path.join(DATA_DIR, "history.sqlite")
SCRIPT_DIR = os.path.join(DATA_DIR, "scripts")
UNDO = {}          # plan id -> {"undo": [...], "redo": [...]}
UNDO_DEPTH = 30


def _plan_json(p):
    return _np({**{k: v for k, v in p.items() if k != "demand"}, "curves": shiftplan.coverage_curves(p),
                "undo": len(UNDO.get(p["id"], {}).get("undo", [])),
                "redo": len(UNDO.get(p["id"], {}).get("redo", []))})


def push_undo(p):
    st = UNDO.setdefault(p["id"], {"undo": [], "redo": []})
    st["undo"].append(copy.deepcopy(p))
    del st["undo"][:-UNDO_DEPTH]
    st["redo"].clear()


# ── shift-plan edit actions (Edit Shifts / Edit Tasks / Planning) ─────────
def ext_edit(plan, s, action, d) -> bool:
    """Handle the planops actions; False = not ours (shiftplan.edit_plan)."""
    m = s["shift_model"]
    ids = d.get("ids")
    A = {
        "set_kind": lambda: planops.set_kind(plan, ids, d.get("kind", "normal")),
        "freeze": lambda: planops.freeze_shifts(plan, ids, d.get("frozen", True)),
        "drop_shift_tasks": lambda: planops.drop_tasks_from_shifts(plan, ids),
        "copy_shifts": lambda: planops.copy_shifts(plan, ids, d.get("days") or [1]),
        "change_multiple": lambda: planops.change_multiple(plan, ids, d, m),
        "set_break": lambda: planops.set_break(plan, d["id"], d.get("start"), d.get("end"), d.get("paid", False)),
        "combine_crew": lambda: planops.combine_crew(plan, ids),
        "crew_lead": lambda: planops.set_crew_lead(plan, d["id"]),
        "remove_crew": lambda: planops.remove_crew(plan, ids),
        "clear_staff": lambda: planops.clear_staff(plan, ids),
        "create_task": lambda: planops.create_task(plan, d),
        "delete_tasks": lambda: planops.delete_tasks(plan, ids),
        "drop_tasks": lambda: planops.drop_tasks(plan, ids),
        "freeze_tasks": lambda: planops.freeze_tasks(plan, ids, d.get("frozen", True)),
        "copy_tasks": lambda: planops.copy_tasks(plan, ids or [], d.get("days") or [1]),
        "split_task": lambda: planops.split_task(plan, d["id"], d["at"]),
        "join_tasks": lambda: planops.join_tasks(plan, ids or []),
        "reassign": lambda: planops.reassign(plan, m, d.get("exact", True), int(d.get("time_limit", 20)),
                                             d.get("breaks", True)),
        "fill": lambda: planops.reassign(plan, m, only_unassigned=True),
        "resolve": lambda: planops.resolve(plan, planops.check(plan, m)),
        "reserve": lambda: planops.create_reserve_shifts(plan, s, float(d.get("pct", 5)), int(d.get("day_from", 0)),
                                                         int(d.get("day_to", 6)), d.get("qual") or None),
        "remove_reserve": lambda: _drop_kind(plan, "reserve"),
        "extra": lambda: planops.calculate_extra_shifts(plan),
        "apply_static": lambda: planops.apply_static_shifts(plan, s),
        "load_previous": lambda: planops.load_previous(plan, _plan(d["plan"])),
        "unload_previous": lambda: planops.unload_previous(plan),
        "to_curve": lambda: planops.to_curve_based(plan),
        "to_task": lambda: planops.to_task_based(plan, s),
        "import_workload": lambda: planops.import_workload(plan, s),
        "build_class": lambda: planops.build_shift_class(s, plan, d.get("name") or plan["name"], ids and
                                                         [x["code"] for x in plan["shifts"] if x["id"] in set(ids)]),
    }
    fn = A.get(action)
    if not fn:
        return False
    plan["_last_result"] = _np(fn()) if action not in ("create_task", "split_task", "join_tasks", "set_break") else None
    planops.finish(plan, s)
    return True


def _drop_kind(plan, kind):
    out = [x for x in plan["shifts"] if x.get("kind") == kind]
    for x in out:
        plan["unassigned"].extend(x["tasks"])
    plan["shifts"] = [x for x in plan["shifts"] if x.get("kind") != kind]
    return len(out)


@app.post("/api/plans/<pid>/undo")
def api_undo(pid):
    with LOCK:
        st = UNDO.get(pid) or {"undo": [], "redo": []}
        if not st["undo"]:
            return err("Nothing to undo.")
        lst = scn()["plans"]
        i = next(k for k, p in enumerate(lst) if p["id"] == pid)
        st["redo"].append(copy.deepcopy(lst[i]))
        lst[i] = st["undo"].pop()
        touched()
        return ok(plan=_plan_json(lst[i]))


@app.post("/api/plans/<pid>/redo")
def api_redo(pid):
    with LOCK:
        st = UNDO.get(pid) or {"undo": [], "redo": []}
        if not st["redo"]:
            return err("Nothing to redo.")
        lst = scn()["plans"]
        i = next(k for k, p in enumerate(lst) if p["id"] == pid)
        st["undo"].append(copy.deepcopy(lst[i]))
        lst[i] = st["redo"].pop()
        touched()
        return ok(plan=_plan_json(lst[i]))


@app.get("/api/plans/<pid>/check")
def api_plan_check(pid):
    with LOCK:
        p = _plan(pid)
        return ok(issues=_np(planops.check(p, scn()["shift_model"], scn(), request.args.getlist("id") or None)))


@app.post("/api/plans/<pid>/import_roster")
def api_import_roster(pid):
    up = request.files["file"]
    tmp = os.path.join(DATA_DIR, "_upload_" + os.path.basename(up.filename))
    up.save(tmp)
    try:
        rows = batch._read_roster(tmp)
    finally:
        os.remove(tmp)
    with LOCK:
        p = _plan(pid)
        push_undo(p)
        n = planops.import_roster(p, rows, request.form.get("replace") == "1")
        if p.get("mode") == "task" and p["tasks"]:
            planops.reassign(p, scn()["shift_model"], True, 20)
        planops.finish(p, scn())
        touched()
        return ok(imported=n, plan=_plan_json(p))


# ── workload & shift-pattern editing ───────────────────────────────────────
@app.post("/api/workload/<rt>/edit")
def api_wl_edit(rt):
    from . import editors
    d = request.get_json(force=True) or {}
    with LOCK:
        wl = scn()["workloads"].get(rt)
        if not wl:
            return err("No workload for this resource type yet.")
        n = editors.edit_workload(wl, rt, int(d.get("day", 0)), d["start"], d["end"], int(d.get("delta", 1)),
                                  d.get("qual") or "")
        touched()
        return ok(changed=n, state=_np(_summary()))


@app.post("/api/workload/<rt>/restore")
def api_wl_restore(rt):
    from . import editors
    with LOCK:
        wl = scn()["workloads"].get(rt)
        if not wl:
            return err("No workload for this resource type yet.")
        n = editors.restore_workload(wl)
        touched()
        return ok(restored=n, state=_np(_summary()))


@app.get("/api/workload/<rt>/at")
def api_wl_at(rt):
    from . import editors
    with LOCK:
        wl = scn()["workloads"].get(rt)
        if not wl:
            return err("No workload for this resource type yet.")
        return ok(**_np(editors.workload_at(wl, int(request.args.get("t", 0)))))


@app.post("/api/plans/<pid>/roster/edit")
def api_roster_edit(pid):
    from . import editors
    d = request.get_json(force=True) or {}
    with LOCK:
        p = _plan(pid)
        if not p.get("roster"):
            return err("Build a roster first.")
        editors.roster_edit(p["roster"], d.get("action"), d)
        touched()
        return ok(roster=_np(p["roster"]))


@app.get("/api/plans/<pid>/roster/violations")
def api_roster_viol(pid):
    from . import editors
    with LOCK:
        p = _plan(pid)
        if not p.get("roster"):
            return err("Build a roster first.")
        return ok(violations=editors.roster_violations(p["roster"]))


# ── flights ────────────────────────────────────────────────────────────────
@app.post("/api/flights/edit")
def api_fl_edit():
    d = request.get_json(force=True) or {}
    a = d.get("action")
    ids = d.get("ids")
    with LOCK:
        s = scn()
        if a == "new":
            r = flightops.new_flight(s, d.get("data") or {})["id"]
        elif a == "update":
            r = flightops.update_flights(s, ids, d.get("data") or {})
        elif a == "delete":
            r = flightops.delete_flights(s, ids)
        elif a == "copy":
            r = flightops.copy_flights(s, ids, d.get("days") or [7])
        elif a in ("exclude", "include"):
            r = flightops.set_excluded(s, ids, a == "exclude")
        elif a == "join":
            flightops.join(s, ids[0], ids[1])
            r = 1
        elif a == "split":
            r = flightops.split(s, ids)
        elif a == "swap":
            flightops.swap_departures(s, ids[0], ids[1])
            r = 1
        elif a == "set_gt":
            r = flightops.set_default_ground_time(s, ids, d.get("minutes"))
        elif a == "restore":
            r = flightops.restore_load_data(s, ids)
        elif a == "sync":
            r = _sync_flights(s, d.get("rows") or [])
        else:
            return err(f"unknown action {a}")
        if d.get("clear_workload"):
            s["workloads"] = {}
        touched()
        return ok(result=r, state=_np(_summary()))


def _sync_flights(s, rows):
    """Apply an edited flight grid: new rows, changed rows, deleted rows."""
    have = {f["id"]: f for f in s["flights"]}
    seen, st = set(), {"new": 0, "changed": 0, "deleted": 0}
    for r in rows:
        fid = r.get("id")
        if fid and fid in have:
            seen.add(fid)
            f = have[fid]
            ch = {k: r[k] for k in flightops.EDITABLE if k in r and str(r[k]) != str(f.get(k, ""))}
            if ch:
                flightops.update_flights(s, [fid], ch)
                st["changed"] += 1
        elif any(str(r.get(k, "")).strip() for k in ("airline", "number")):
            g = flightops.new_flight(s, r)
            seen.add(g["id"])
            st["new"] += 1
    gone = [i for i in have if i not in seen]
    if gone:
        st["deleted"] = flightops.delete_flights(s, gone)
    return st


@app.put("/api/flight_rules")
def api_fl_rules():
    d = request.get_json(force=True) or {}
    with LOCK:
        fr = scn().setdefault("flight_rules", flightops.default_flight_rules())
        for k in ("defaults", "adjust", "groundtime", "default_gt"):
            if k in d:
                fr[k] = d[k]
        if "groundtime" in d or "default_gt" in d:
            flightops.apply_ground_times(scn())
        touched()
        return ok()


@app.post("/api/flights/apply_rules")
def api_fl_apply():
    d = request.get_json(force=True) or {}
    k = d.get("kind")
    with LOCK:
        s = scn()
        fr = s["flight_rules"]
        if k == "defaults":
            st = flightops.apply_defaults(s, fr.get("defaults", []), d.get("ids"), bool(d.get("overwrite")))
        elif k == "adjust":
            st = flightops.apply_adjustments(s, fr.get("adjust", []), d.get("ids"))
        elif k == "groundtime":
            st = {"single_legs": flightops.apply_ground_times(s)}
        else:
            return err("unknown rule kind")
        touched()
        return ok(stats=st, state=_np(_summary()))


@app.post("/api/flight_filters/activate")
def api_flf_act():
    d = request.get_json(force=True) or {}
    with LOCK:
        s = scn()
        s["active_filter"] = d.get("name") or None
        n = len(flightops.planning_flights(s))
        touched()
        return ok(planning_flights=n, state=_np(_summary()))


@app.get("/api/flights/check")
def api_fl_check():
    with LOCK:
        return ok(issues=flightops.check_schedule(scn()))


@app.get("/api/flights/export")
def api_fl_export():
    fmt = request.args.get("fmt", "inform")
    with LOCK:
        s = scn()
        if fmt == "csv":
            keep = ("date", "time", "fno", "airline", "number", "ad", "ftype", "htype", "actype", "routing",
                    "seats", "pax", "partner", "gt", "excluded")
            lines = [";".join(keep)] + [";".join(str(f.get(k) if f.get(k) is not None else "") for k in keep)
                                        for f in sorted(s["flights"], key=lambda x: x["t"])]
            b, name = ("\r\n".join(lines) + "\r\n").encode("utf-8-sig"), f"flights_{s['name']}.csv"
        else:
            b, name = flightops.export_inform(s["flights"]).encode("utf-8"), f"flights_{s['name']}.txt"
    return send_file(io.BytesIO(b), as_attachment=True, download_name=name.replace(" ", "_"))


@app.post("/api/flights/from_file")
def api_fl_from():
    up = request.files["file"]
    mode = request.form.get("mode", "replace")
    target = request.form.get("target", "schedule")
    fls = flightops.flights_from_file(up.read(), up.filename)
    with LOCK:
        s = scn()
        if target == "reference":
            from .flights import prepare
            s["ref_flights"] = prepare([{k: v for k, v in f.items()} for f in fls],
                                       s["week_start"]) if fls else []
            s["ref_source"] = up.filename
            n = len(fls)
        else:
            n = flightops.get_schedule_from(s, fls, mode)
            s["workloads"] = {}
        touched()
        return ok(n=n, state=_np(_summary()))


@app.get("/api/flights/compare")
def api_fl_compare():
    with LOCK:
        s = scn()
        ref = s.get("ref_flights") or []
        if not ref:
            return err("Load a reference flight schedule first.")
        res = flightops.compare_schedules(s["flights"], copy.deepcopy(ref), request.args.get("key", "flight_weekday"))
        res["source"] = s.get("ref_source", "")
        return ok(**_np(res))


@app.post("/api/flights/reference/snapshot")
def api_fl_snapshot():
    with LOCK:
        s = scn()
        s["ref_flights"] = copy.deepcopy(s["flights"])
        s["ref_source"] = f"snapshot of {s.get('flight_source') or 'current schedule'}"
        touched()
        return ok(n=len(s["ref_flights"]))


@app.put("/api/import_columns")
def api_import_cols():
    with LOCK:
        scn()["import_columns"] = (request.get_json(force=True) or {}).get("columns") or None
        touched()
        return ok()


@app.put("/api/shiftmodel_ext")
def api_shiftmodel_ext():
    d = request.get_json(force=True) or {}
    with LOCK:
        sm = scn()["shift_model"]
        for k in ("static_shifts", "surcharges", "cost_rate"):
            if k in d:
                sm[k] = d[k]
        touched()
        return ok(warnings=analysis.check_surcharges(sm.get("surcharges", [])))


# ── analysis / comparisons ────────────────────────────────────────────────
def _analysis(kind, a):
    s = scn()
    if kind == "task_compare":
        def tasks_of(ref):
            if ref.startswith("plan:"):
                p = _plan(ref[5:])
                return p.get("tasks", []), p["name"]
            return (s["workloads"].get(ref) or {}).get("tasks") or [], f"workload {ref}"
        cur, cn = tasks_of(a.get("cur", ""))
        ref, rn = tasks_of(a.get("ref", ""))
        return analysis.compare_tasks(cur, ref, a.get("by", "desc"), cn, rn)
    if kind == "shift_compare":
        return analysis.compare_shifts(_plan(a["cur"]), _plan(a["ref"]))
    if kind == "history":
        return history.trend(HISTORY, a.get("rt"))
    raise KeyError(kind)


@app.get("/api/analysis/<kind>")
def api_analysis(kind):
    with LOCK:
        rep = _np(_analysis(kind, request.args))
    if request.args.get("xlsx"):
        return send_file(io.BytesIO(exports.report_xlsx([rep])), as_attachment=True,
                         download_name=f"{rep['title'][:40].replace(' ', '_').replace(':', '')}.xlsx")
    return ok(report=rep)


# ── historical database ───────────────────────────────────────────────────
@app.post("/api/history/export")
def api_hist_export():
    d = request.get_json(force=True) or {}
    with LOCK:
        ids = history.export(HISTORY, scn(), d.get("plans") or None, d.get("note", ""))
    return ok(ids=ids, path=HISTORY)


@app.get("/api/history")
def api_hist_list():
    return ok(rows=history.listing(HISTORY), path=HISTORY)


@app.post("/api/history/delete")
def api_hist_delete():
    ids = [int(x) for x in (request.get_json(force=True) or {}).get("ids", [])]
    return ok(deleted=history.delete(HISTORY, ids) if ids else 0)


# ── scenario files ────────────────────────────────────────────────────────
def _safe(name):
    name = os.path.basename(name or "")
    if not name.endswith(".simplex"):
        name += ".simplex"
    return os.path.join(SCN_DIR, name)


@app.post("/api/scenario/rename")
def api_scn_rename():
    d = request.get_json(force=True) or {}
    a, b = _safe(d.get("file")), _safe(d.get("new"))
    if not os.path.exists(a):
        return err("Scenario not found")
    if os.path.exists(b):
        return err("A scenario with that name exists")
    os.replace(a, b)
    with LOCK:
        if STATE.get("file") == os.path.basename(a):
            STATE["file"] = os.path.basename(b)
    return ok(file=os.path.basename(b))


@app.post("/api/scenario/delete")
def api_scn_delete():
    d = request.get_json(force=True) or {}
    a = _safe(d.get("file"))
    if not os.path.exists(a):
        return err("Scenario not found")
    with LOCK:
        if STATE.get("file") == os.path.basename(a):
            return err("Close the scenario before deleting it (open another one).")
    trash = os.path.join(SCN_DIR, "_deleted")
    os.makedirs(trash, exist_ok=True)
    os.replace(a, os.path.join(trash, os.path.basename(a)))
    return ok(moved_to=trash)


# ── traffic network distances ─────────────────────────────────────────────
@app.get("/api/network/distances")
def api_net_dist():
    from . import travel
    with LOCK:
        net = scn()["basedata"].get("network")
        if not net or not net.get("points"):
            return err("No traffic network in the base data (import a base data .mdb with Traffic Network Points).")
        idx, d = travel.distance_matrix(net)
        names = list(idx)[:120]
        rt = request.args.get("rt")
        tt = travel.TravelTimes(net, rt) if rt else None
    rows = []
    for i, a in enumerate(names):
        rows.append([a] + [("" if d[i][j] == float("inf") else (round(tt(a, b), 1) if tt else round(float(d[i][j]))))
                           for j, b in enumerate(names)])
    return ok(report={"title": "Distance Matrix" + (f" — travel minutes {rt}" if rt else " — metres"),
                      "columns": ["From \\ To"] + names, "rows": rows, "notes": f"{len(names)} network points"})


# ── batch / script center ─────────────────────────────────────────────────
def _scripts():
    os.makedirs(SCRIPT_DIR, exist_ok=True)
    out = {}
    for f in sorted(os.listdir(SCRIPT_DIR)):
        if f.endswith(".txt"):
            with open(os.path.join(SCRIPT_DIR, f), encoding="utf-8") as fh:
                out[f[:-4]] = fh.read()
    return out


@app.get("/api/batch/commands")
def api_batch_cmds():
    return ok(commands=batch.command_list(), scripts=_scripts(), folder=SCRIPT_DIR)


@app.put("/api/batch/scripts/<name>")
def api_batch_save(name):
    name = "".join(c for c in name if c.isalnum() or c in " _-").strip() or "script"
    os.makedirs(SCRIPT_DIR, exist_ok=True)
    with open(os.path.join(SCRIPT_DIR, name + ".txt"), "w", encoding="utf-8") as fh:
        fh.write((request.get_json(force=True) or {}).get("text", ""))
    return ok(name=name)


@app.delete("/api/batch/scripts/<name>")
def api_batch_del(name):
    p = os.path.join(SCRIPT_DIR, os.path.basename(name) + ".txt")
    if os.path.exists(p):
        os.remove(p)
    return ok()


@app.post("/api/batch/check")
def api_batch_check():
    text = (request.get_json(force=True) or {}).get("text", "")
    with LOCK:
        r = batch.Runner(scn=scn(), base_dir=SCRIPT_DIR, scenario_dir=SCN_DIR, history_path=HISTORY)
    return ok(problems=r.check(text))


@app.post("/api/batch/run")
def api_batch_run():
    d = request.get_json(force=True) or {}
    text = d.get("text", "")
    job = uuid.uuid4().hex[:10]
    JOBS[job] = {"status": "running", "log": [], "plan": None, "error": None, "started": time.time()}

    def run():
        with LOCK:
            start = copy.deepcopy(scn())
            file0 = STATE.get("file")
        r = batch.Runner(scn=start, base_dir=SCRIPT_DIR, scenario_dir=SCN_DIR, history_path=HISTORY,
                         log=JOBS[job]["log"].append, scripts=_scripts())
        r.file = os.path.join(SCN_DIR, file0) if file0 else None
        try:
            r.run_text(text, d.get("name") or "script")
            r.log(f"Done. {len(r.outputs)} file(s) written.")
            if r.scn is not None and d.get("adopt", True):
                with LOCK:
                    STATE["scn"] = r.scn
                    STATE["file"] = os.path.basename(r.file) if r.file else None
                    touched()
            JOBS[job].update(status="done", plan=r.plan_id, outputs=r.outputs)
        except Exception as e:
            traceback.print_exc()
            r.log(f"ERROR {e}")
            JOBS[job].update(status="error", error=str(e))

    threading.Thread(target=run, daemon=True).start()
    return ok(job=job)
