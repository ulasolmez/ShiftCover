"""Simplex Planner — local web server (Flask).

Runs on the planner's own PC; the browser is only the screen.  All data
stays in the scenario file.  Start with ``python -m planner`` (or run.py /
the packaged exe).
"""
from __future__ import annotations

import copy
import datetime as dt
import io
import os
import threading
import time
import traceback
import uuid

import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory

from . import basedata, exports, flights as fl, reports, scenario, shiftplan, workload

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("SIMPLEX_DATA", os.path.join(os.path.expanduser("~"), "SimplexPlanner"))
SCN_DIR = os.path.join(DATA_DIR, "scenarios")
AUTOSAVE = os.path.join(DATA_DIR, "_last_session.simplex")

app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
LOCK = threading.RLock()
STATE = {"scn": None, "file": None, "dirty": False}
JOBS = {}


def scn():
    if STATE["scn"] is None:
        if os.path.exists(AUTOSAVE):
            try:
                STATE["scn"] = scenario.load(AUTOSAVE)
                STATE["file"] = STATE["scn"].get("_file")
            except Exception:
                STATE["scn"] = scenario.new_scenario()
        else:
            STATE["scn"] = scenario.new_scenario()
    return STATE["scn"]


def touched():
    STATE["dirty"] = True
    threading.Thread(target=_autosave, daemon=True).start()


def _autosave():
    with LOCK:
        try:
            s = STATE["scn"]
            s["_file"] = STATE["file"]
            scenario.save(s, AUTOSAVE)
        except Exception:
            traceback.print_exc()


def ok(**kw):
    return jsonify({"ok": True, **kw})


def err(msg, code=400):
    return jsonify({"ok": False, "error": str(msg)}), code


@app.errorhandler(Exception)
def _err(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return err(e.description, e.code)
    traceback.print_exc()
    return err(e, 500)


@app.get("/favicon.ico")
def favicon():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect width="16" height="16" rx="3" '
           'fill="#0b4f8a"/><path d="M3 11h4V7h3V4h3" stroke="#7dd3fc" stroke-width="2" fill="none"/></svg>')
    return app.response_class(svg, mimetype="image/svg+xml")


def _np(o):
    if isinstance(o, dict):
        return {k: _np(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_np(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# ── pages ───────────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


# ── scenario ────────────────────────────────────────────────────────────────
def _summary():
    s = scn()
    bd = s["basedata"]
    rts = sorted({r["code"] for r in bd.get("resource_types", [])} |
                 {r.get("rt") for k in ("static", "single", "multi") for r in s["rules"].get(k, [])
                  if r.get("rt")} | set(s["workloads"].keys()))
    return {
        "name": s["name"], "file": STATE["file"], "dirty": STATE["dirty"],
        "week_start": s["week_start"], "station": s.get("station", ""),
        "flight_source": s.get("flight_source", ""),
        "n_flights": len(s["flights"]), "n_week": sum(1 for f in s["flights"] if f.get("in_week")),
        "basedata": {"source": bd.get("source", ""), "name": bd.get("name", ""),
                     "version": bd.get("version", ""),
                     "counts": {k: len(bd.get(k, [])) for k, _ in basedata.BASEDATA_TABLES}},
        "resource_types": rts,
        "qualifications": sorted({q["code"] for q in bd.get("qualifications", [])} |
                                 {r.get("qual") for k in ("static", "single", "multi")
                                  for r in s["rules"].get(k, []) if r.get("qual")}),
        "workloads": {rt: {"tasks": len(w.get("tasks") or []), "source": w.get("source", "rules"),
                           "created": w.get("created", ""),
                           "hours": round(float(sum(np.asarray(c).sum() for c in _wl_curves(w).values())) / 12, 1),
                           "peak": int(max((np.asarray(sum(_wl_curves(w).values())).max(),), default=0))
                           if _wl_curves(w) else 0}
                      for rt, w in s["workloads"].items()},
        "plans": [{"id": p["id"], "name": p["name"], "rt": p["rt"], "mode": p["mode"],
                   "created": p["created"], "kpi": p.get("kpi", {}), "status": p.get("status")}
                  for p in s["plans"]],
        "rules": s["rules"], "shift_model": s["shift_model"], "manpower": s["manpower"],
        "flight_filters": s.get("flight_filters", []),
        "presplit": s.get("presplit"),
        "mf": {k: len(v) for k, v in (bd.get("mf") or {}).items() if isinstance(v, (list, dict))},
        "network": {"points": len((bd.get("network") or {}).get("points") or []),
                    "stands": len((bd.get("network") or {}).get("stand_point") or {})},
        "n_linked": sum(1 for f in s["flights"] if f.get("partner")),
        "n_excluded": sum(1 for f in s["flights"] if f.get("excluded")),
        "active_filter": s.get("active_filter"),
        "flight_rules": s.get("flight_rules"),
        "import_columns": s.get("import_columns"),
        "ref_flights": len(s.get("ref_flights") or []), "ref_source": s.get("ref_source", ""),
    }


def _wl_curves(w):
    if w.get("tasks"):
        return {"ALL": workload.curve(w["tasks"])}
    return {k: np.asarray(v) for k, v in (w.get("curves") or {}).items()}


@app.get("/api/state")
def api_state():
    with LOCK:
        return ok(state=_np(_summary()))


@app.post("/api/scenario/new")
def api_new():
    with LOCK:
        d = request.get_json(force=True) or {}
        old = scn()
        s = scenario.new_scenario(d.get("name") or "Untitled")
        if d.get("keep_basedata"):
            s["basedata"] = old["basedata"]
        STATE.update(scn=s, file=None, dirty=False)
        touched()
        return ok(state=_np(_summary()))


@app.get("/api/scenario/list")
def api_list():
    os.makedirs(SCN_DIR, exist_ok=True)
    files = []
    for f in sorted(os.listdir(SCN_DIR)):
        if f.endswith(".simplex"):
            p = os.path.join(SCN_DIR, f)
            files.append({"file": f, "size": os.path.getsize(p),
                          "modified": dt.datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="minutes")})
    return ok(files=files, folder=SCN_DIR)


@app.post("/api/scenario/open")
def api_open():
    with LOCK:
        if "file" in request.files:
            up = request.files["file"]
            path = os.path.join(SCN_DIR, os.path.basename(up.filename))
            os.makedirs(SCN_DIR, exist_ok=True)
            up.save(path)
        else:
            path = os.path.join(SCN_DIR, os.path.basename((request.get_json(force=True) or {})["file"]))
        STATE.update(scn=scenario.load(path), file=os.path.basename(path), dirty=False)
        touched()
        return ok(state=_np(_summary()))


@app.post("/api/scenario/save")
def api_save():
    with LOCK:
        d = request.get_json(force=True) or {}
        if d.get("name"):
            scn()["name"] = d["name"]
        name = d.get("file") or STATE["file"] or (scn()["name"] or "Untitled")
        if not name.endswith(".simplex"):
            name += ".simplex"
        name = "".join(c for c in name if c not in '\\/:*?"<>|')
        scenario.save(scn(), os.path.join(SCN_DIR, name))
        STATE.update(file=name, dirty=False)
        _autosave()
        return ok(file=name, folder=SCN_DIR)


@app.get("/api/scenario/download")
def api_download():
    with LOCK:
        bio = io.BytesIO()
        tmp = os.path.join(DATA_DIR, "_download.simplex")
        scenario.save(scn(), tmp)
        with open(tmp, "rb") as fh:
            bio.write(fh.read())
        bio.seek(0)
        return send_file(bio, as_attachment=True, download_name=f"{scn()['name'] or 'scenario'}.simplex")


@app.post("/api/scenario/settings")
def api_settings():
    with LOCK:
        d = request.get_json(force=True) or {}
        s = scn()
        if "name" in d:
            s["name"] = d["name"]
        if "station" in d:
            s["station"] = d["station"]
        if d.get("week_start") and d["week_start"] != s["week_start"]:
            ws = dt.date.fromisoformat(d["week_start"])
            ws = ws - dt.timedelta(days=ws.weekday())
            scenario.set_week_start(s, ws.isoformat())
            s["workloads"] = {}
        touched()
        return ok(state=_np(_summary()))


# ── base data ───────────────────────────────────────────────────────────────
@app.post("/api/basedata/import")
def api_bd_import():
    up = request.files["file"]
    tmp = os.path.join(DATA_DIR, "_upload_" + os.path.basename(up.filename))
    os.makedirs(DATA_DIR, exist_ok=True)
    up.save(tmp)
    try:
        bd = basedata.import_mdb(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    bd["source"] = up.filename
    with LOCK:
        if scn()["basedata"].get("fn_groups_text"):
            bd["fn_groups_text"] = scn()["basedata"]["fn_groups_text"]
        scn()["basedata"] = bd
        touched()
        return ok(state=_np(_summary()))


@app.get("/api/basedata/<key>")
def api_bd_table(key):
    with LOCK:
        return ok(rows=scn()["basedata"].get(key, []))


@app.put("/api/basedata/<key>")
def api_bd_put(key):
    with LOCK:
        scn()["basedata"][key] = (request.get_json(force=True) or {}).get("rows", [])
        touched()
        return ok()


# ── flights ─────────────────────────────────────────────────────────────────
@app.post("/api/flights/import")
def api_fl_import():
    up = request.files["file"]
    raw = up.read()
    for enc in ("utf-8", "cp1254", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    with LOCK:
        s = scn()
        scenario.load_flights(s, text, up.filename, request.form.get("week_start") or None)
        s["workloads"] = {}
        touched()
        return ok(state=_np(_summary()))


@app.get("/api/flights")
def api_flights():
    with LOCK:
        s = scn()
        keep = ("id", "date", "time", "fno", "airline", "number", "suffix", "ad", "ftype", "htype", "actype",
                "routing", "seats", "pax", "partner", "gt", "day", "t", "in_week", "excluded", "def_gt",
                "manual", "remark", "orig")
        return ok(flights=[{k: f.get(k) for k in keep} for f in s["flights"]])


@app.get("/api/flights/gantt")
def api_fl_gantt():
    with LOCK:
        s = scn()
        rots = [r for r in fl.rotations(s["flights"]) if -1440 < r["e"] and r["s"] < 8 * 1440]
        n = fl.assign_lanes(rots)
        return ok(items=rots, lanes=n)


@app.put("/api/flight_filters")
def api_fl_filters():
    with LOCK:
        scn()["flight_filters"] = (request.get_json(force=True) or {}).get("filters", [])
        touched()
        return ok()


@app.post("/api/flights/autojoin")
def api_fl_autojoin():
    d = request.get_json(force=True) or {}
    with LOCK:
        s = scn()
        n = fl.auto_join(s["flights"], int(d.get("min_gt", 25)), int(d.get("max_gt", 300)),
                         tuple(d.get("criteria") or ("airline", "actype")))
        from .flightops import apply_ground_times
        apply_ground_times(s)
        s["workloads"] = {}
        touched()
        return ok(joined=n, state=_np(_summary()))


# ── Plan Control multi-flight base data ─────────────────────────────────────
@app.get("/api/mf")
def api_mf_get():
    from . import mfdemand
    with LOCK:
        mf = scn()["basedata"].get("mf") or {"markets": [], "service_times": [], "queue_lengths": [],
                                              "occupations": [], "team_sizes": [], "deductions": [],
                                              "profiles": {}}
        return ok(mf={**mf, "profiles_text": mfdemand.format_profiles(mf.get("profiles") or {})})


@app.put("/api/mf")
def api_mf_put():
    from . import mfdemand
    d = request.get_json(force=True) or {}
    with LOCK:
        bd = scn()["basedata"]
        mf = bd.get("mf") or {}
        for k in ("markets", "service_times", "queue_lengths", "occupations", "team_sizes", "deductions"):
            if k in d:
                mf[k] = d[k]
        if "profiles_text" in d:
            mf["profiles"] = mfdemand.parse_profiles(d["profiles_text"])
        bd["mf"] = mf
        touched()
        return ok(profiles=len(mf.get("profiles") or {}))


@app.put("/api/presplit")
def api_presplit():
    with LOCK:
        scn()["presplit"] = request.get_json(force=True) or {}
        touched()
        return ok()


# ── model ───────────────────────────────────────────────────────────────────
@app.put("/api/rules/<kind>")
def api_rules(kind):
    if kind not in ("static", "single", "multi", "curve"):
        return err("unknown rule kind")
    with LOCK:
        rows = (request.get_json(force=True) or {}).get("rows", [])
        for i, r in enumerate(rows, 1):
            r.setdefault("id", i)
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids):
            for i, r in enumerate(rows, 1):
                r["id"] = i
        scn()["rules"][kind] = rows
        touched()
        return ok()


@app.put("/api/shiftmodel")
def api_shiftmodel():
    with LOCK:
        d = request.get_json(force=True) or {}
        sm = scn()["shift_model"]
        for k in ("shift_types", "break_rules", "shift_classes", "shift_rules", "penalties",
                  "shift_restrictions", "headcount_rules", "fulltime_min_hours", "static_shifts",
                  "surcharges", "cost_rate"):
            if k in d:
                sm[k] = d[k]
        touched()
        return ok()


@app.post("/api/shiftmodel/autogenerate")
def api_autogen():
    d = request.get_json(force=True) or {}
    first, last = workload.hm(d.get("first", "00:00")), workload.hm(d.get("last", "23:30"))
    step = int(d.get("start_step", 30))
    lens = [int(x) for x in str(d.get("lengths", "480,510,540")).split(",") if x.strip()]
    with LOCK:
        sm = scn()["shift_model"]
        have = {t["code"] for t in sm["shift_types"]}
        added = 0
        for st in range(first, last + 1, step):
            for ln in lens:
                code = shiftplan.code_for(st, ln)
                if code in have:
                    continue
                e = (st + ln) % 1440
                sm["shift_types"].append({"code": code, "desc": code, "start": workload.fmt_hm(st),
                                          "end": workload.fmt_hm(e), "break_rule": d.get("break_rule", "*"),
                                          "fulltime": True, "rt": d.get("rt", "*"), "active": True})
                have.add(code)
                added += 1
        touched()
        return ok(added=added)


@app.put("/api/manpower")
def api_manpower():
    with LOCK:
        scn()["manpower"].update(request.get_json(force=True) or {})
        touched()
        return ok()


# ── workload ────────────────────────────────────────────────────────────────
@app.post("/api/workload/calc")
def api_wl_calc():
    d = request.get_json(force=True) or {}
    rts = d.get("rts") or []
    with LOCK:
        s = scn()
        if not s["flights"] and not s["rules"].get("static"):
            return err("Import a flight schedule first.")
        t0 = time.time()
        msgs = []
        opts = dict(d.get("options") or {})
        if opts.get("presplit") is True:
            opts["presplit"] = s.get("presplit")
        opts["log"] = msgs.append
        out = workload.calculate(s, rts, opts)
        opts.pop("log", None)
        mf_report = opts.pop("mf_report", [])
        now = dt.datetime.now().isoformat(timespec="seconds")
        for rt in rts:
            if opts.get("delete_existing", True) or rt not in s["workloads"]:
                s["workloads"][rt] = {"tasks": out.get(rt, []), "source": "rules", "created": now,
                                      "options": opts,
                                      "mf_report": [r for r in mf_report if r["rt"] == rt]}
        touched()
        return ok(state=_np(_summary()), secs=round(time.time() - t0, 2),
                  counts={rt: len(out.get(rt, [])) for rt in rts}, log=msgs, mf_report=mf_report)


@app.get("/api/workload/<rt>")
def api_wl_get(rt):
    with LOCK:
        w = scn()["workloads"].get(rt)
        if not w:
            return err("No workload for this resource type yet.", 404)
        tasks = w.get("tasks") or []
        items = [dict(t) for t in tasks]
        n = fl.assign_lanes(items, gap=0) if items else 0
        by = request.args.get("by", "qual")
        cv = workload.curve(tasks, by) if tasks else {k: np.asarray(v) for k, v in (w.get("curves") or {}).items()}
        return ok(tasks=_np(items), lanes=n, curves=_np({k: v.tolist() for k, v in cv.items()}),
                  summary=_np(workload.task_summary(tasks)) if tasks else [])


@app.post("/api/workload/import")
def api_wl_import():
    import groundstar_import as gi
    rt = request.form.get("rt") or "IMPORTED"
    files = request.files.getlist("file")
    curves = {}
    with LOCK:
        ws = dt.datetime.fromisoformat(scn()["week_start"])
    meta = []
    for up in files:
        data = up.read()
        wf = gi.read_workload_file(type("F", (), {"name": up.filename,
                                                  "getvalue": lambda self, d=data: d,
                                                  "read": lambda self, d=data: d})())
        std = [c for c in wf.curves if c.role in ("Standard", "Plain")] or wf.curves[:1]
        for c in std:
            arr = gi.curve_week(c, ws if wf.kind == "groundstar" else None)
            curves[c.name] = (np.asarray(curves.get(c.name, 0)) + arr).tolist()
        meta.append({"file": up.filename, "kind": wf.kind, "curves": [c.name for c in std],
                     "warnings": wf.warnings, "resource_type": wf.meta.get("Resource Type")})
    with LOCK:
        scn()["workloads"][rt] = {"tasks": [], "curves": curves, "source": "curve import",
                                  "created": dt.datetime.now().isoformat(timespec="seconds")}
        touched()
        return ok(state=_np(_summary()), files=meta)


@app.get("/api/workload/<rt>/export.xlsx")
def api_wl_export(rt):
    with LOCK:
        b = exports.workload_curve_xlsx(scn(), rt, request.args.get("by", "qual") or None,
                                        request.args.get("sod", "00:00"),
                                        int(request.args.get("step", 5)))
    return send_file(io.BytesIO(b), as_attachment=True, download_name=f"workload_{rt}.xlsx")


# ── shift planning ──────────────────────────────────────────────────────────
def _plan(pid):
    p = next((p for p in scn()["plans"] if p["id"] == pid), None)
    if p is None:
        raise KeyError(f"plan {pid} not found")
    return p


@app.post("/api/plans/create")
def api_plan_create():
    o = request.get_json(force=True) or {}
    job = uuid.uuid4().hex[:10]
    JOBS[job] = {"status": "running", "log": [], "plan": None, "error": None, "started": time.time()}

    def run():
        try:
            with LOCK:
                snap = {"workloads": copy.deepcopy({o["rt"]: scn()["workloads"].get(o["rt"])}),
                        "shift_model": copy.deepcopy(scn()["shift_model"]),
                        "manpower": dict(scn()["manpower"]),
                        "rules": {"curve": copy.deepcopy(scn()["rules"].get("curve") or [])},
                        "basedata": {"network": scn()["basedata"].get("network")},
                        "week_start": scn()["week_start"],
                        "plans": [p for p in scn()["plans"] if p["id"] in
                                  (o.get("replan_from"), o.get("previous_plan"), o.get("reference_plan"))]}
            plan = shiftplan.create_plan(snap, o, log=lambda m: JOBS[job]["log"].append(
                f"{time.time() - JOBS[job]['started']:6.1f}s  {m}"))
            with LOCK:
                scn()["plans"].append(plan)
                touched()
            JOBS[job].update(status="done", plan=plan["id"])
        except Exception as e:
            traceback.print_exc()
            JOBS[job].update(status="error", error=str(e))

    threading.Thread(target=run, daemon=True).start()
    return ok(job=job)


@app.get("/api/jobs/<job>")
def api_job(job):
    j = JOBS.get(job)
    if not j:
        return err("unknown job", 404)
    return ok(status=j["status"], log=j["log"][-400:], plan=j["plan"], error=j["error"],
              elapsed=round(time.time() - j["started"], 1))


@app.post("/api/plans/empty")
def api_plan_empty():
    d = request.get_json(force=True) or {}
    with LOCK:
        p = shiftplan.empty_plan(scn(), d["rt"], d.get("name") or f"{d['rt']} manual plan")
        scn()["plans"].append(p)
        touched()
        return ok(id=p["id"], state=_np(_summary()))


@app.get("/api/plans/<pid>")
def api_plan_get(pid):
    from .server_ext import _plan_json
    with LOCK:
        return ok(plan=_plan_json(_plan(pid)))


@app.post("/api/plans/<pid>/edit")
def api_plan_edit(pid):
    d = request.get_json(force=True) or {}
    with LOCK:
        p = _plan(pid)
        from .server_ext import _plan_json, ext_edit, push_undo
        push_undo(p)
        try:
            if not ext_edit(p, scn(), d["action"], d.get("data") or {}):
                shiftplan.edit_plan(p, scn(), d["action"], d.get("data") or {})
        except (ValueError, KeyError, StopIteration) as e:
            from .server_ext import UNDO
            st = UNDO.get(pid)
            if st and st["undo"]:                       # nothing changed: restore and forget the step
                p.clear()
                p.update(st["undo"].pop())
            p["kpi"] = shiftplan.kpis(p, scn())
            touched()
            return err(e if str(e) else "Not found")
        touched()
        return ok(plan=_plan_json(p), result=p.pop("_last_result", None))


@app.post("/api/plans/<pid>/copy")
def api_plan_copy(pid):
    with LOCK:
        p = copy.deepcopy(_plan(pid))
        p["id"] = f"P{int(time.time() * 1000) % 10**9}"
        p["name"] = (request.get_json(force=True) or {}).get("name") or p["name"] + " (copy)"
        scn()["plans"].append(p)
        touched()
        return ok(id=p["id"], state=_np(_summary()))


@app.delete("/api/plans/<pid>")
def api_plan_delete(pid):
    with LOCK:
        scn()["plans"] = [p for p in scn()["plans"] if p["id"] != pid]
        touched()
        return ok(state=_np(_summary()))


@app.post("/api/plans/<pid>/roster")
def api_plan_roster(pid):
    from . import rosters
    o = request.get_json(force=True) or {}
    job = uuid.uuid4().hex[:10]
    JOBS[job] = {"status": "running", "log": [], "plan": pid, "error": None, "started": time.time()}

    def run():
        try:
            with LOCK:
                p = copy.deepcopy(_plan(pid))
            res = rosters.build_roster(p, o, log=lambda m: JOBS[job]["log"].append(
                f"{time.time() - JOBS[job]['started']:6.1f}s  {m}"))
            res["options"] = o
            with LOCK:
                _plan(pid)["roster"] = res
                touched()
            JOBS[job].update(status="done")
        except Exception as e:
            traceback.print_exc()
            JOBS[job].update(status="error", error=str(e))

    threading.Thread(target=run, daemon=True).start()
    return ok(job=job)


@app.get("/api/plans/<pid>/export/<kind>")
def api_plan_export(pid, kind):
    with LOCK:
        s, p = scn(), _plan(pid)
        if kind == "plan":
            b, name = exports.plan_xlsx(s, p), f"shiftplan_{p['name']}.xlsx"
        elif kind == "curve":
            b, name = exports.shift_curve_xlsx(s, p, request.args.get("sod", "00:00"),
                                               int(request.args.get("step", 5))), f"shiftcurve_{p['name']}.xlsx"
        elif kind == "manpower":
            b, name = exports.manpower_xlsx(s, p), f"manpower_{p['name']}.xlsx"
        elif kind == "reports":
            reps = [reports.shift_report(s, p, k) for k, _ in reports.shift_reports()]
            b, name = exports.report_xlsx(reps), f"reports_{p['name']}.xlsx"
        elif kind == "wfp_staffing":
            b, name = exports.wfp_staffing_level_csv(p, s["week_start"]), f"staffing_level_{p['name']}.csv"
        elif kind in ("roster", "wfp_roster"):
            if not p.get("roster"):
                return err("Build a roster for this plan first (Planning → Roster).")
            if kind == "roster":
                b, name = exports.roster_xlsx(p, p["roster"]), f"roster_{p['name']}.xlsx"
            else:
                name = f"modified_roster_{p['name']}.csv".replace(" ", "_")
                b = exports.wfp_modified_roster_csv(p, p["roster"], s["week_start"], base_name=name)
        else:
            return err("unknown export")
    return send_file(io.BytesIO(b), as_attachment=True, download_name=name.replace(" ", "_"))


# ── reports ─────────────────────────────────────────────────────────────────
@app.get("/api/reports/list")
def api_reports_list():
    return ok(flight=reports.flight_reports(), workload=reports.workload_reports(),
              shift=reports.shift_reports())


def _report():
    a = request.args
    kind, key = a.get("kind"), a.get("key")
    s = scn()
    if kind == "flight":
        return reports.flight_report(s, key)
    if kind == "workload":
        return reports.workload_report(s, a.get("rt"), key)
    if kind == "shift":
        return reports.shift_report(s, _plan(a.get("plan")), key)
    raise KeyError(kind)


@app.get("/api/reports")
def api_report():
    with LOCK:
        return ok(report=_np(_report()))


@app.get("/api/reports/xlsx")
def api_report_xlsx():
    with LOCK:
        rep = _np(_report())
    b = exports.report_xlsx([rep])
    return send_file(io.BytesIO(b), as_attachment=True,
                     download_name=f"{rep['title'][:40].replace(' ', '_')}.xlsx")


@app.get("/api/compare")
def api_compare():
    with LOCK:
        s = scn()
        rows = []
        for p in s["plans"]:
            k = p.get("kpi", {})
            mp = reports.manpower_calc(*reports.manpower_inputs(p).values(), s["manpower"])
            rows.append({"id": p["id"], "name": p["name"], "rt": p["rt"], "shifts": k.get("shifts"),
                         "types": k.get("types"), "paid_hours": k.get("paid_hours"),
                         "fte": k.get("fte"), "manpower": round(mp["PS"], 1),
                         "under_pct": k.get("under_pct"), "over_pct": k.get("over_pct"),
                         "unassigned": k.get("unassigned"), "utilization": k.get("utilization"),
                         "entries": k.get("entries_per_day"), "exits": k.get("exits_per_day")})
        return ok(rows=_np(rows))


def main(host="127.0.0.1", port=None, open_browser=True):
    import socket
    import webbrowser
    os.makedirs(SCN_DIR, exist_ok=True)
    if port is None:
        port = int(os.environ.get("SIMPLEX_PORT", 0)) or 8765
        with socket.socket() as sk:
            if sk.connect_ex((host, port)) == 0:          # taken: pick a free one
                with socket.socket() as s2:
                    s2.bind((host, 0))
                    port = s2.getsockname()[1]
    url = f"http://{host}:{port}/"
    print(f"Simplex Planner running at {url}  (data folder: {DATA_DIR})")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)


from . import server_ext  # noqa: E402,F401  (registers the Plan Control feature routes)

from . import gsimport  # noqa: E402  (GroundStar imports, settings and plan files)
gsimport.register(app)
