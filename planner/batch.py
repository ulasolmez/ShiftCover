"""Batch / script mode — Plan Control *Batch Editor*, *Script Center* and
``plancontrol.exe -batch`` (``PBBatchMgr``, ``PBBatchScript``,
``PlanControlBatchSyntax.xml``).

A script is a text file with one command per line::

    # weekly AYT run
    SetLogFile        C:/Simplex/logs/ayt.log
    OpenScenario      AYT_base.simplex
    LoadFlightScheduleFile  Inform_AYT_20260803_20260811.txt
    AutoJoinFlights   min=25 max=300
    ApplyDefaultLoadData overwrite=no
    StartWorkloadPlanning   RAMP OPS
    StartShiftPlanning      RAMP name="RAMP auto" quality=regular
    CreateReserveShifts     5
    ExportShiftPlanToRoster
    SaveScenarioAs    AYT_week32.simplex

Arguments are separated by blanks (quote values with blanks); ``key=value``
arguments are options.  Commands that work on "the selected or all"
objects take filters instead of Plan Control selection files, e.g.
``DeleteFlights airline=KTK ad=A`` or ``FreezeShifts kind=static``.

Run from the command line::

    python -m planner batch myscript.txt

``SystemCommand`` is not supported on purpose: a planning script never needs
to start other programs.
"""
from __future__ import annotations

import copy
import datetime as dt
import io
import json
import os
import shlex
import time
from typing import Callable, Dict, List, Optional

from . import analysis, exports, flightops, planops, reports, scenario, shiftplan, workload

COMMANDS: Dict[str, dict] = {}


def cmd(name, category, help_, args=""):
    def deco(fn):
        COMMANDS[name.lower()] = {"name": name, "category": category, "help": help_, "args": args, "fn": fn}
        return fn
    return deco


class BatchError(Exception):
    pass


def parse_line(line: str):
    line = line.strip()
    if not line or line.startswith("#") or line.startswith("//") or line.lower().startswith("<comment>"):
        return None
    try:
        parts = shlex.split(line, posix=True)
    except ValueError as e:
        raise BatchError(f"Cannot read line: {e}")
    name, rest = parts[0], parts[1:]
    args, opts = [], {}
    for p in rest:
        if "=" in p and not p.startswith("="):
            k, v = p.split("=", 1)
            opts[k.strip().lower()] = v
        else:
            args.append(p)
    return name, args, opts


def _yes(v, default=False):
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "y", "yes", "true", "on", "overwrite")


class Runner:
    def __init__(self, scn: Optional[dict] = None, base_dir: str = ".", scenario_dir: Optional[str] = None,
                 history_path: Optional[str] = None, log: Callable[[str], None] = print,
                 scripts: Optional[Dict[str, str]] = None):
        self.scn = scn
        self.file: Optional[str] = None
        self.base = os.path.abspath(base_dir)
        self.scn_dir = os.path.abspath(scenario_dir or base_dir)
        self.export_dir = self.scn_dir
        self.history = history_path or os.path.join(self.scn_dir, "history.sqlite")
        self._log = log
        self.logfile = None
        self.plan_id: Optional[str] = None
        self.pending: Optional[str] = None            # SetScenario
        self.pending_parts: Dict[str, dict] = {}      # GetTaskRules / GetShiftModel / GetSchedule
        self.scripts = scripts or {}
        self.outputs: List[str] = []
        self.depth = 0

    # ── plumbing ───────────────────────────────────────────────────────
    def log(self, msg):
        line = f"{dt.datetime.now():%H:%M:%S}  {msg}"
        self._log(line)
        if self.logfile:
            with open(self.logfile, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def path(self, p, folder=None):
        if not p:
            raise BatchError("File name missing")
        p = os.path.expandvars(os.path.expanduser(p))
        if os.path.isabs(p):
            return p
        for d in ([folder] if folder else []) + [self.scn_dir, self.base]:
            q = os.path.join(d, p)
            if os.path.exists(q):
                return q
        return os.path.join(folder or self.scn_dir, p)

    def need_scn(self):
        if self.scn is None:
            raise BatchError("No scenario is open (use OpenScenario or NewScenario first).")
        return self.scn

    def plan(self):
        s = self.need_scn()
        p = next((x for x in s["plans"] if x["id"] == self.plan_id), None)
        if p is None:
            raise BatchError("No shift plan is open (use OpenShiftPlan, CreateNewShiftplan or StartShiftPlanning).")
        return p

    def out(self, name, data: bytes):
        os.makedirs(self.export_dir, exist_ok=True)
        fp = os.path.join(self.export_dir, name.replace(" ", "_"))
        with open(fp, "wb") as fh:
            fh.write(data)
        self.outputs.append(fp)
        self.log(f"  → wrote {fp}")
        return fp

    def run_text(self, text: str, name="script"):
        lines = text.splitlines()
        self.log(f"Script {name}: {sum(1 for l in lines if parse_line_safe(l))} command(s)")
        for no, line in enumerate(lines, 1):
            try:
                pl = parse_line(line)
            except BatchError as e:
                raise BatchError(f"{name} line {no}: {e}")
            if not pl:
                continue
            c, args, opts = pl
            spec = COMMANDS.get(c.lower())
            if not spec:
                raise BatchError(f"{name} line {no}: unknown command {c}")
            t0 = time.time()
            self.log(f"[{no}] {spec['name']} {' '.join(args)} {' '.join(f'{k}={v}' for k, v in opts.items())}".rstrip())
            try:
                r = spec["fn"](self, args, opts)
            except BatchError:
                raise
            except Exception as e:
                raise BatchError(f"{name} line {no} ({spec['name']}): {e}")
            if r:
                self.log(f"  {r}")
            if time.time() - t0 > 2:
                self.log(f"  ({time.time() - t0:.1f} s)")
        return self

    def check(self, text: str) -> List[str]:
        """Static check of a script — the batch editor's *scan for
        inconsistencies*: unknown commands and impossible sequences."""
        out = []
        have_scn = self.scn is not None
        have_plan = self.plan_id is not None
        for no, line in enumerate(text.splitlines(), 1):
            try:
                pl = parse_line(line)
            except BatchError as e:
                out.append(f"line {no}: {e}")
                continue
            if not pl:
                continue
            c = pl[0].lower()
            spec = COMMANDS.get(c)
            if not spec:
                out.append(f"line {no}: unknown command {pl[0]}")
                continue
            if c in ("openscenario", "newscenario", "loadcurrentscenario", "loadlastscenario"):
                have_scn, have_plan = True, False
            elif c == "closescenario":
                have_scn = have_plan = False
            elif spec["category"] not in ("Control",) and c not in ("setscenario", "gettaskrules", "getshiftmodel",
                                                                    "getschedulefromscenario", "setexportdirectory"):
                if not have_scn:
                    out.append(f"line {no}: {spec['name']} needs an open scenario")
            if c in ("createnewshiftplan", "startshiftplanning", "openshiftplan", "importrosterintonewshiftplan"):
                have_plan = True
            elif c == "closeshiftplan":
                have_plan = False
            elif spec.get("plan") and not have_plan:
                out.append(f"line {no}: {spec['name']} needs an open shift plan")
        return out


def parse_line_safe(l):
    try:
        return parse_line(l)
    except BatchError:
        return None


def plan_cmd(name, category, help_, args=""):
    def deco(fn):
        cmd(name, category, help_, args)(fn)
        COMMANDS[name.lower()]["plan"] = True
        return fn
    return deco


# ── selection filters ─────────────────────────────────────────────────────
def _sel_shifts(plan, o):
    out = []
    for s in plan["shifts"]:
        if "kind" in o and s.get("kind", "normal") != o["kind"]:
            continue
        if "day" in o and str(s["day"] + 1) not in str(o["day"]):
            continue
        if "code" in o and s["code"] not in o["code"].split(","):
            continue
        if "qual" in o and s.get("qual") not in o["qual"].split(","):
            continue
        if "frozen" in o and bool(s.get("locked")) != _yes(o["frozen"]):
            continue
        out.append(s["id"])
    return out


def _sel_tasks(plan, o):
    on = {t for s in plan["shifts"] for t in s["tasks"]}
    out = []
    for t in plan["tasks"]:
        if "qual" in o and t.get("qual") not in o["qual"].split(","):
            continue
        if "rule" in o and o["rule"].lower() not in str(t.get("desc", "")).lower():
            continue
        if "kind" in o and t.get("kind") != o["kind"]:
            continue
        if "assigned" in o and (t["id"] in on) != _yes(o["assigned"]):
            continue
        if "day" in o and str(int(t["s"] // 1440) % 7 + 1) not in str(o["day"]):
            continue
        out.append(t["id"])
    return out


def _sel_flights(scn, o):
    crit = {k: v for k, v in o.items() if k in flightops.CRITERIA + ("ad", "from", "to")}
    if not crit:
        return None
    g = flightops._groups(scn)
    return [f["id"] for f in scn["flights"] if flightops.rule_matches(f, crit, g)]


# ── control ───────────────────────────────────────────────────────────────
@cmd("SetLogFile", "Control", "Write all messages of the run to a log file.", "file")
def _c_log(r, a, o):
    r.logfile = r.path(a[0], r.base)
    os.makedirs(os.path.dirname(r.logfile) or ".", exist_ok=True)
    return f"log file {r.logfile}"


@cmd("IssueMessage", "Control", "Write a message to the log; $scenario$, $plan$, $date$ are replaced.", "text")
def _c_msg(r, a, o):
    t = " ".join(a)
    t = t.replace("$scenario$", (r.scn or {}).get("name", "")).replace("$date$", dt.date.today().isoformat())
    if r.plan_id and r.scn:
        t = t.replace("$plan$", r.plan()["name"])
    return t


@cmd("Call", "Control", "Run another script (file or saved script name).", "script")
def _c_call(r, a, o):
    if r.depth > 8:
        raise BatchError("Call nesting too deep")
    name = a[0]
    text = r.scripts.get(name)
    if text is None:
        with open(r.path(name, r.base), encoding="utf-8") as fh:
            text = fh.read()
    r.depth += 1
    try:
        r.run_text(text, name)
    finally:
        r.depth -= 1


@cmd("SystemStatus", "Control", "Log memory use and run time.")
def _c_status(r, a, o):
    try:
        import resource
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        return f"peak memory {mem:.0f} MB"
    except Exception:
        return "status not available on this system"


@cmd("StayOpenAfterBatch", "Control", "Keep the result open in the app after the run (UI runs always do).")
def _c_stay(r, a, o):
    return None


@cmd("SystemCommand", "Control", "Not supported: scripts cannot start other programs.")
def _c_sys(r, a, o):
    raise BatchError("SystemCommand is disabled in Simplex Planner.")


# ── scenario ──────────────────────────────────────────────────────────────
def _open(r, path):
    s = scenario.load(path)
    r.scn, r.file, r.plan_id = s, path, None
    for k, part in r.pending_parts.items():
        if k == "rules":
            s["rules"] = part
        elif k == "shift_model":
            s["shift_model"] = part
        elif k == "flights":
            flightops.get_schedule_from(s, part)
    r.pending_parts = {}
    return f"opened {os.path.basename(path)} ({len(s['flights'])} flights, {len(s['plans'])} plans)"


@cmd("OpenScenario", "General", "Open a .simplex scenario.", "file")
def _c_open(r, a, o):
    return _open(r, r.path(a[0]))


@cmd("SetScenario", "General", "Declare the scenario to open later with LoadCurrentScenario.", "file")
def _c_set(r, a, o):
    r.pending = r.path(a[0])
    return f"current scenario {r.pending}"


@cmd("LoadCurrentScenario", "General", "Open the scenario declared with SetScenario.")
def _c_loadcur(r, a, o):
    if not r.pending:
        raise BatchError("SetScenario first")
    return _open(r, r.pending)


@cmd("LoadLastScenario", "General", "Open the most recently saved scenario of the scenario folder.")
def _c_last(r, a, o):
    fs = [os.path.join(r.scn_dir, f) for f in os.listdir(r.scn_dir) if f.endswith(".simplex")]
    if not fs:
        raise BatchError("No saved scenario")
    return _open(r, max(fs, key=os.path.getmtime))


@cmd("NewScenario", "General", "Create a new scenario (optionally keeping base data from file=...).", "name")
def _c_new(r, a, o):
    s = scenario.new_scenario(" ".join(a) or "Batch scenario")
    if o.get("basedata"):
        src = scenario.load(r.path(o["basedata"]))
        s["basedata"] = src["basedata"]
    r.scn, r.file, r.plan_id = s, None, None
    return f"new scenario {s['name']}"


@cmd("GetTaskRules", "General", "Take the task rules of another scenario (before or after opening).", "file")
def _c_gr(r, a, o):
    part = scenario.load(r.path(a[0]))["rules"]
    if r.scn is None:
        r.pending_parts["rules"] = part
    else:
        r.scn["rules"] = part
    return "task rules copied"


@cmd("GetShiftModel", "General", "Take the shift model of another scenario.", "file")
def _c_gm(r, a, o):
    part = scenario.load(r.path(a[0]))["shift_model"]
    if r.scn is None:
        r.pending_parts["shift_model"] = part
    else:
        r.scn["shift_model"] = part
    return "shift model copied"


@cmd("GetScheduleFromScenario", "General", "Copy the flight schedule of another scenario.", "file")
def _c_gs(r, a, o):
    part = scenario.load(r.path(a[0]))["flights"]
    if r.scn is None:
        r.pending_parts["flights"] = part
        return f"{len(part)} flights will be copied when the scenario opens"
    n = flightops.get_schedule_from(r.scn, part, o.get("mode", "replace"))
    r.scn["workloads"] = {}
    return f"{n} flights copied"


@cmd("SaveScenario", "General", "Save the open scenario.")
def _c_save(r, a, o):
    if not r.file:
        raise BatchError("Scenario has no file yet: use SaveScenarioAs")
    scenario.save(r.need_scn(), r.file)
    return f"saved {r.file}"


@cmd("SaveScenarioAs", "General", "Save the open scenario under a new name.", "file")
def _c_saveas(r, a, o):
    p = r.path(a[0] if a[0].endswith(".simplex") else a[0] + ".simplex")
    scenario.save(r.need_scn(), p)
    r.file = p
    r.outputs.append(p)
    return f"saved {p}"


@cmd("CloseScenario", "General", "Close the scenario.")
def _c_close(r, a, o):
    r.scn = r.file = r.plan_id = None


@cmd("ExportScenario", "Import/Export", "Write a copy of the scenario (.simplex) to the export folder.", "[file]")
def _c_exps(r, a, o):
    buf = io.BytesIO()
    import gzip
    s = r.need_scn()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(json.dumps(s, default=scenario._json_default).encode("utf-8"))
    r.out(a[0] if a else f"{s['name']}.simplex", buf.getvalue())


@cmd("ExportToHistoricalDatabase", "Reports", "Export the plans (one per resource type) to the historical database.")
def _c_hist(r, a, o):
    from . import history
    ids = history.export(r.history, r.need_scn(), note=o.get("note", "batch"))
    return f"{len(ids)} plan(s) exported to {r.history}"


# ── flights ───────────────────────────────────────────────────────────────
@cmd("LoadFlightScheduleFile", "Import/Export", "Load an INFORM flight file (replaces flights and results).",
     "file [week_start=YYYY-MM-DD]")
def _c_lfs(r, a, o):
    s = r.need_scn()
    p = r.path(a[0])
    if p.endswith(".simplex"):
        flightops.get_schedule_from(s, scenario.load(p)["flights"])
    else:
        raw = open(p, "rb").read()
        for enc in ("utf-8", "cp1254", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        scenario.load_flights(s, text, os.path.basename(p), o.get("week_start"))
    s["workloads"] = {}
    flightops.apply_ground_times(s)
    return f"{len(s['flights'])} flights, week {s['week_start']}"


@cmd("WriteFlightScheduleFile", "Import/Export", "Write all flights in the INFORM layout.", "[file]")
def _c_wfs(r, a, o):
    s = r.need_scn()
    r.out(a[0] if a else f"flights_{s['name']}.txt", flightops.export_inform(s["flights"]).encode("utf-8"))


@cmd("AutoJoinFlights", "General", "Join unlinked arrivals and departures into rotations.", "[min=25] [max=300]")
def _c_join(r, a, o):
    from .flights import auto_join
    s = r.need_scn()
    crit = tuple((o.get("criteria") or "airline,actype").split(","))
    n = auto_join(s["flights"], int(o.get("min", 25)), int(o.get("max", 300)), crit)
    flightops.persist_links(s)
    s["workloads"] = {}
    return f"{n} rotations created"


@cmd("SplitFlights", "General", "Split the selected (filters) or all rotations.", "[filters]")
def _c_split(r, a, o):
    s = r.need_scn()
    return f"{flightops.split(s, _sel_flights(s, o))} link(s) split"


@cmd("DeleteFlights", "General", "Delete the selected (filters) or all flights.", "[filters]")
def _c_delf(r, a, o):
    s = r.need_scn()
    sel = _sel_flights(s, o)
    n = flightops.delete_flights(s, sel)
    s["workloads"] = {}
    return f"{n} flight(s) deleted"


@cmd("ActivateFlightFilter", "General", "Use only flights of a saved flight filter for the workload.", "name")
def _c_flf(r, a, o):
    s = r.need_scn()
    name = " ".join(a)
    if not any(f.get("name") == name for f in s.get("flight_filters", [])):
        raise BatchError(f"No flight filter named {name}")
    s["active_filter"] = name
    return f"filter {name} active: {len(flightops.planning_flights(s))} flights"


@cmd("DeactivateFlightFilter", "General", "Use all flights again.")
def _c_unflf(r, a, o):
    r.need_scn()["active_filter"] = None


@cmd("ApplyDefaultLoadData", "General", "Fill empty seats / passengers from the default load data rules.",
     "[overwrite=no]")
def _c_def(r, a, o):
    s = r.need_scn()
    st = flightops.apply_defaults(s, s["flight_rules"].get("defaults", []), _sel_flights(s, o),
                                  overwrite=_yes(o.get("overwrite")))
    return f"{st['matched']} flights matched, seats {st['seats']}, pax {st['pax']}"


@cmd("ApplyLoadDataAdjustments", "General", "Scale existing load data by the adjustment rules.")
def _c_adj(r, a, o):
    s = r.need_scn()
    st = flightops.apply_adjustments(s, s["flight_rules"].get("adjust", []), _sel_flights(s, o))
    return f"{st['matched']} flights matched, {st['changed']} changed"


@cmd("ApplyGroundtimeValues", "General", "Apply the ground-time rules to single legs.")
def _c_gt(r, a, o):
    return f"{flightops.apply_ground_times(r.need_scn())} single legs"


@cmd("SelectTrafficNetwork", "General", "Use the imported traffic network (named) or none.", "[none]")
def _c_tn(r, a, o):
    s = r.need_scn()
    if a and a[0].lower() in ("none", "off", "constant"):
        s.setdefault("options", {})["travel_off"] = True
        return "travel times off"
    s.setdefault("options", {})["travel_off"] = False
    return "traffic network of the base data"


# ── workload ──────────────────────────────────────────────────────────────
@cmd("StartWorkloadPlanning", "WorkloadPlanning",
     "Calculate the workload for resource types (all with rules if none given).",
     "[RT …] [presplit=yes] [smoothing=yes]")
def _c_wl(r, a, o):
    s = r.need_scn()
    rts = a or sorted({x.get("rt") for k in ("static", "single", "multi")
                       for x in s["rules"].get(k, []) if x.get("rt") and x.get("active", True)})
    opts = {}
    if _yes(o.get("presplit")):
        opts["presplit"] = s.get("presplit")
    if _yes(o.get("smoothing")):
        opts["smoothing"] = {"enabled": True}
    msgs = []
    opts["log"] = msgs.append
    out = workload.calculate(s, rts, opts)
    opts.pop("log", None)
    mf = opts.pop("mf_report", [])
    now = dt.datetime.now().isoformat(timespec="seconds")
    for rt in rts:
        s["workloads"][rt] = {"tasks": out.get(rt, []), "source": "rules", "created": now, "options": opts,
                              "mf_report": [x for x in mf if x["rt"] == rt]}
    return ", ".join(f"{rt} {len(out.get(rt, []))} tasks" for rt in rts)


@cmd("LoadWorkloadPlanningParameters", "General", "Load pre-splitting parameters from a JSON file.", "file")
def _c_lwp(r, a, o):
    with open(r.path(a[0], r.base), encoding="utf-8") as fh:
        r.need_scn()["presplit"] = json.load(fh)


@cmd("ExportWorkloadCurve", "Import/Export", "Write the workload curve of a resource type to Excel.", "RT")
def _c_ewc(r, a, o):
    s = r.need_scn()
    rt = a[0]
    r.out(f"workload_{rt}.xlsx", exports.workload_curve_xlsx(s, rt, o.get("by", "qual"), o.get("sod", "00:00"),
                                                            int(o.get("step", 5))))


@cmd("ExecuteReport", "Reports", "Write a flight or task report to Excel (kind=flight|workload).",
     "key [rt=RT] [csv=yes]")
def _c_rep(r, a, o):
    s = r.need_scn()
    key = a[0]
    kind = o.get("kind") or ("flight" if key.startswith("f") else "workload")
    rep = reports.flight_report(s, key) if kind == "flight" else reports.workload_report(s, o.get("rt"), key)
    _write_report(r, rep, o)


def _write_report(r, rep, o):
    name = rep["title"][:40].replace(" ", "_").replace("/", "-")
    if _yes(o.get("csv")):
        lines = [";".join(map(str, rep["columns"]))] + [";".join(map(str, x)) for x in rep["rows"]]
        r.out(name + ".csv", ("\r\n".join(lines) + "\r\n").encode("utf-8-sig"))
    else:
        r.out(name + ".xlsx", exports.report_xlsx([rep]))


# ── shift plans ───────────────────────────────────────────────────────────
def _plan_opts(r, a, o):
    rt = a[0] if a else o.get("rt")
    if not rt:
        raise BatchError("Resource type missing")
    po = {"rt": rt, "name": o.get("name") or f"{rt} batch plan", "mode": o.get("mode", "task"),
          "quality": o.get("quality", "regular"), "circular": _yes(o.get("circular"), True),
          "post_opt": _yes(o.get("postopt")), "warm_start": True}
    if o.get("params"):
        with open(r.path(o["params"], r.base), encoding="utf-8") as fh:
            po.update(json.load(fh))
    if o.get("time"):
        po["time_limit"] = int(o["time"])
    if o.get("reference"):
        ref = next((p for p in r.need_scn()["plans"] if p["name"] == o["reference"]), None)
        if ref:
            po["reference_plan"] = ref["id"]
    return po


@cmd("StartShiftPlanning", "ShiftPlanning", "Create a new shift plan with Simplex (opens it).",
     "RT [name=…] [quality=fast|regular|high] [mode=task|curve] [params=file.json] [reference=plan]")
def _c_sp(r, a, o):
    s = r.need_scn()
    po = _plan_opts(r, a, o)
    p = shiftplan.create_plan(s, po, log=lambda m: r.log("    " + m))
    s["plans"].append(p)
    r.plan_id = p["id"]
    k = p["kpi"]
    return f"plan {p['name']}: {k['shifts']} shifts, {k['fte']} FTE, under {k['under_pct']}%, unassigned {k['unassigned']}"


@plan_cmd("StartReplanningShiftPlan", "ShiftPlanning", "Replan the open plan (frozen shifts are kept).")
def _c_rp(r, a, o):
    s = r.need_scn()
    old = r.plan()
    po = dict(old.get("options") or {}, rt=old["rt"], name=old["name"], replan_from=old["id"])
    po.update({k: v for k, v in _plan_opts(r, [old["rt"]], o).items() if k in o})
    p = shiftplan.create_plan(s, po, log=lambda m: r.log("    " + m))
    p["id"] = old["id"]
    s["plans"][s["plans"].index(old)] = p
    return f"replanned: {p['kpi']['shifts']} shifts"


@cmd("CreateNewShiftplan", "General", "Create an empty shift plan for a resource type (opens it).", "RT [name=…]")
def _c_new_sp(r, a, o):
    s = r.need_scn()
    p = shiftplan.empty_plan(s, a[0], o.get("name") or f"{a[0]} manual plan")
    s["plans"].append(p)
    r.plan_id = p["id"]


@cmd("OpenShiftPlan", "General", "Open a shift plan by name.", "name")
def _c_osp(r, a, o):
    name = " ".join(a)
    p = next((x for x in r.need_scn()["plans"] if x["name"] == name or x["id"] == name), None)
    if not p:
        raise BatchError(f"No shift plan {name}")
    r.plan_id = p["id"]
    return f"{p['name']} [{p['rt']}]"


@plan_cmd("CloseShiftPlan", "General", "Close the open shift plan.")
def _c_csp(r, a, o):
    r.plan_id = None


@plan_cmd("SaveShiftPlan", "General", "Keep the plan in the scenario (saved with SaveScenario).")
def _c_ssp(r, a, o):
    r.plan()


@plan_cmd("SaveShiftPlanAs", "General", "Copy the open plan under a new name (the copy is opened).", "name")
def _c_ssa(r, a, o):
    p = copy.deepcopy(r.plan())
    p["id"] = f"P{int(time.time() * 1000) % 10**9}"
    p["name"] = " ".join(a)
    r.need_scn()["plans"].append(p)
    r.plan_id = p["id"]


def _plan_edit(r, fn, *args, **kw):
    p = r.plan()
    res = fn(p, *args, **kw)
    planops.finish(p, r.need_scn())
    return res


@plan_cmd("ApplyStaticShifts", "General", "Replace the plan's static shifts with the static shift definition.")
def _c_ass(r, a, o):
    return str(_plan_edit(r, planops.apply_static_shifts, r.need_scn()))


@plan_cmd("LoadPreviousShiftplan", "General", "Add the shifts of a previous plan that reach into this week.",
          "plan name [file=scenario.simplex]")
def _c_lprev(r, a, o):
    name = " ".join(a)
    src = scenario.load(r.path(o["file"]))["plans"] if o.get("file") else r.need_scn()["plans"]
    prev = next((x for x in src if x["name"] == name), None)
    if not prev:
        raise BatchError(f"No shift plan {name}")
    return f"{_plan_edit(r, planops.load_previous, prev)} foreign shift(s)"


@plan_cmd("CreateReserveShifts", "ShiftPlanning", "Add reserve shifts: percent of the shifts on duty.", "pct")
def _c_res(r, a, o):
    return f"{_plan_edit(r, planops.create_reserve_shifts, r.need_scn(), float(a[0] if a else 5))} reserve shift(s)"


@plan_cmd("CalculateExtraShifts", "ShiftPlanning", "Mark shifts the workload does not need as extra shifts.")
def _c_extra(r, a, o):
    return f"{_plan_edit(r, planops.calculate_extra_shifts)} extra shift(s)"


@plan_cmd("FreezeShifts", "General", "Freeze the selected (filters) or all shifts.", "[kind= day= code= qual=]")
def _c_fs(r, a, o):
    return f"{_plan_edit(r, lambda p: planops.freeze_shifts(p, _sel_shifts(p, o), True))} shift(s)"


@plan_cmd("UnfreezeShifts", "General", "Unfreeze the selected (filters) or all shifts.")
def _c_ufs(r, a, o):
    return f"{_plan_edit(r, lambda p: planops.freeze_shifts(p, _sel_shifts(p, o), False))} shift(s)"


@plan_cmd("DeleteShifts", "General", "Delete the selected (filters) or all shifts.")
def _c_ds(r, a, o):
    def f(p):
        ids = set(_sel_shifts(p, o))
        for s in p["shifts"]:
            if s["id"] in ids:
                p["unassigned"].extend(s["tasks"])
        p["shifts"] = [s for s in p["shifts"] if s["id"] not in ids]
        return len(ids)
    return f"{_plan_edit(r, f)} shift(s) deleted"


@plan_cmd("DropTasksFromShifts", "General", "Unassign all tasks of the selected (filters) or all shifts.")
def _c_dts(r, a, o):
    return f"{_plan_edit(r, lambda p: planops.drop_tasks_from_shifts(p, _sel_shifts(p, o)))} task(s) dropped"


@plan_cmd("FreezeTasks", "General", "Freeze the selected (filters) or all assigned tasks.", "[qual= rule= day=]")
def _c_ft(r, a, o):
    return f"{_plan_edit(r, lambda p: planops.freeze_tasks(p, _sel_tasks(p, o), True))} task(s)"


@plan_cmd("UnfreezeTasks", "General", "Unfreeze tasks.")
def _c_uft(r, a, o):
    return f"{_plan_edit(r, lambda p: planops.freeze_tasks(p, _sel_tasks(p, o), False))} task(s)"


@plan_cmd("DropTasks", "General", "Unassign the selected (filters) or all tasks from their shifts.")
def _c_dt(r, a, o):
    return f"{_plan_edit(r, lambda p: planops.drop_tasks(p, _sel_tasks(p, o)))} task(s) dropped"


@plan_cmd("DeleteTasks", "General", "Delete the selected (filters) or all tasks of the plan.")
def _c_delt(r, a, o):
    return f"{_plan_edit(r, lambda p: planops.delete_tasks(p, _sel_tasks(p, o)))} task(s) deleted"


@plan_cmd("ReassignTasks", "ShiftPlanning", "Re-run the task assignment (frozen shifts / tasks are kept).")
def _c_rea(r, a, o):
    _plan_edit(r, planops.reassign, r.need_scn()["shift_model"], True, int(o.get("time", 20)))
    return f"unassigned {r.plan()['kpi']['unassigned']}"


@plan_cmd("ConvertTaskBasedToCurveBasedShiftplan", "General", "Convert the open plan to curve based.")
def _c_t2c(r, a, o):
    _plan_edit(r, planops.to_curve_based)


@plan_cmd("ConvertCurveBasedToTaskBasedShiftplan", "General", "Convert the open plan to task based.")
def _c_c2t(r, a, o):
    _plan_edit(r, planops.to_task_based, r.need_scn())


@plan_cmd("ImportWorkloadOfCurrentResourceType", "General", "Replace the plan's workload with the current one.")
def _c_iw(r, a, o):
    return str(_plan_edit(r, planops.import_workload, r.need_scn()))


def _read_roster(path):
    if path.lower().endswith((".xlsx", ".xlsm")):
        import openpyxl
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).active
        rows = list(ws.iter_rows(values_only=True))
        hdr = [str(x or "").strip() for x in rows[0]]
        return [dict(zip(hdr, [("" if v is None else str(v)) for v in row])) for row in rows[1:]]
    import csv
    text = open(path, encoding="utf-8-sig").read()
    sep = ";" if text.count(";") > text.count(",") else ","
    return list(csv.DictReader(io.StringIO(text), delimiter=sep))


@plan_cmd("ImportRosterIntoShiftPlan", "Import/Export", "Add the shifts of a roster file to the open plan.",
          "file [replace=no]")
def _c_irs(r, a, o):
    rows = _read_roster(r.path(a[0]))
    return f"{_plan_edit(r, planops.import_roster, rows, _yes(o.get('replace')))} shift(s) imported"


@cmd("ImportRosterIntoNewShiftplan", "Import/Export", "Create a plan from a roster file.", "file RT [name=…]")
def _c_irn(r, a, o):
    s = r.need_scn()
    p = shiftplan.empty_plan(s, a[1], o.get("name") or f"{a[1]} imported roster")
    s["plans"].append(p)
    r.plan_id = p["id"]
    n = _plan_edit(r, planops.import_roster, _read_roster(r.path(a[0])), False)
    if p.get("mode") == "task":
        _plan_edit(r, planops.reassign, s["shift_model"], True, 20)
    return f"{n} shift(s) imported"


@plan_cmd("ExportShiftPlanToRoster", "Import/Export", "Write the plan for rostering (Excel).", "[file]")
def _c_exr(r, a, o):
    s, p = r.need_scn(), r.plan()
    r.out(a[0] if a else f"shiftplan_{p['name']}.xlsx", exports.plan_xlsx(s, p))


@plan_cmd("ExportStaffingLevel", "Import/Export", "Write the Work Force Plus staffing level CSV.", "[file]")
def _c_exsl(r, a, o):
    s, p = r.need_scn(), r.plan()
    r.out(a[0] if a else f"staffing_level_{p['name']}.csv", exports.wfp_staffing_level_csv(p, s["week_start"]))


@plan_cmd("ExecuteReportForShiftPlan", "General", "Write a shift report of the open plan.", "key [csv=yes]")
def _c_srep(r, a, o):
    s, p = r.need_scn(), r.plan()
    key = a[0] if a else "s01"
    rep = shift_report_any(s, p, key)
    _write_report(r, rep, o)


def shift_report_any(s, p, key):
    extra = {"s09": analysis.cost_report, "s10": analysis.rule_violations}
    if key in extra:
        return extra[key](s, p)
    if key == "s11":
        return analysis.task_report_per_shift(p)
    return reports.shift_report(s, p, key)


@plan_cmd("ExportShiftPlanRuleViolations", "Import/Export", "Write the shift rule violations (CSV).", "[file]")
def _c_erv(r, a, o):
    _write_report(r, analysis.rule_violations(r.need_scn(), r.plan()), {"csv": "yes"})


@plan_cmd("ExportTaskViolations", "Import/Export", "Write the plan's inconsistencies (CSV).", "[file]")
def _c_etv(r, a, o):
    p = r.plan()
    iss = planops.check(p, r.need_scn()["shift_model"])
    lines = ["Shift;Kind;Message;Critical"] + [f"{i['label']};{i['kind']};{i['message']};{i['critical']}" for i in iss]
    r.out(a[0] if a else f"task_violations_{p['name']}.csv", ("\r\n".join(lines) + "\r\n").encode("utf-8-sig"))
    return f"{len(iss)} inconsistencies"


@plan_cmd("BuildRoster", "ShiftPlanning", "Build a cyclic roster for the open plan.", "[time=30]")
def _c_ros(r, a, o):
    from . import rosters
    p = r.plan()
    res = rosters.build_roster(p, {"time_limit": int(o.get("time", 30))}, log=lambda m: r.log("    " + m))
    p["roster"] = res
    return f"{len(res.get('lines', []))} roster lines"


@cmd("SetExportDirectory", "Import/Export", "Folder for the files written by the script.", "folder")
def _c_sed(r, a, o):
    r.export_dir = r.path(a[0], r.base)
    os.makedirs(r.export_dir, exist_ok=True)
    return r.export_dir


def command_list():
    return [{k: v for k, v in c.items() if k != "fn"} for c in sorted(COMMANDS.values(),
                                                                       key=lambda c: (c["category"], c["name"]))]


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m planner batch")
    ap.add_argument("script")
    ap.add_argument("--scenario-dir", default=None)
    ap.add_argument("--check", action="store_true", help="only check the script")
    a = ap.parse_args(argv)
    from .server import SCN_DIR
    r = Runner(base_dir=os.path.dirname(os.path.abspath(a.script)), scenario_dir=a.scenario_dir or SCN_DIR)
    text = open(a.script, encoding="utf-8").read()
    probs = r.check(text)
    for p in probs:
        print("WARNING", p)
    if a.check:
        return 1 if probs else 0
    try:
        r.run_text(text, os.path.basename(a.script))
    except BatchError as e:
        r.log(f"ERROR {e}")
        return 2
    r.log(f"Done. {len(r.outputs)} file(s) written.")
    return 0
