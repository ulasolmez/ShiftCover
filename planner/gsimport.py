"""GroundStar imports and file transfer for Simplex Planner.

* GroundStar task rules → Single-Flight task rules: the engage-rule export
  (``PBEngageRule`` text file, several tables, any order, UTF-16/8/1254) or the
  scenario's ``<RT>.Engage.GRule`` files.
* GroundStar shift types → Model → Shifts → Types: ``Shifttype.Shifttype.GRule``,
  a PLSHIFTS ``.pls`` / ``Temp/*.sft`` file, or any text with HHMM-HHMM codes.
* Planner settings file (.simplexsettings): task rules, shift model, manpower,
  flight rules, filters, import columns — without flights, workloads or plans.
* Plan files: one shift plan as ``.simplexplan`` (re-importable into any
  scenario) and GroundStar PLSHIFTS (.pls/.sft) as a plan.
* GroundStar group names (handling-type, flight-type, flight-function,
  flight-number, weekday groups) are kept in the rules and resolved with the
  base data (.mdb); ``flights.match`` expands them.
"""
from __future__ import annotations

import copy
import csv
import datetime as dt
import gzip
import io
import json
import re
import time
from collections import Counter, defaultdict

from . import grule

from .basedata import DEFAULT_FN_TEXT, parse_fn_groups  # noqa: E402

# ════════════════════════════════════════════════════════════════════════════
# text helpers
# ════════════════════════════════════════════════════════════════════════════

def decode_text(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    if data[:3] == b"\xef\xbb\xbf":
        return data[3:].decode("utf-8", errors="replace")
    if len(data) > 4 and data[1:200:2].count(0) > 0.4 * len(data[1:200:2]):
        try:
            return data.decode("utf-16-le")
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1254", errors="replace")


_HDR = re.compile(r"<Class Name=([^/>]*)/?>.*?<Tab Name=([^/>]*)/?>", re.I)


def _split(line, sep):
    return next(csv.reader([line], delimiter=sep, quotechar='"'))


def _sep_of(line):
    counts = {s: line.count(s) for s in ("\t", ";", ",")}
    return max(counts, key=counts.get)


def _num(v):
    try:
        s = str(v).strip().replace(",", ".")
        return float(s) if s else None
    except (TypeError, ValueError):
        return None


def _list(v):
    return [x.strip() for x in str(v if v is not None else "").split(",") if x.strip()]


def _s(v):
    if v is None or isinstance(v, tuple):
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


# ════════════════════════════════════════════════════════════════════════════
# engage rules
# ════════════════════════════════════════════════════════════════════════════

def read_engage_text(data: bytes):
    """Rule tables of a PBEngageRule text export → list of dicts (GroundStar field names)."""
    text = decode_text(data).replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    warns, rows = [], []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i].strip("﻿")
        m = _HDR.search(line)
        tab = ""
        if m:
            tab = m.group(2).strip()
            if m.group(1).strip() and "engagerule" not in m.group(1).lower():
                warns.append(f"Table {tab}: class {m.group(1)} is not an engage rule — skipped.")
                i += 1
                while i < n and lines[i].strip() and not _HDR.search(lines[i]):
                    i += 1
                continue
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            header, i = (lines[j] if j < n else None), j + 1
        elif "ruleDescription" in line or "ruleActivation" in line:
            header, i = line, i + 1
        else:
            i += 1
            continue
        if header is None:
            break
        sep = _sep_of(header)
        cols = [c.strip() for c in _split(header, sep)]
        k = 0
        while i < n and lines[i].strip() and not _HDR.search(lines[i]):
            vals = [v.strip() for v in _split(lines[i], sep)]
            vals += [""] * (len(cols) - len(vals))
            r = {c: v for c, v in zip(cols, vals) if c}
            r["_tab"] = tab
            r["_line"] = i + 1
            if not r.get("ResourceType"):
                r["ResourceType"] = tab
            rows.append(r)
            i += 1
            k += 1
        if not k and tab:
            warns.append(f"Table {tab} has no rules.")
    return rows, warns


def read_engage_grule(data: bytes, filename: str):
    """``<RT>.Engage.GRule`` from a GroundStar scenario folder → list of dicts."""
    rt = filename.split("/")[-1].split("\\")[-1].split(".")[0]
    recs = grule.records(data, first="ruleActivation")
    out = []
    for k, r in enumerate(recs, 1):
        if "ruleDescription" not in r:
            continue
        r = {kk: v for kk, v in r.items() if not kk.startswith(".")}
        r.setdefault("ResourceType", rt)
        r["_tab"] = rt
        r["_line"] = k
        out.append(r)
    return out


_PHASE = {0: "Departure", 1: "Arrival", 2: "Groundtime"}
_COLORS = ["#d946ef", "#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#0891b2", "#7c3aed", "#ea580c",
           "#0d9488", "#be185d", "#4d7c0f", "#1d4ed8", "#b45309", "#9333ea", "#15803d", "#c2410c",
           "#0369a1", "#a21caf", "#65a30d", "#e11d48", "#475569", "#0f766e", "#6d28d9", "#ca8a04"]

# GroundStar field → (planner field, how)
_HANDLED = {"ruleActivation", "ruleDescription", "ResourceType", "rulePhase", "chainFlag", "airline",
            "notAirline", "minGroundTime", "maxGroundTime", "Pax_T_Min", "Pax_T_Max", "begin", "end",
            "count", "setup", "cleanup", "mandQual1", "engagegroups", "priority", "TaskDisplayColor",
            "handlingType1", "handlingType2", "handlingType3", "handlingType1Group", "handlingType2Group",
            "handlingType3Group", "acTypeGroup", "notAcTypeGroup", "flightNumberGroup", "acType",
            "airlineGroup", "routing", "routingGroup", "weekdays", "duration", "_tab", "_line",
            "splitSetup", "splitCleanup", "flexibleTeam"}
_HT_FIELD = {"handlingType1": "ftype", "handlingType2": "htype", "handlingType3": "service"}


def _code_group(grp: str):
    """Handling-type code groups: ``P_F_T`` → include P,F,T; ``NO_MILITARY`` → exclude M."""
    n = grp.upper()
    if n.startswith("NO_"):
        return None, "M"
    parts = n.split("_")
    if parts and all(len(p) == 1 for p in parts):
        return ",".join(parts), None
    return None, None


_GROUP_TABLE = {"ftype": "flight_type_groups", "htype": "handling_type_groups", "service": "flight_function_groups"}


def engage_to_rules(recs, start_id=1, bd=None):
    """GroundStar engage rules → planner single-flight rules (+ warnings).

    ``bd`` (base data): handling-type group names known there are kept as
    names (the planner expands them); otherwise ``P_F_T`` → P,F,T and
    ``NO_x`` → excludes M."""
    bd = bd or {}
    known = {fld: {g["code"].upper() for g in bd.get(tbl) or []} for fld, tbl in _GROUP_TABLE.items()}
    rules, warns = [], []
    unknown = Counter()
    dur_rules = []
    for k, r in enumerate(recs):
        g = lambda key: _s(r.get(key))
        ph = int(_num(g("rulePhase")) or 0)
        cf = g("chainFlag").lower()
        link = "Yes" if cf in ("yes", "1", "true", "y") else "No" if cf in ("no", "0", "false", "n") else "*"
        rt = g("ResourceType") or g("_tab")
        qual = g("mandQual1") or rt
        color_ix = int(_num(g("TaskDisplayColor")) or 0)
        d = {"id": start_id + k, "active": g("ruleActivation") not in ("0", "false", "no", "False"),
             "desc": g("ruleDescription"), "rt": rt, "phase": _PHASE.get(ph, "Departure"), "link": link,
             "airline": ",".join(_list(g("airline"))) or "*", "airline_group": g("airlineGroup") or "*",
             "ftype": "*", "htype": "*", "service": "*",
             "actype": ",".join(_list(g("acType"))) or "*", "actype_group": ",".join(_list(g("acTypeGroup"))) or "*",
             "routing": g("routing") or "*", "routing_group": g("routingGroup") or "*", "trip": "*",
             "weekdays": g("weekdays") or "*",
             "min_gt": g("minGroundTime"), "max_gt": g("maxGroundTime"),
             "min_pax": g("Pax_T_Min"), "max_pax": g("Pax_T_Max"),
             "start": int(_num(g("begin")) or 0), "end": int(_num(g("end")) or 0),
             "count": int(_num(g("count")) or 0), "setup": int(_num(g("setup")) or 0),
             "cleanup": int(_num(g("cleanup")) or 0), "qual": qual,
             "color": _COLORS[color_ix % len(_COLORS)], "group": g("engagegroups"),
             "priority": int(_num(g("priority")) or 0), "location": "",
             "not_airline": ",".join(_list(g("notAirline"))),
             "not_actype_group": ",".join(_list(g("notAcTypeGroup"))),
             "not_service": "", "fn_group": g("flightNumberGroup"),
             "gs_source": f"{g('_tab')}:{g('_line')}"}
        for key, fld in _HT_FIELD.items():
            v = _list(g(key))
            if v:
                d[fld] = ",".join(v)
            grp = g(key + "Group")
            if grp and grp.upper() in known.get(fld, set()):
                d[fld] = grp                       # resolved by the base data
            elif grp:
                inc, exc = _code_group(grp)
                if inc:
                    d[fld] = inc
                elif exc:
                    d["not_" + fld] = exc
                else:
                    unknown[key + "Group=" + grp] += 1
        if _num(g("duration")):
            dur_rules.append(d["desc"])
        for key, v in r.items():
            if key not in _HANDLED and _s(v):
                unknown[key] += 1
        rules.append(d)
    if unknown:
        warns.append("GroundStar fields the planner cannot use (ignored): " +
                     ", ".join(f"{k} ({n}×)" for k, n in unknown.most_common()))
    if dur_rules:
        warns.append(f"{len(dur_rules)} rule(s) have a 'duration' (task floats in its window); here the task fills "
                     "the window: " + ", ".join(sorted(set(dur_rules))[:8]))
    return rules, warns


# ════════════════════════════════════════════════════════════════════════════
# shift types
# ════════════════════════════════════════════════════════════════════════════
_ERP_TO_ISO = {"0": 7, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}     # GroundStar multiDays: 0 = Sunday


def _hhmm(m):
    m = int(m) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def read_shift_types(data: bytes, filename: str = ""):
    """→ list of {code, start, end, fulltime, days}; days = '' (all) or ISO weekday digits."""
    out = {}
    if b"CShifttype" in data[:400] or filename.lower().endswith(".grule"):
        for r in grule.records(data):
            code = _s(r.get("code"))
            if not re.fullmatch(r"\d{4}-\d{4}", code):
                continue
            b, e = r.get("begin"), r.get("end")
            start = _hhmm(b) if isinstance(b, int) else f"{code[:2]}:{code[2:4]}"
            end = _hhmm(e) if isinstance(e, int) else f"{code[5:7]}:{code[7:9]}"
            gs_code = code
            if end == "23:59":                     # GroundStar writes midnight as 23:59
                end = "00:00"
                code = code[:5] + "0000"
            md = _s(r.get("multiDays"))
            days = "".join(sorted({str(_ERP_TO_ISO[c]) for c in md if c in _ERP_TO_ISO})) if md else ""
            out[code] = {"code": code, "start": start, "end": end, "fulltime": bool(r.get("fullTime", True)),
                         "days": "" if len(days) == 7 else days,
                         "desc": (_s(r.get("ruleDescription")) or gs_code) + (f" (GroundStar {gs_code})" if gs_code != code else "")}
        if out:
            return list(out.values())
    text = decode_text(data)
    for c in re.findall(r"(?<!\d)(\d{4}-\d{4})(?!\d)", text):
        s, e = c.split("-")
        if int(s[:2]) > 24 or int(e[:2]) > 24 or int(s[2:]) > 59 or int(e[2:]) > 59:
            continue
        end = "00:00" if e == "2359" else f"{e[:2]}:{e[2:]}"
        code = c if e != "2359" else f"{s}-0000"
        out.setdefault(code, {"code": code, "start": f"{s[:2]}:{s[2:]}", "end": end, "fulltime": True,
                              "days": "", "desc": code})
    return sorted(out.values(), key=lambda t: t["code"])



# ════════════════════════════════════════════════════════════════════════════
# routes
# ════════════════════════════════════════════════════════════════════════════
SETTINGS_KEYS = ("rules", "shift_model", "manpower", "flight_rules", "import_columns", "presplit",
                 "flight_filters", "active_filter")


def register(app):
    from flask import request, send_file
    from . import server, shiftplan, planops
    from .server import LOCK, scn, touched, ok, err, _np, _summary

    def _files():
        fs = request.files.getlist("file")
        if not fs:
            raise ValueError("Choose a file first.")
        return [(f.filename or "file", f.read()) for f in fs]

    # ── GroundStar task rules ───────────────────────────────────────────
    @app.post("/api/ext/gs_rules")
    def ext_gs_rules():
        mode = request.form.get("mode", "replace")
        recs, warns = [], []
        for name, data in _files():
            if name.lower().endswith(".grule") or data[:16].startswith(b"\xff\xff\x01\x00"):
                rs = read_engage_grule(data, name)
                if not rs:
                    warns.append(f"{name}: no engage rules found.")
                recs += rs
            else:
                rs, w = read_engage_text(data)
                recs += rs
                warns += [f"{name}: {x}" for x in w]
        if not recs:
            return err("No GroundStar engage rules found in the file(s). Use the engage-rule export "
                       "(PBEngageRule) or the <resource type>.Engage.GRule files of a scenario folder.")
        with LOCK:
            s = scn()
            old = s["rules"].get("single") or []
            rts = sorted({str(r.get("ResourceType") or r.get("_tab")) for r in recs})
            keep = [r for r in old if mode == "append" or r.get("rt") not in rts]
            start = max([int(r.get("id") or 0) for r in keep] + [0]) + 1
            new, w2 = engage_to_rules(recs, start, s["basedata"])
            s["rules"]["single"] = keep + new
            s["basedata"].setdefault("fn_groups_text", DEFAULT_FN_TEXT)
            fns = sorted({r["fn_group"] for r in new if r.get("fn_group")})
            defined = set(parse_fn_groups(s["basedata"].get("fn_groups_text", ""))) | \
                {g["code"].upper() for g in s["basedata"].get("flightnumber_groups") or []}
            missing = [g for g in fns if g.upper() not in defined]
            if missing:
                w2.append("Flight-number group(s) without a definition (Model → Flight-Number Groups) — their rules "
                          "match no flight yet: " + ", ".join(missing))
            s["workloads"] = {k: v for k, v in s["workloads"].items() if k not in rts}
            touched()
            per_rt = Counter(r["rt"] for r in new)
            return ok(state=_np(_summary()), imported=len(new), per_rt=dict(per_rt), removed=len(old) - len(keep),
                      warnings=warns + w2, fn_groups=fns)

    @app.get("/api/ext/fn_groups")
    def ext_fn_get():
        with LOCK:
            return ok(text=scn()["basedata"].get("fn_groups_text", DEFAULT_FN_TEXT))

    @app.put("/api/ext/fn_groups")
    def ext_fn_put():
        with LOCK:
            scn()["basedata"]["fn_groups_text"] = (request.get_json(force=True) or {}).get("text", "")
            touched()
            return ok(groups=len(parse_fn_groups(scn()["basedata"]["fn_groups_text"])))

    # ── GroundStar shift types ─────────────────────────────────────────
    @app.post("/api/ext/gs_shifttypes")
    def ext_gs_shifttypes():
        mode = request.form.get("mode", "add")
        rt = request.form.get("rt") or "*"
        types = []
        for name, data in _files():
            types += read_shift_types(data, name)
        if not types:
            return err("No shift types found. Use Shifttype.Shifttype.GRule from a GroundStar scenario "
                       "folder, a .pls / .sft shift plan, or a text with HHMM-HHMM codes.")
        with LOCK:
            sm = scn()["shift_model"]
            old = sm.get("shift_types") or []
            if mode == "replace":
                old = [t for t in old if (t.get("rt") or "*") not in (rt, "*")] if rt != "*" else []
            have = {t["code"]: t for t in old}
            added = 0
            for t in types:
                row = {"code": t["code"], "desc": t["desc"] + (f" (days {t['days']})" if t["days"] else ""),
                       "start": t["start"], "end": t["end"], "break_rule": "AUTO" if sm.get("break_rules") else "*",
                       "fulltime": t["fulltime"], "rt": rt, "active": True, "days": t["days"], "source": "GroundStar"}
                if t["code"] in have:
                    have[t["code"]].update({k: row[k] for k in ("start", "end", "fulltime", "days")})
                else:
                    old.append(row)
                    have[t["code"]] = row
                    added += 1
            sm["shift_types"] = old
            touched()
            return ok(state=_np(_summary()), found=len(types), added=added,
                      codes=[t["code"] for t in types])

    # ── planner settings file ──────────────────────────────────────────
    @app.get("/api/ext/settings")
    def ext_settings_get():
        with LOCK:
            s = scn()
            d = {"format": "simplex-settings", "version": 1,
                 "saved": dt.datetime.now().isoformat(timespec="seconds"), "scenario": s.get("name", ""),
                 "station": s.get("station", ""),
                 "fn_groups_text": s["basedata"].get("fn_groups_text", DEFAULT_FN_TEXT)}
            for k in SETTINGS_KEYS:
                if k in s:
                    d[k] = s[k]
            b = json.dumps(_np(d), indent=1, ensure_ascii=False).encode("utf-8")
        name = (s.get("name") or "planner") + ".simplexsettings"
        return send_file(io.BytesIO(b), as_attachment=True, download_name=name.replace(" ", "_"),
                         mimetype="application/octet-stream")

    @app.post("/api/ext/settings")
    def ext_settings_put():
        name, data = _files()[0]
        try:
            d = json.loads(decode_text(data))
        except ValueError:
            try:
                d = json.loads(gzip.decompress(data).decode("utf-8"))
            except Exception:
                return err("This is not a Simplex settings file (.simplexsettings or .simplex).")
        parts = [p for p in (request.form.get("parts") or ",".join(SETTINGS_KEYS)).split(",") if p]
        with LOCK:
            s = scn()
            got = []
            for k in parts:
                if k in d:
                    s[k] = copy.deepcopy(d[k])
                    got.append(k)
            if "fn_groups_text" in d:
                s["basedata"]["fn_groups_text"] = d["fn_groups_text"]
            if "rules" in got:
                s["workloads"] = {}
            touched()
            return ok(state=_np(_summary()), applied=got)

    # ── plan files ──────────────────────────────────────────────────────
    @app.get("/api/ext/plan/<pid>")
    def ext_plan_get(pid):
        with LOCK:
            p = server._plan(pid)
            d = {"format": "simplex-plan", "version": 1, "week_start": scn()["week_start"],
                 "scenario": scn().get("name", ""), "plan": p}
            b = json.dumps(_np(d), ensure_ascii=False).encode("utf-8")
        return send_file(io.BytesIO(gzip.compress(b)), as_attachment=True,
                         download_name=f"{p['name']}.simplexplan".replace(" ", "_"),
                         mimetype="application/octet-stream")

    @app.post("/api/ext/plan_import")
    def ext_plan_import():
        out = []
        for name, data in _files():
            low = name.lower()
            with LOCK:
                s = scn()
                if low.endswith(".simplexplan") or data[:2] == b"\x1f\x8b" or data.lstrip()[:1] == b"{":
                    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
                    d = json.loads(raw.decode("utf-8"))
                    p = d["plan"] if "plan" in d else d
                    p = copy.deepcopy(p)
                    p["id"] = f"P{int(time.time() * 1000) % 10**9}{len(out)}"
                    shift_days = 0
                    if d.get("week_start") and d["week_start"] != s["week_start"]:
                        shift_days = (dt.date.fromisoformat(d["week_start"]) - dt.date.fromisoformat(s["week_start"])).days
                    p["name"] = p.get("name", "plan") + (f" (from {d.get('week_start')})" if shift_days else " (imported)")
                    p["kind_source"] = "file"
                    s["plans"].append(p)
                    p["kpi"] = shiftplan.kpis(p, s)
                    out.append({"file": name, "plan": p["id"], "shifts": len(p.get("shifts") or []),
                                "note": "Plan of another week: times are kept by weekday." if shift_days else ""})
                else:
                    from .pls import read_pls
                    pf = read_pls(data)
                    rt = request.form.get("rt") or pf.resource_type
                    if rt not in s["workloads"]:
                        rt_use = rt
                    else:
                        rt_use = rt
                    p = shiftplan.empty_plan(s, rt_use, f"{rt} from {name}")
                    ws = dt.date.fromisoformat(s["week_start"])
                    n_out = 0
                    for sh in pf.shifts:
                        day = (sh.date - ws).days
                        if not 0 <= day < 7:
                            day = sh.date.weekday()            # another week: keep the weekday
                            n_out += 1
                        b = int(sh.begin[:2]) * 60 + int(sh.begin[2:])
                        e = 1440 if sh.end == "2359" else int(sh.end[:2]) * 60 + int(sh.end[2:])
                        dur = (e - b) % 1440 or 1440
                        q = next((x for x in sh.qualifications if x != sh.resource_type), None) or \
                            (sh.qualifications[0] if sh.qualifications else rt)
                        planops.new_shift(p, day, b, dur, qual=q, locked=False)
                    shiftplan._number(p["shifts"])
                    try:
                        shiftplan.assign_tasks(p, s["shift_model"])
                    except Exception:
                        pass
                    p["status"] = "IMPORTED"
                    p["kpi"] = shiftplan.kpis(p, s)
                    s["plans"].append(p)
                    out.append({"file": name, "plan": p["id"], "shifts": len(p["shifts"]),
                                "note": f"{n_out} shift(s) were in another week and were placed by weekday." if n_out else ""})
                touched()
        with LOCK:
            return ok(state=_np(_summary()), plans=out)

    # ── every table of the base-data .mdb ─────────────────────────────
    @app.get("/api/basedata_raw")
    def ext_bd_raw_list():
        with LOCK:
            raw = scn()["basedata"].get("raw") or {}
            return ok(tables=[{"name": k, "rows": len(v.get("rows") or []), "columns": len(v.get("columns") or [])}
                              for k, v in sorted(raw.items())])

    @app.get("/api/basedata_raw/<path:name>")
    def ext_bd_raw_table(name):
        with LOCK:
            t = (scn()["basedata"].get("raw") or {}).get(name)
            if t is None:
                return err(f"table {name} not in the imported base data")
            return ok(name=name, columns=t["columns"], rows=t["rows"])

    @app.get("/api/basedata_export")
    def ext_bd_export():
        """All base data (planner tables + every .mdb table) as one Excel workbook."""
        from openpyxl import Workbook
        from . import basedata as bdm
        with LOCK:
            bd = scn()["basedata"]
            wb = Workbook()
            wb.remove(wb.active)
            used = set()

            def sheet(title):
                t = re.sub(r"[\\/*?:\[\]]", "_", title)[:31] or "Sheet"
                base, k = t, 1
                while t.lower() in used:
                    k += 1
                    t = f"{base[:28]}_{k}"
                used.add(t.lower())
                return wb.create_sheet(t)

            for key, label in bdm.BASEDATA_TABLES:
                rows = bd.get(key) or []
                if not rows:
                    continue
                ws = sheet(label)
                cols = list(rows[0].keys())
                ws.append(cols)
                for r in rows:
                    ws.append([", ".join(map(str, v)) if isinstance(v, (list, set, tuple)) else v for v in (r.get(c) for c in cols)])
            for name, t in sorted((bd.get("raw") or {}).items()):
                if not t.get("rows"):
                    continue
                ws = sheet("mdb " + name)
                ws.append(t["columns"])
                for r in t["rows"]:
                    ws.append(r)
            if not wb.sheetnames:
                wb.create_sheet("empty")
            out = io.BytesIO()
            wb.save(out)
        name = f"basedata_{(bd.get('name') or 'scenario')}.xlsx".replace(" ", "_")
        return send_file(io.BytesIO(out.getvalue()), as_attachment=True, download_name=name)

