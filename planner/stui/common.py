"""Shared helpers for the Simplex Planner Streamlit pages."""
from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from planner.st_engine import Engine, EngineError

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DAYN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WD_HELP = "* = all, digits 1-7 (1 = Monday), or a weekday group of the base data (e.g. WEEKEND)"


# ─────────────────────────────────────────────────────────────── engine/state
@st.cache_resource
def _registry() -> Dict[str, list]:
    """Engines of all browser sessions: {sid: [engine, last_used]} (survives page reloads)."""
    return {}


SESSION_TTL_H = 24


def eng() -> Engine:
    """The engine (scenario) of this browser session.  The session id is kept in the
    URL (?sid=…), so reloading the page or opening the link again keeps the work."""
    import os
    import time
    import uuid
    reg = _registry()
    sid = st.session_state.get("sid")
    if sid is None or sid not in reg:
        q = st.query_params.get("sid")
        if q and q in reg:
            sid = q
        else:
            sid = uuid.uuid4().hex
            e = Engine()
            start = os.environ.get("SIMPLEX_START_SCENARIO")
            if start and os.path.exists(start):            # optional default scenario for new sessions
                try:
                    with open(start, "rb") as fh:
                        e.load_scenario_bytes(os.path.basename(start), fh.read())
                except Exception:
                    pass
            reg[sid] = [e, time.time()]
            for k in [k for k, (_, t) in reg.items() if time.time() - t > SESSION_TTL_H * 3600]:
                reg.pop(k, None)
        st.session_state["sid"] = sid
    if st.query_params.get("sid") != sid:
        st.query_params["sid"] = sid
    reg[sid][1] = time.time()
    return reg[sid][0]


def S() -> dict:
    """Scenario summary (rules, shift model, plans, workloads …) for this run."""
    cache = st.session_state.get("_state_cache")
    if cache is None or cache[0] is not eng().scn or cache[1] != st.session_state.get("_state_ver", 0):
        st.session_state["_state_cache"] = (eng().scn, st.session_state.get("_state_ver", 0), eng().state())
    return st.session_state["_state_cache"][2]


def changed():
    st.session_state["_state_ver"] = st.session_state.get("_state_ver", 0) + 1


def flash(msg: str, kind: str = "success"):
    st.session_state.setdefault("_flash", []).append((kind, msg))


def show_flash():
    for kind, msg in st.session_state.pop("_flash", []):
        getattr(st, kind if kind in ("success", "info", "warning", "error") else "info")(msg)


def run(fn: Callable, *a, ok: Optional[str] = None, rerun: bool = True, **kw):
    """Call an engine function; show errors; refresh the page afterwards."""
    try:
        r = fn(*a, **kw)
    except EngineError as e:
        st.error(str(e))
        return None
    except Exception as e:                       # keep the app alive, show the cause
        st.exception(e)
        return None
    changed()
    if ok:
        flash(ok(r) if callable(ok) else ok)
    if rerun:
        st.rerun()
    return r


def current_rt() -> Optional[str]:
    s = S()
    rts = s["resource_types"]
    rt = st.session_state.get("rt")
    if rt not in rts:
        with_wl = [r for r, w in s["workloads"].items() if w.get("tasks") or w.get("hours")]
        with_rules = [r for r in rts if any(x.get("rt") == r and x.get("active", True)
                                            for k in ("static", "single", "multi") for x in s["rules"].get(k) or [])]
        rt = (with_wl or with_rules or rts or [None])[0]
        st.session_state["rt"] = rt
    return rt


def current_plan_id() -> Optional[str]:
    ids = [p["id"] for p in S()["plans"]]
    pid = st.session_state.get("plan_id")
    if pid not in ids:
        pid = ids[-1] if ids else None
        st.session_state["plan_id"] = pid
    return pid


# ───────────────────────────────────────────────────────────────── formatting
def hm(minutes) -> str:
    if minutes is None or (isinstance(minutes, float) and math.isnan(minutes)):
        return ""
    m = int(round(minutes))
    return f"{m // 60 % 24:02d}:{m % 60:02d}"


def dhm(minutes) -> str:
    """Minute of the week → 'Mon 06:30' (days past Sunday shown as +n)."""
    m = int(round(minutes))
    d = m // 1440
    return f"{DAYS[d] if 0 <= d < 7 else '+' + str(d)} {hm(m)}"


def fnum(x, nd=0) -> str:
    try:
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


# ─────────────────────────────────────────────────────────────── dataframes
def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that mix numbers and text are shown as text (Arrow cannot store them)."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            vals = df[c].dropna()
            kinds = {type(v).__name__ for v in vals}
            if len(kinds - {"NoneType"}) > 1 or kinds & {"list", "dict", "tuple"}:
                df[c] = df[c].map(lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else
                                  (", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)))
    return df


def show_df(df, **kw):
    if isinstance(df, pd.DataFrame):
        df = clean_df(df)
    return st.dataframe(df, **kw)


# ─────────────────────────────────────────────────────────────────── grids
def _cell(v, c):
    t = c.get("type", "text")
    if t == "bool":
        return bool(v) if v is not None and v != "" else False
    if t == "num":
        if v in (None, ""):
            return None
        try:
            f = float(v)
            return f
        except (TypeError, ValueError):
            return None
    if t == "list":
        return ", ".join(map(str, v)) if isinstance(v, (list, tuple, set)) else ("" if v is None else str(v))
    return "" if v is None else str(v)


def _back(v, c, old=None):
    t = c.get("type", "text")
    if t == "bool":
        return bool(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else False
    if t == "num":
        if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
            return None if old is None or old == "" else (0 if isinstance(old, (int, float)) else old)
        f = float(v)
        return int(f) if f.is_integer() else f
    if t == "list":
        return [x.strip() for x in str(v or "").split(",") if x.strip()]
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v)


def grid(key: str, rows: List[dict], cols: List[dict], new_row: Optional[Callable[[], dict]] = None,
         on_save: Optional[Callable[[List[dict]], Any]] = None, height: int = 460, save_label="Save",
         ok_msg="Saved") -> Optional[pd.DataFrame]:
    """Editable table. cols: dict(key, label, type=text|num|bool|select|list|ro, options, help).
    Unknown fields of the rows are kept when saving; deleted rows disappear."""
    data = []
    for i, r in enumerate(rows):
        d = {c["key"]: _cell(r.get(c["key"]), c) for c in cols}
        d["_row"] = i
        data.append(d)
    df = pd.DataFrame(data, columns=[c["key"] for c in cols] + ["_row"])
    cfg: Dict[str, Any] = {"_row": None}
    for c in cols:
        t, lbl, hlp = c.get("type", "text"), c.get("label", c["key"]), c.get("help")
        if t == "bool":
            cfg[c["key"]] = st.column_config.CheckboxColumn(lbl, help=hlp, default=False)
        elif t == "num":
            cfg[c["key"]] = st.column_config.NumberColumn(lbl, help=hlp, format=c.get("format"))
        elif t == "select":
            opts = list(dict.fromkeys([str(o) for o in (c.get("options") or [])] +
                                      [str(v) for v in df[c["key"]].dropna().unique() if str(v) != ""]))
            cfg[c["key"]] = st.column_config.SelectboxColumn(lbl, help=hlp, options=opts)
        else:
            cfg[c["key"]] = st.column_config.TextColumn(lbl, help=hlp)
    disabled = [c["key"] for c in cols if c.get("type") == "ro" or c.get("ro")] + ["_row"]
    edited = st.data_editor(df, key=key, column_config=cfg, hide_index=True, width="stretch", height=height,
                            num_rows="dynamic" if on_save else "fixed", disabled=disabled if on_save else True)
    if on_save is not None:
        c1, c2 = st.columns([1, 6])
        if c1.button(save_label, key=key + "_save", type="primary"):
            out = []
            for _, rec in edited.iterrows():
                idx = rec.get("_row")
                if idx is not None and not (isinstance(idx, float) and math.isnan(idx)) and 0 <= int(idx) < len(rows):
                    base = copy.deepcopy(rows[int(idx)])
                else:
                    base = new_row() if new_row else {}
                for c in cols:
                    if c.get("type") == "ro" or c.get("ro"):
                        continue
                    base[c["key"]] = _back(rec.get(c["key"]), c, base.get(c["key"]))
                out.append(base)
            run(on_save, out, ok=ok_msg)
        c2.caption(f"{len(rows):,} row(s) · add rows at the bottom, delete with the row checkbox, then {save_label}.")
    return edited


def report(rep: dict, xlsx: Optional[tuple] = None, key: str = "rep", height: int = 520):
    """Engine report {title, notes, columns, rows} as a table (+ Excel download)."""
    if not rep:
        return
    st.markdown(f"**{rep.get('title', '')}**" + (f"  \n{rep['notes']}" if rep.get("notes") else ""))
    cols = [str(c) for c in rep.get("columns") or []]
    seen = {}
    uniq = []
    for c in cols:
        n = seen.get(c, 0)
        uniq.append(c if n == 0 else f"{c} ({n + 1})")
        seen[c] = n + 1
    df = pd.DataFrame(rep.get("rows") or [], columns=uniq)
    show_df(df, hide_index=True, width="stretch", height=min(height, 38 + 35 * max(1, len(df))))
    if xlsx:
        export_button("Excel", xlsx[0], key=key + "_x", query=xlsx[1] if len(xlsx) > 1 else None)


def export_button(label: str, path: str, key: str, query: Optional[dict] = None, **more):
    """Two-step download: prepare the file on click, then offer it."""
    store = st.session_state.setdefault("_downloads", {})
    q = dict(query or {}, **more)
    c1, c2 = st.columns([1, 3])
    if c1.button(label, key=key + "_prep"):
        try:
            store[key] = eng().download(path, **q)
        except EngineError as e:
            st.error(str(e))
    if key in store:
        b, name, mt = store[key]
        c2.download_button(f"⬇ {name}", data=b, file_name=name, mime=mt, key=key + "_dl")


def uploads(label: str, types: List[str], key: str, multiple=False, help: Optional[str] = None):
    f = st.file_uploader(label, type=types, accept_multiple_files=multiple, key=key, help=help)
    if not f:
        return []
    fs = f if multiple else [f]
    return [(x.name, x.getvalue()) for x in fs]


def days_input(label: str, values: List[int], key: str) -> List[int]:
    st.caption(label)
    cols = st.columns(7)
    return [int(cols[i].number_input(DAYS[i], min_value=0, value=int(values[i] or 0), step=1, key=f"{key}_{i}"))
            for i in range(7)]


# ─────────────────────────────────────────────────────────────────── charts
def week_axis(n=2016, step=5):
    base = pd.Timestamp("2024-01-01")              # a Monday; labels show Mon..Sun
    return base + pd.to_timedelta(np.arange(n) * step, unit="m")


def curve_chart(series: Dict[str, Any], title="", height=320, day: Optional[int] = None, fill: Optional[str] = None):
    import plotly.graph_objects as go
    fig = go.Figure()
    for name, arr in series.items():
        y = np.asarray(arr, dtype=float)
        x = week_axis(len(y))
        if day is not None:
            sl = slice(day * 288, day * 288 + 288)
            x, y = x[sl], y[sl]
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line_shape="hv",
                                 fill="tozeroy" if name == fill else None))
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      legend=dict(orientation="h", y=1.08), hovermode="x unified")
    fig.update_xaxes(tickformat="%a %H:%M" if day is None else "%H:%M")
    st.plotly_chart(fig, width="stretch")


def gantt(bars: List[dict], height: Optional[int] = None, title: str = "", x0: Optional[int] = None, x1: Optional[int] = None):
    """bars: dict(row, start, end, color, label, hover) in minutes of the week."""
    import plotly.graph_objects as go
    if not bars:
        st.info("Nothing to show.")
        return
    base = pd.Timestamp("2024-01-01")
    rows = list(dict.fromkeys(b["row"] for b in bars))
    fig = go.Figure()
    by_color: Dict[str, List[dict]] = {}
    for b in bars:
        by_color.setdefault(b.get("color") or "#60a5fa", []).append(b)
    for color, bs in by_color.items():
        fig.add_trace(go.Bar(
            y=[b["row"] for b in bs], x=[(b["end"] - b["start"]) * 60000 for b in bs],
            base=[base + pd.Timedelta(minutes=b["start"]) for b in bs], orientation="h",
            marker=dict(color=color, line=dict(width=0.5, color="#334155")),
            text=[b.get("label", "") for b in bs], textposition="inside", insidetextanchor="start",
            hovertext=[b.get("hover", b.get("label", "")) for b in bs], hoverinfo="text", showlegend=False))
    fig.update_layout(barmode="overlay", height=height or max(260, 22 * len(rows) + 80), title=title,
                      margin=dict(l=10, r=10, t=40 if title else 10, b=10), bargap=0.25)
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(rows)), automargin=True)
    fig.update_xaxes(type="date", tickformat="%a %H:%M")
    if x0 is not None and x1 is not None:
        fig.update_xaxes(range=[base + pd.Timedelta(minutes=x0), base + pd.Timedelta(minutes=x1)])
    st.plotly_chart(fig, width="stretch")


def kpi_row(items: List[tuple]):
    cols = st.columns(len(items))
    for c, (label, value) in zip(cols, items):
        c.metric(label, value)


def job_runner(title: str, fn: Callable[[Callable[[str], None]], Any]):
    """Run a long engine job with a live log."""
    with st.status(title, expanded=True) as box:
        area = st.empty()
        lines: List[str] = []

        def log(m):
            lines.append(str(m))
            area.code("\n".join(lines[-40:]), language=None)

        try:
            r = fn(log)
        except EngineError as e:
            box.update(label=f"{title} — failed", state="error")
            st.error(str(e))
            return None
        except Exception as e:
            box.update(label=f"{title} — failed", state="error")
            st.exception(e)
            return None
        box.update(label=f"{title} — done", state="complete", expanded=False)
    changed()
    return r
