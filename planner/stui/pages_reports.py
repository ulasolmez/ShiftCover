"""Reports: flight / workload / shift reports, manpower, plan / task / shift comparison, historical trend."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .common import show_df, S, current_plan_id, current_rt, eng, export_button, fnum, report, show_flash


def page_reports():
    st.title("Reports")
    show_flash()
    s = S()
    lists = eng().get("/api/reports/list")
    t_f, t_w, t_s = st.tabs(["Flight reports", "Workload reports", "Shift reports"])
    with t_f:
        key = st.selectbox("Report", [k for k, _ in lists["flight"]], format_func=dict(lists["flight"]).get, key="rf_key")
        _show({"kind": "flight", "key": key}, "rf")
    with t_w:
        if not s["workloads"]:
            st.info("Calculate a workload first.")
        else:
            rts = list(s["workloads"])
            rt = st.selectbox("Resource type", rts, index=rts.index(current_rt()) if current_rt() in rts else 0, key="rw_rt")
            key = st.selectbox("Report", [k for k, _ in lists["workload"]], format_func=dict(lists["workload"]).get, key="rw_key")
            _show({"kind": "workload", "rt": rt, "key": key}, "rw")
    with t_s:
        if not s["plans"]:
            st.info("Create a shift plan first.")
        else:
            ids = [p["id"] for p in s["plans"]]
            pid = st.selectbox("Shift plan", ids, index=ids.index(current_plan_id()), key="rs_plan",
                               format_func=lambda i: next(f"{p['name']} [{p['rt']}]" for p in s["plans"] if p["id"] == i))
            key = st.selectbox("Report", [k for k, _ in lists["shift"]], format_func=dict(lists["shift"]).get, key="rs_key")
            _show({"kind": "shift", "plan": pid, "key": key}, "rs")


def _show(q, k):
    try:
        rep = eng().get("/api/reports", **q)["report"]
    except Exception as e:
        st.info(str(e))
        return
    report(rep, xlsx=("/api/reports/xlsx", q), key=k, height=640)


def page_compare():
    st.title("Compare")
    show_flash()
    s = S()
    t_plans, t_tasks, t_shifts, t_hist = st.tabs(["Plans (KPIs)", "Tasks", "Shifts", "Historical trend"])
    with t_plans:
        rows = eng().get("/api/compare")["rows"]
        if not rows:
            st.info("Create shift plans first.")
        else:
            df = pd.DataFrame(rows).drop(columns=["id"])
            show_df(df, hide_index=True, width="stretch")
            if len(rows) > 1:
                st.bar_chart(pd.DataFrame(rows).set_index("name")[["paid_hours"]])
    with t_tasks:
        opts = [(rt, f"Workload {rt}") for rt in s["workloads"]] + [("plan:" + p["id"], f"Plan {p['name']}") for p in s["plans"]]
        if not opts:
            st.info("Calculate a workload or create a plan first.")
        else:
            lab = dict(opts)
            c = st.columns(3)
            cur = c[0].selectbox("Current", [o for o, _ in opts], format_func=lab.get, key="ct_cur")
            ref = c[1].selectbox("Reference", [o for o, _ in opts], index=min(1, len(opts) - 1), format_func=lab.get, key="ct_ref")
            by = c[2].selectbox("By", ["desc", "qual", "phase", "kind", "actype"], key="ct_by",
                                format_func={"desc": "Task rule", "qual": "Qualification", "phase": "Phase", "kind": "Kind", "actype": "A/C type"}.get)
            q = {"cur": cur, "ref": ref, "by": by}
            report(eng().get("/api/analysis/task_compare", **q)["report"], xlsx=("/api/analysis/task_compare", {**q, "xlsx": 1}), key="ct")
    with t_shifts:
        ps = s["plans"]
        if len(ps) < 2:
            st.info("Create at least two shift plans.")
        else:
            names = {p["id"]: f"{p['name']} [{p['rt']}]" for p in ps}
            c = st.columns(2)
            cur = c[0].selectbox("Current", list(names), index=len(ps) - 1, format_func=names.get, key="cs_cur")
            ref = c[1].selectbox("Reference", list(names), format_func=names.get, key="cs_ref")
            q = {"cur": cur, "ref": ref}
            report(eng().get("/api/analysis/shift_compare", **q)["report"], xlsx=("/api/analysis/shift_compare", {**q, "xlsx": 1}), key="cs")
    with t_hist:
        rt = st.selectbox("Resource type", [""] + s["resource_types"], format_func=lambda r: r or "all", key="ht_rt")
        try:
            rep = eng().get("/api/analysis/history", **({"rt": rt} if rt else {}))["report"]
            report(rep, xlsx=("/api/analysis/history", {"xlsx": 1, **({"rt": rt} if rt else {})}), key="ht")
        except Exception as e:
            st.info(str(e))
