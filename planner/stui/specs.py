"""Column definitions of every editable table (same fields as the desktop planner)."""
from __future__ import annotations

from .common import WD_HELP

B = lambda k, l, **kw: dict(key=k, label=l, type="bool", **kw)          # noqa: E731
N = lambda k, l, **kw: dict(key=k, label=l, type="num", **kw)           # noqa: E731
T = lambda k, l, **kw: dict(key=k, label=l, type="text", **kw)          # noqa: E731
SEL = lambda k, l, opts, **kw: dict(key=k, label=l, type="select", options=opts, **kw)  # noqa: E731
L = lambda k, l, **kw: dict(key=k, label=l, type="list", **kw)          # noqa: E731

RULE_COLS = {
    "static": [B("active", "Active"), T("desc", "Task Rule ID"), T("rt", "Resource Type"), T("start", "Start"), T("end", "End"),
               N("count", "Count"), N("setup", "Setup"), N("cleanup", "Cleanup"), T("weekdays", "Weekdays", help=WD_HELP),
               T("qual", "Qualification 1"), T("location", "Location"), T("color", "Task Color")],
    "single": [B("active", "Active"), T("desc", "R.Descr."), T("rt", "Resource Type"),
               SEL("phase", "Phase", ["Arrival", "Departure", "Groundtime"]), SEL("link", "Has Flight Link", ["*", "Yes", "No"]),
               T("airline", "Airline"), T("airline_group", "Airline Group"), T("not_airline", "Not Airline"),
               T("fn_group", "Flight-No. Group", help="GroundStar flight-number group (base data or Model → Flight-Number Groups)"),
               T("ftype", "Handling Type 1 (I/D)", help="code(s) or a flight-type group"),
               T("htype", "Handling Type 2 (S/C/M)", help="code(s) or a handling-type group, e.g. NO_MILITARY"),
               T("service", "Handling Type 3 (P/C/F…)", help="code(s) or a flight-function group, e.g. P_F_T"),
               T("not_htype", "Not Handling Type 2"), T("not_service", "Not Handling Type 3"),
               T("actype", "A/C Type"), T("actype_group", "A/C Group"), T("not_actype_group", "Not A/C Group"),
               T("routing", "Routing"), T("routing_group", "Routing Group"), T("trip", "Trip Number"),
               T("weekdays", "Weekdays", help=WD_HELP), N("min_gt", "Min. Ground Time"), N("max_gt", "Max. Ground Time"),
               N("min_pax", "Min. Tot. Pass."), N("max_pax", "Max. Tot. Pass."), N("start", "Start"), N("end", "End"),
               N("count", "Count"), N("setup", "Setup"), N("cleanup", "Cleanup"), T("color", "Task Color"),
               T("qual", "Qualification 1"), T("location", "Task Location"), T("group", "Rule Group"), N("priority", "Priority")],
    "multi": [B("active", "Active"), T("desc", "R.Descr."), T("rt", "Resource Type"), SEL("phase", "Phase", ["Departure", "Arrival"]),
              T("airline", "Airline"), T("airline_group", "Airline Group"), T("ftype", "Handling Type 1 (I/D)"),
              T("actype", "A/C Type"), T("actype_group", "A/C Group"), T("routing", "Routing"), T("weekdays", "Weekdays", help=WD_HELP),
              SEL("basis", "Basis", ["flights", "pax"], help="flights: factor people per flight · pax: per 100 passengers"),
              N("factor", "Factor"), N("start", "Start"), N("end", "End"), N("fill_gap", "Fill gap (min)"), N("min_len", "Min. length"),
              T("qual", "Qualification 1"), T("color", "Task Color")],
    "curve": [B("active", "Active"), T("desc", "R.Descr."), T("rt", "Resource Type"), T("qual", "Qualification"),
              T("weekdays", "Weekdays", help=WD_HELP), T("start", "Start"), T("end", "End"),
              N("adj_pct_round", "Adjust % incl. Rounding"), N("adj_pct", "Adjust % excl. Rounding"), N("offset", "Adjust Offset"),
              N("min_demand", "Min. Demand"), N("max_demand", "Max. Demand"), N("cut_peaks_min", "Cut Peaks of Width [min]"),
              N("smooth_min", "Smoothing Granularity [min]"), SEL("smooth_op", "Smoothing Operator", ["Average", "Minimum", "Maximum"])],
}
RULE_HELP = {
    "static": "Fixed daily tasks (coordinators, desks). End before start = crosses midnight.",
    "single": "Start/End are minutes from STA (Arrival), STD (Departure), or STA→STD (Groundtime). Within a Rule Group only the "
              "highest-priority matching rules apply. Lists: comma-separated, * = all. Handling types and weekdays also accept "
              "GroundStar group names from the base data.",
    "multi": "Pooled tasks: each matching flight adds Factor people from Start to End (minutes from STD/STA); the summed need is "
             "rounded up and cut into tasks.",
    "curve": "Applied to the demand curve before Simplex plans shifts, in table order: cut peaks, smoothing, adjust %, offset, min./max.",
}


def new_rule(kind, rt, rows):
    nid = max([int(r.get("id") or 0) for r in rows] + [0]) + 1
    base = {"id": nid, "active": True, "desc": "new rule", "rt": rt or "*", "phase": "Departure", "link": "*", "airline": "*",
            "airline_group": "*", "ftype": "*", "htype": "*", "service": "*", "actype": "*", "actype_group": "*", "routing": "*",
            "routing_group": "*", "trip": "*", "weekdays": "*", "start": "08:00" if kind == "static" else -60,
            "end": "16:00" if kind == "static" else 0, "count": 1, "setup": 0, "cleanup": 0, "qual": rt or "", "color": "#d946ef",
            "group": "", "priority": 10, "basis": "flights", "factor": 1, "fill_gap": 15, "min_len": 15}
    if kind == "curve":
        base = {"id": nid, "active": True, "desc": "curve rule", "rt": rt or "*", "qual": "*", "weekdays": "*", "start": "00:00",
                "end": "24:00", "smooth_op": "Maximum"}
    return base


SHIFT_TYPE_COLS = [B("active", "Active"), T("code", "Code"), T("desc", "R.Descr."), T("start", "Start"), T("end", "End"),
                   dict(key="dur", label="Duration", type="ro"), T("break_rule", "Break", help="* none · AUTO: longest matching break rule"),
                   B("fulltime", "Fulltime"), T("rt", "Resource Type"),
                   T("days", "Weekdays", help="empty = every day; digits 1-7 (1 = Monday), e.g. 12345")]
BREAK_COLS = [T("code", "Code"), T("desc", "R.Descr."), N("min_len", "Min. shift length (min)"), N("duration", "Duration (min)"),
              N("after_start", "Earliest: min after shift start"), N("before_end", "Latest: min before shift end"), B("paid", "Paid")]
CLASS_COLS = [T("code", "Class"), T("auto", "Auto: start window (HH:MM-HH:MM)"), L("members", "Extra shift codes (comma)")]
RESTRICTION_UNITS = ["Shift Count", "Shift Minutes incl. all Breaks", "Shift Minutes incl. paid Breaks", "Shift Hours incl. paid Breaks",
                     "Break Count", "Shift Start Times", "Shift End Times", "Shift Types Used"]
RESTRICTION_COLS = [B("active", "Active"), T("desc", "R.Descr."), T("rt", "Resource Type"), T("codes", "Shift Code(s)"),
                    T("classes", "Shift Type Class(es)"), T("weekdays", "Weekdays", help=WD_HELP),
                    B("multi_days", "Multi Days", help="count over all selected days together"),
                    SEL("unit", "Counting Unit", RESTRICTION_UNITS), SEL("mode", "Counting Mode", ["Starts", "Ends", "Overlaps"]),
                    T("start", "Interval Start Time"), T("end", "Interval End Time"), T("point", "Point in Time"),
                    N("min", "Min."), N("max", "Max."), N("min_pct", "Min. %"), N("max_pct", "Max. %"),
                    N("min_avg_len", "Min. Avg. Shift Length (h)"), N("max_avg_len", "Max. Avg. Shift Length (h)"),
                    N("cost", "Additional Costs", help="0 = hard rule; > 0 = soft, cost per violation")]
HEADCOUNT_COLS = [B("active", "Active"), T("desc", "R.Descr."), T("rt", "Resource Type"),
                  SEL("contract", "Working Contract", ["Full time head count", "Part time head count"]),
                  N("min_pct", "Min. %"), N("max_pct", "Max. %"), N("cost", "Additional Costs", help="0 = hard rule")]
STATIC_SHIFT_COLS = [B("active", "Active"), T("desc", "R. Descr."), T("rt", "Resource Type"), T("code", "Code (shift type)"),
                     T("start", "Start"), T("end", "End"), T("weekdays", "Weekdays", help=WD_HELP), N("count", "Count"),
                     T("qual", "Function / Qualif."), T("task_rule", "Task rule ID"), T("break_rule", "Break rule"),
                     T("date_from", "Min. start date"), T("date_to", "Max. start date")]
SURCHARGE_COLS = [B("active", "Active"), T("name", "Name"), T("rt", "Resource Type"), T("from", "From"), T("to", "To"),
                  T("weekdays", "Weekdays", help=WD_HELP), N("pct", "Surcharge %")]

CRIT_COLS = [B("active", "Active"), T("airline", "Airline"), T("airline_group", "Airline Group"), SEL("ad", "A/D", ["*", "A", "D"]),
             T("ftype", "Type (I/D)"), T("htype", "Handling"), T("actype", "A/C Type"), T("actype_group", "A/C Group"),
             T("routing", "Routing"), T("routing_group", "Routing Group"), T("trip", "Trip Number"),
             T("weekdays", "Weekdays", help=WD_HELP), T("from", "From", help="HH:MM"), T("to", "To"),
             T("date_from", "Date from"), T("date_to", "Date to"), N("priority", "Priority")]


def crit_row():
    return {"active": True, "airline": "*", "airline_group": "*", "ad": "*", "ftype": "*", "htype": "*", "actype": "*",
            "actype_group": "*", "routing": "*", "routing_group": "*", "trip": "*", "weekdays": "*", "from": "", "to": "",
            "date_from": "", "date_to": "", "priority": 0}


FLIGHT_RULE_META = {
    "defaults": ("Default Load Data", "Fills EMPTY seats / passengers of matching flights. lf = load factor % → pax = seats × lf. "
                 "delay = minutes added to the time. Highest priority, then the most specific rule wins.",
                 [N("seats", "Seats"), N("pax", "Pax"), N("lf", "Load factor %"), N("delay", "Delay (min)")]),
    "adjust": ("Load Data Adjustments", "Changes EXISTING figures of matching flights by +/- % and can delay flights. "
               "Use Restore load data to undo.",
               [N("pax_pct", "Pax ± %"), N("seats_pct", "Seats ± %"), B("cap_at_seats", "Cap pax at seats"), N("delay", "Delay (min)")]),
    "groundtime": ("Ground Time Rules", "Ground time of single legs (flights without a link) and of 'Set to default ground time'.",
                   [N("gt", "Ground time (min)")]),
}

MF_TABLES = {
    "markets": ("Markets", [B("active", "Active"), T("code", "ID"), T("name", "Description"), T("profile", "Arrival Profile"),
                            T("rt", "Res. Type"), T("sc", "Service Class"), T("sg", "Service Group"),
                            SEL("phase", "Phase", ["Departure", "Arrival", "Groundtime", "Ground. Dep.", "Ground. Arr."]),
                            T("airline", "Airline"), T("airline_group", "Airline Group"), T("ftype", "Flight Type (I/D)"),
                            T("actype", "A/C Type"), T("actype_group", "A/C Type Group"), T("routing", "Routing"),
                            T("routing_group", "Routing Group"), T("trip", "Flight No."), T("weekdays", "Weekdays", help=WD_HELP),
                            T("from", "Start Time"), T("to", "End Time"), N("priority", "Priority")]),
    "service_times": ("Service Times (or Factors)", [T("rt", "Res. Type"), T("sc", "Service Class"), T("sg", "Service Group"),
                                                    T("phase", "Phase"), T("ref_field", "Reference Field"),
                                                    N("service_time", "Service Time (min)"), N("factor", "Factor"),
                                                    T("ftype", "Flight Type"), T("htype", "Handling Type"), T("actype", "A/C Type"),
                                                    T("actype_group", "A/C Type Group"), T("routing", "Routing"),
                                                    T("routing_group", "Routing Group"), T("weekdays", "Weekdays"),
                                                    T("from", "Start Time"), T("to", "End Time"), N("priority", "Priority")]),
    "queue_lengths": ("Queue Length", [T("rt", "Res. Type"), T("sc", "Service Class"), T("sg", "Service Group"),
                                       N("queue_length", "Queue Length (min)"), T("service_level", "Service Level %")]),
    "occupations": ("Min./Max. Demand", [T("sc", "Service Class"), T("sg", "Service Group"), T("weekdays", "Weekdays", help=WD_HELP),
                                         T("start", "Start Time"), T("end", "End Time"), N("min", "Min. Demand"), N("max", "Max. Demand")]),
    "team_sizes": ("Team Sizes", [T("sc", "Service Class"), T("sg", "Service Group"), N("size", "Count")]),
    "deductions": ("Deductions", [T("rt", "Res. Type"), T("market", "Market"), T("ref_field", "Reference Field"),
                                  N("deduction", "Deduction", help="0–1 = share, > 1 = absolute")]),
}

FLIGHT_EDIT_COLS = [T("date", "Date"), T("time", "Time"), T("airline", "Airline"), T("number", "No"), T("suffix", "Sfx"),
                    SEL("ad", "A/D", ["A", "D"]), SEL("ftype", "Type", ["", "I", "D"]), SEL("htype", "Handling", ["", "S", "C", "M"]),
                    T("service", "Service"), T("actype", "A/C"), T("routing", "Routing"), N("seats", "Seats"), N("pax", "Pax"),
                    dict(key="partner", label="Linked", type="ro"), dict(key="gt", label="GT", type="ro"),
                    dict(key="def_gt", label="Def. GT", type="ro"), B("excluded", "Excluded"), T("remark", "Remark"),
                    dict(key="id", label="Id", type="ro")]
