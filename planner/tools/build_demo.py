"""Build a read-only, single-file preview of Simplex Planner.

Captures the GET endpoints of a running planner (with a loaded scenario) and
inlines them together with the CSS/JS into one HTML page that works without
the server (exports and optimisation are disabled in the preview).

    python planner/tools/build_demo.py http://127.0.0.1:8765 out.html
"""
import json
import os
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
OUT = sys.argv[2] if len(sys.argv) > 2 else "simplex_planner_preview.html"
STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read().decode())


data = {}


def grab(path):
    try:
        data[path] = get(path)
    except Exception as e:  # noqa: BLE001
        print("skip", path, e)


grab("/api/state")
st = data["/api/state"]["state"]
for p in ("/api/flights", "/api/flights/gantt", "/api/reports/list", "/api/compare", "/api/scenario/list"):
    grab(p)
for key in st["basedata"]["counts"]:
    grab(f"/api/basedata/{key}")
lists = data["/api/reports/list"]
for k, _ in lists["flight"]:
    grab(f"/api/reports?kind=flight&key={k}")
for rt in st["workloads"]:
    grab(f"/api/workload/{rt}?by=qual")
    grab(f"/api/workload/{rt}")
    for k, _ in lists["workload"]:
        grab(f"/api/reports?kind=workload&key={k}&rt={rt}")
for p in st["plans"]:
    grab(f"/api/plans/{p['id']}")
    for k, _ in lists["shift"]:
        grab(f"/api/reports?kind=shift&key={k}&plan={p['id']}")

css = open(os.path.join(STATIC, "style.css"), encoding="utf-8").read()
js = "\n".join(open(os.path.join(STATIC, f), encoding="utf-8").read()
               for f in ("app.js", "grid.js", "gantt.js", "wizards.js"))
html = open(os.path.join(STATIC, "index.html"), encoding="utf-8").read()
html = html.replace('<link rel="stylesheet" href="/static/style.css">', f"<style>\n{css}\n</style>")
for f in ("app.js", "grid.js", "gantt.js", "wizards.js"):
    html = html.replace(f'<script src="/static/{f}"></script>\n', "")
    html = html.replace(f'<script src="/static/{f}"></script>', "")
payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
html = html.replace("</body>", f"<script>window.SIMPLEX_DEMO = {payload};</script>\n<script>\n{js}\n</script>\n</body>")
open(OUT, "w", encoding="utf-8").write(html)
print(f"wrote {OUT}: {len(html) / 1e6:.1f} MB, {len(data)} captured responses")
