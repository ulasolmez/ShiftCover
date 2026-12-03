"""Simplex Planner engine for the Streamlit app.

The planner's engine is the Flask app in ``planner.server`` (+ ``server_ext``):
every feature of the desktop planner is one of its routes.  Streamlit calls the
same routes in-process through Flask's test client, so both front-ends behave
identically.  Each browser session owns its own scenario: before a call the
session's scenario is put into the engine, afterwards it is taken back.

Long jobs (Simplex shift planning, rosters, batch scripts) run here directly
(OR-Tools, multi-threaded) and report progress through a ``log`` callback.
"""
from __future__ import annotations

import copy
import io
import json
import os
import re
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import scenario as scenario_mod
from . import server
from . import server_ext

# No autosave threads in the Streamlit build: each session keeps its scenario
# in memory; users save to their scenario folder or download a .simplex file.
server._autosave = lambda: None
_CALL_LOCK = threading.RLock()


class EngineError(Exception):
    pass


class Response:
    def __init__(self, status: int, headers: Dict[str, str], body: bytes):
        self.status, self.headers, self.body = status, headers, body

    @property
    def ok(self):
        return self.status < 400

    def json(self) -> dict:
        try:
            return json.loads(self.body.decode("utf-8"))
        except Exception:
            return {}

    @property
    def filename(self) -> str:
        cd = self.headers.get("Content-Disposition", "")
        m = re.search(r"filename\*=UTF-8''([^;]+)", cd) or re.search(r'filename="?([^";]+)"?', cd)
        if m:
            from urllib.parse import unquote
            return unquote(m.group(1))
        return "download"

    @property
    def mimetype(self) -> str:
        return self.headers.get("Content-Type", "application/octet-stream").split(";")[0]


class Engine:
    """One scenario + the engine routes, for one Streamlit session."""

    def __init__(self, scn: Optional[dict] = None, file: Optional[str] = None):
        self.scn = scn if scn is not None else scenario_mod.new_scenario()
        self.file = file
        self.dirty = False
        self._client = server.app.test_client()

    # ------------------------------------------------------------ raw calls
    def call(self, method: str, path: str, json_body: Any = None, files: Optional[List[Tuple[str, str, bytes]]] = None,
             form: Optional[dict] = None, query: Optional[dict] = None) -> Response:
        kw: Dict[str, Any] = {}
        if query:
            kw["query_string"] = {k: v for k, v in query.items() if v is not None}
        if files is not None or form is not None:
            data: Dict[str, Any] = {k: str(v) for k, v in (form or {}).items()}
            for field, name, content in files or []:
                item = (io.BytesIO(content), name)
                if field in data:
                    prev = data[field]
                    data[field] = (prev if isinstance(prev, list) else [prev]) + [item]
                else:
                    data[field] = item
            kw["data"] = data
            kw["content_type"] = "multipart/form-data"
        elif json_body is not None:
            kw["data"] = json.dumps(json_body, default=_json_default)
            kw["content_type"] = "application/json"
        with _CALL_LOCK, server.LOCK:
            saved = dict(server.STATE)
            server.STATE.update(scn=self.scn, file=self.file, dirty=self.dirty)
            try:
                r = self._client.open(path, method=method.upper(), **kw)
                resp = Response(r.status_code, dict(r.headers), r.get_data())
                r.close()
            finally:
                self.scn = server.STATE["scn"]
                self.file = server.STATE["file"]
                self.dirty = server.STATE["dirty"]
                server.STATE.clear()
                server.STATE.update(saved)
        return resp

    def _json(self, method, path, **kw) -> dict:
        r = self.call(method, path, **kw)
        j = r.json()
        if not r.ok or (isinstance(j, dict) and j.get("ok") is False):
            raise EngineError(j.get("error") if isinstance(j, dict) and j.get("error") else f"{path}: HTTP {r.status}")
        return j

    def get(self, path, **query) -> dict:
        return self._json("GET", path, query=query or None)

    def post(self, path, body=None) -> dict:
        return self._json("POST", path, json_body=body if body is not None else {})

    def put(self, path, body=None) -> dict:
        return self._json("PUT", path, json_body=body if body is not None else {})

    def delete(self, path) -> dict:
        return self._json("DELETE", path)

    def upload(self, path, files: List[Tuple[str, bytes]], field="file", **form) -> dict:
        return self._json("POST", path, files=[(field, n, b) for n, b in files], form=form)

    def download(self, path, **query) -> Tuple[bytes, str, str]:
        r = self.call("GET", path, query=query or None)
        if not r.ok:
            raise EngineError(r.json().get("error") or f"{path}: HTTP {r.status}")
        if r.mimetype == "application/json" and "attachment" not in r.headers.get("Content-Disposition", ""):
            j = r.json()
            if j.get("ok") is False:
                raise EngineError(j.get("error"))
        return r.body, r.filename, r.mimetype

    # ------------------------------------------------------------- helpers
    def state(self) -> dict:
        return self.get("/api/state")["state"]

    def plan(self, pid: str) -> dict:
        return self.get(f"/api/plans/{pid}")["plan"]

    def plan_edit(self, pid: str, action: str, data: Optional[dict] = None) -> dict:
        return self.post(f"/api/plans/{pid}/edit", {"action": action, "data": data or {}})

    # ----------------------------------------------------------------- jobs
    def create_plan(self, o: dict, log: Callable[[str], None] = print) -> str:
        """Simplex shift planning (same as /api/plans/create, run here)."""
        from . import shiftplan
        s = self.scn
        snap = {"workloads": copy.deepcopy({o["rt"]: s["workloads"].get(o["rt"])}),
                "shift_model": copy.deepcopy(s["shift_model"]),
                "manpower": dict(s["manpower"]),
                "rules": {"curve": copy.deepcopy(s["rules"].get("curve") or [])},
                "basedata": {"network": s["basedata"].get("network")},
                "week_start": s["week_start"],
                "plans": [p for p in s["plans"] if p["id"] in
                          (o.get("replan_from"), o.get("previous_plan"), o.get("reference_plan"))]}
        t0 = time.time()
        plan = shiftplan.create_plan(snap, o, log=lambda m: log(f"{time.time() - t0:6.1f}s  {m}"))
        s["plans"].append(plan)
        self.dirty = True
        return plan["id"]

    def build_roster(self, pid: str, o: dict, log: Callable[[str], None] = print) -> dict:
        from . import rosters
        p = next(p for p in self.scn["plans"] if p["id"] == pid)
        t0 = time.time()
        res = rosters.build_roster(copy.deepcopy(p), o, log=lambda m: log(f"{time.time() - t0:6.1f}s  {m}"))
        res["options"] = o
        p["roster"] = res
        self.dirty = True
        return res

    def run_batch(self, text: str, name: str = "script", log: Callable[[str], None] = print, adopt=True) -> dict:
        from . import batch
        r = batch.Runner(scn=copy.deepcopy(self.scn), base_dir=server_ext.SCRIPT_DIR, scenario_dir=server.SCN_DIR,
                         history_path=server_ext.HISTORY, log=log, scripts=server_ext._scripts())
        r.file = os.path.join(server.SCN_DIR, self.file) if self.file else None
        r.run_text(text, name or "script")
        r.log(f"Done. {len(r.outputs)} file(s) written.")
        if r.scn is not None and adopt:
            self.scn = r.scn
            self.file = os.path.basename(r.file) if r.file else None
            self.dirty = True
        return {"plan": r.plan_id, "outputs": r.outputs}

    # ------------------------------------------------------------ scenario
    def scenario_bytes(self) -> bytes:
        b, _, _ = self.download("/api/scenario/download")
        return b

    def load_scenario_bytes(self, name: str, data: bytes) -> dict:
        return self.upload("/api/scenario/open", [(name, data)])


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)
