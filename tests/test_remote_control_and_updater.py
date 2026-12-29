"""Tests for All-in-One launcher, VPS auto-updater, remote hot control, and yellow upload warnings."""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_DIR = REPO_ROOT / "scripts" / "production"
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))


def test_worker_launcher_is_stdlib_only() -> None:
    path = PROD_DIR / "worker_launcher.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.add(node.module.split(".")[0])
    stdlib = sys.stdlib_module_names | {"__future__"}
    non_stdlib = sorted(m for m in imports if m not in stdlib)
    assert not non_stdlib, f"worker_launcher.py imports non-stdlib modules: {non_stdlib}"


def test_update_member_whitelist_security() -> None:
    import worker_launcher
    import monitor_server

    for fn in (worker_launcher.is_safe_update_member, monitor_server._is_safe_update_member):
        assert fn("VERSION.json") is True
        assert fn("scripts/production/worker_daemon.py") is True
        assert fn("configs/robots/robot_03_putty_spray.yaml") is True
        assert fn("assets/robots/P320_Max_mjcf/p320_max.xml") is True

        for bad in (
            "",
            "../evil.py",
            "scripts/../../evil.py",
            "/etc/passwd",
            "C:/Windows/System32/cmd.exe",
            "scripts\\production\\a.py",
            "machine_config.json",
            "output_data/spray/foo.json",
            "outputs/smoke_test/a.mp4",
            "runtime/python/python.exe",
            "_updates/pending_update.json",
            "collected_packs/a.zip",
            "random_root.exe",
            "scripts/",
        ):
            assert fn(bad) is False, f"Expected rejected path: {bad}"


def test_apply_pending_update_roundtrip_and_tamper_reject(tmp_path: Path) -> None:
    import worker_launcher

    # Seed fake pack root
    (tmp_path / "scripts" / "production").mkdir(parents=True)
    (tmp_path / "output_data" / "spray").mkdir(parents=True)
    cfg = tmp_path / "machine_config.json"
    cfg.write_text(json.dumps({"pc_id": "PC-TEST", "upload_target": "http://172.17.40.22:8766"}), encoding="utf-8")
    data_marker = tmp_path / "output_data" / "spray" / "keep_me.txt"
    data_marker.write_text("precious_data", encoding="utf-8")
    target_py = tmp_path / "scripts" / "production" / "sample_mod.py"
    target_py.write_text("VAL = 1\n", encoding="utf-8")
    (tmp_path / "VERSION.json").write_text(json.dumps({"version": "1.0.0"}), encoding="utf-8")

    # Build valid bundle
    bundle = tmp_path / "_updates" / "pending_bundle.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.writestr("VERSION.json", json.dumps({"version": "2.0.0"}))
        zf.writestr("scripts/production/sample_mod.py", "VAL = 2\n")
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()

    # 1. Tampered SHA must be rejected without modifying target_py
    (tmp_path / "_updates" / "pending_update.json").write_text(
        json.dumps({"version": "2.0.0", "sha256": "0" * 64, "bundle_path": str(bundle)}),
        encoding="utf-8",
    )
    ok, msg = worker_launcher.apply_pending_update(tmp_path)
    assert ok is False and "SHA-256" in msg
    assert target_py.read_text(encoding="utf-8") == "VAL = 1\n"

    # 2. Valid SHA applies cleanly, backs up old file, preserves config & data
    (tmp_path / "_updates" / "pending_update.json").write_text(
        json.dumps({"version": "2.0.0", "sha256": sha, "bundle_path": str(bundle)}),
        encoding="utf-8",
    )
    ok, ver = worker_launcher.apply_pending_update(tmp_path)
    assert ok is True and ver == "2.0.0"
    assert target_py.read_text(encoding="utf-8") == "VAL = 2\n"
    assert json.loads((tmp_path / "VERSION.json").read_text(encoding="utf-8"))["version"] == "2.0.0"
    assert json.loads(cfg.read_text(encoding="utf-8"))["pc_id"] == "PC-TEST"
    assert data_marker.read_text(encoding="utf-8") == "precious_data"
    backups = list((tmp_path / "_updates").glob("backup_*"))
    assert len(backups) == 1
    assert (backups[0] / "scripts" / "production" / "sample_mod.py").read_text(encoding="utf-8") == "VAL = 1\n"


def test_monitor_control_inheritance_yellow_warning_and_update_api(tmp_path: Path) -> None:
    import monitor_server

    old_vals = (
        monitor_server._CONTROL_FILE,
        monitor_server._UPDATES_DIR,
        monitor_server._STATE_FILE,
        monitor_server._SNAPSHOT_FILE,
        monitor_server._AUTH_USER,
        monitor_server._AUTH_PASS,
    )
    monitor_server._CONTROL_FILE = tmp_path / "cluster_control.json"
    monitor_server._UPDATES_DIR = tmp_path / "updates"
    monitor_server._STATE_FILE = tmp_path / "cluster_state.json"
    monitor_server._SNAPSHOT_FILE = tmp_path / "dash.html"
    monitor_server._AUTH_USER = "kelan"
    monitor_server._AUTH_PASS = "kelan@123"
    with monitor_server._LOCK:
        monitor_server._NODES.clear()
        monitor_server._CONTROL.clear()
        monitor_server._CONTROL.update(monitor_server._default_control())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), monitor_server.MonitorHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    auth_hdr = "Basic " + base64.b64encode(b"kelan:kelan@123").decode("ascii")

    def _req(method: str, path: str, body: bytes | None = None, ctype: str = "application/json"):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=body,
            headers={"Authorization": auth_hdr, "Content-Type": ctype},
            method=method,
        )
        return urllib.request.urlopen(req, timeout=5)

    try:
        # Global control update
        with _req("POST", "/api/control/global", json.dumps({"run_mode": "upload_only", "workers": "4", "upload_target_mode": "custom", "upload_target": "http://172.17.40.99:8766"}).encode("utf-8")) as r:
            assert r.status == 200
            assert json.loads(r.read())["revision"] == 1

        # Per-node override
        with _req("POST", "/api/control/node", json.dumps({"pc_id": "PC-A", "overrides": {"run_mode": "produce_and_upload", "workers": "6"}}).encode("utf-8")) as r:
            assert r.status == 200

        # Heartbeat returns effective merged control (PC-A overrides, PC-B inherits global)
        hb_a = {"pc_id": "PC-A", "ts": time.time(), "upload_target": "http://172.17.40.99:8766", "upload_status": "waiting_server", "upload_notice": "上传服务未运行，等待连接", "pending_uploads": 2, "ready_packs": 2}
        with _req("POST", "/api/heartbeat", json.dumps(hb_a).encode("utf-8")) as r:
            resp_a = json.loads(r.read())
            assert resp_a["ok"] is True
            assert resp_a["control"]["run_mode"] == "produce_and_upload"
            assert resp_a["control"]["workers"] == "6"
            assert resp_a["control"]["upload_target"] == "http://172.17.40.99:8766"

        with _req("POST", "/api/heartbeat", json.dumps({"pc_id": "PC-B"}).encode("utf-8")) as r:
            resp_b = json.loads(r.read())
            assert resp_b["control"]["run_mode"] == "upload_only"
            assert resp_b["control"]["workers"] == "4"

        # Dashboard HTML shows yellow warning badge and NOT red errtxt for waiting_server
        html_txt = monitor_server._render_dashboard_html(live_mode=False).decode("utf-8")
        assert "上传服务未运行" in html_txt
        assert "badge warn" in html_txt
        assert '<span class="errtxt"' not in html_txt

        # Reset PC-A back to global
        with _req("POST", "/api/control/node", json.dumps({"pc_id": "PC-A", "reset": True}).encode("utf-8")) as r:
            assert r.status == 200
        assert monitor_server._effective_control_for_node("PC-A")["run_mode"] == "upload_only"

        # Upload unsafe ZIP -> must be rejected with 400
        bad_buf = io.BytesIO()
        with zipfile.ZipFile(bad_buf, "w") as zf:
            zf.writestr("machine_config.json", "{}")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _req("POST", "/api/updates/upload?version=9.9.9", bad_buf.getvalue(), ctype="application/zip")
        assert exc_info.value.code == 400

        # Upload valid ZIP -> manifest & download & push succeed
        good_buf = io.BytesIO()
        with zipfile.ZipFile(good_buf, "w") as zf:
            zf.writestr("VERSION.json", json.dumps({"version": "2026.12.29.9"}))
            zf.writestr("scripts/production/demo.py", "X = 42\n")
        good_bytes = good_buf.getvalue()
        good_sha = hashlib.sha256(good_bytes).hexdigest()
        with _req("POST", "/api/updates/upload?notes=test", good_bytes, ctype="application/zip") as r:
            mf = json.loads(r.read())["manifest"]
            assert mf["version"] == "2026.12.29.9"
            assert mf["sha256"] == good_sha

        with _req("GET", "/api/updates/download") as r:
            assert hashlib.sha256(r.read()).hexdigest() == good_sha

        with _req("POST", "/api/updates/push", json.dumps({"scope": "global", "version": "2026.12.29.9", "apply_mode": "graceful"}).encode("utf-8")) as r:
            assert r.status == 200
        assert monitor_server._effective_control_for_node("PC-A")["desired_version"] == "2026.12.29.9"
    finally:
        srv.shutdown()
        srv.server_close()
        (
            monitor_server._CONTROL_FILE,
            monitor_server._UPDATES_DIR,
            monitor_server._STATE_FILE,
            monitor_server._SNAPSHOT_FILE,
            monitor_server._AUTH_USER,
            monitor_server._AUTH_PASS,
        ) = old_vals
        with monitor_server._LOCK:
            monitor_server._NODES.clear()
            monitor_server._CONTROL.clear()
            monitor_server._CONTROL.update(monitor_server._default_control())


def test_upload_worker_waits_without_error_then_hot_switches(tmp_path: Path) -> None:
    try:
        import worker_daemon
    except ImportError as exc:
        pytest.skip(f"Optional runtime dep missing: {exc}")

    # Create a tiny valid pending pack
    pack_dir = tmp_path / "ready_to_copy" / "spray_S000_20261229_000000_abcdef12_v3"
    pack_dir.mkdir(parents=True)
    (pack_dir / "episode_meta.json").write_text('{"station_id":"S000"}', encoding="utf-8")
    (pack_dir / "READY.ok").write_text('{"pack_name":"test"}', encoding="utf-8")

    # Find a guaranteed-closed local port first
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    dead_port = s.getsockname()[1]
    s.close()

    # Spin up a minimal mock collector HTTP server on another port
    received: list[str] = []

    class _MockCollector(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            body = json.dumps({"complete": False, "existing": {}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_PUT(self):
            ln = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(ln)
            received.append(self.path)
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(ln)
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    col_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockCollector)
    live_port = col_srv.server_address[1]
    ct = threading.Thread(target=col_srv.serve_forever, daemon=True)
    ct.start()

    lock = threading.Lock()
    wake = threading.Event()
    stop = threading.Event()
    cfg = {
        "version": 0,
        "target": f"http://127.0.0.1:{dead_port}",
        "user": "kelan",
        "pass": "kelan@123",
        "delete_after_upload": False,
        "paused": False,
        "pending_update": False,
    }
    state = {"status": "idle", "state": "", "notice": "", "last_error": "", "uploaded_deleted": 0}
    ut = threading.Thread(target=worker_daemon._upload_worker_loop, args=(tmp_path, cfg, lock, wake, state, stop), daemon=True)
    ut.start()

    try:
        # 1. Wait until uploader reports waiting_server with EMPTY last_error
        deadline = time.time() + 10.0
        while time.time() < deadline and state["status"] != "waiting_server":
            time.sleep(0.1)
        assert state["status"] == "waiting_server"
        assert state["last_error"] == ""
        assert "等待连接" in state["notice"]
        assert not (pack_dir / "UPLOADED.ok").exists()

        # 2. Hot-switch upload target to live mock collector & wake immediately
        with lock:
            cfg["target"] = f"http://127.0.0.1:{live_port}"
            cfg["version"] = 1
        wake.set()

        deadline = time.time() + 10.0
        while time.time() < deadline and not (pack_dir / "UPLOADED.ok").exists():
            time.sleep(0.1)
        assert (pack_dir / "UPLOADED.ok").exists()
        assert len(received) >= 2
        assert state["status"] == "idle"
        assert state["last_error"] == ""
    finally:
        stop.set()
        wake.set()
        ut.join(timeout=3.0)
        col_srv.shutdown()
        col_srv.server_close()


def test_purge_uploaded_local_packs_strictly_preserves_pending_and_ledger(tmp_path: Path) -> None:
    try:
        import worker_daemon
    except ImportError as exc:
        pytest.skip(f"Optional runtime dep missing: {exc}")

    # Simulate All-in-One output_data/putty + legacy output_data/ready_to_copy
    out_root = tmp_path / "output_data" / "putty"
    uploaded_pack = out_root / "ready_to_copy" / "putty_S000_20261229_000001_aaaa1111_v3"
    uploaded_pack.mkdir(parents=True)
    (uploaded_pack / "READY.ok").write_text("{}", encoding="utf-8")
    (uploaded_pack / "UPLOADED.ok").write_text("{}", encoding="utf-8")
    (uploaded_pack / "data.bin").write_bytes(b"x" * 4096)

    pending_pack = out_root / "ready_to_copy" / "putty_S001_20261229_000002_bbbb2222_v3"
    pending_pack.mkdir(parents=True)
    (pending_pack / "READY.ok").write_text("{}", encoding="utf-8")
    (pending_pack / "data.bin").write_bytes(b"y" * 2048)

    legacy_uploaded = tmp_path / "output_data" / "ready_to_copy" / "spray_S002_20261229_000003_cccc3333_v3"
    legacy_uploaded.mkdir(parents=True)
    (legacy_uploaded / "READY.ok").write_text("{}", encoding="utf-8")
    (legacy_uploaded / "UPLOADED.ok").write_text("{}", encoding="utf-8")
    (legacy_uploaded / "data.bin").write_bytes(b"z" * 1024)

    legacy_pending = tmp_path / "output_data" / "ready_to_copy" / "spray_S003_20261229_000004_dddd4444_v3"
    legacy_pending.mkdir(parents=True)
    (legacy_pending / "READY.ok").write_text("{}", encoding="utf-8")

    ledger = out_root / "completed_ledger" / "PC-1_ep_000001.json"
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"duration_hours":0.1}', encoding="utf-8")

    # Verify stats count ONLY packs with BOTH READY.ok & UPLOADED.ok
    cnt, _ = worker_daemon._count_uploaded_local_stats(out_root)
    assert cnt == 2

    # Verify pending scan finds BOTH new-layout and legacy-layout un-uploaded packs
    pend_list, up_local = worker_daemon._scan_pending_upload_packs(out_root)
    assert {p.name for p in pend_list} == {pending_pack.name, legacy_pending.name}
    assert up_local == 2

    # Purge MUST delete ONLY the 2 uploaded packs, keeping pending packs & ledger intact
    res = worker_daemon._purge_uploaded_local_packs(out_root)
    assert res["deleted_packs"] == 2
    assert not uploaded_pack.exists()
    assert not legacy_uploaded.exists()
    assert pending_pack.exists()
    assert legacy_pending.exists()
    assert ledger.exists()


def test_monitor_purge_uploaded_endpoint_and_nonces(tmp_path: Path) -> None:
    import monitor_server

    old_vals = (monitor_server._CONTROL_FILE, monitor_server._AUTH_USER, monitor_server._AUTH_PASS)
    monitor_server._CONTROL_FILE = tmp_path / "cluster_control.json"
    monitor_server._AUTH_USER = "kelan"
    monitor_server._AUTH_PASS = "kelan@123"
    with monitor_server._LOCK:
        monitor_server._NODES.clear()
        monitor_server._CONTROL.clear()
        monitor_server._CONTROL.update(monitor_server._default_control())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), monitor_server.MonitorHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    auth_hdr = "Basic " + base64.b64encode(b"kelan:kelan@123").decode("ascii")

    def _post(path: str, obj: dict) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(obj).encode("utf-8"),
            headers={"Authorization": auth_hdr, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    try:
        rg = _post("/api/control/purge_uploaded", {"scope": "global"})
        assert rg["ok"] is True and rg["nonce"]
        rn = _post("/api/control/purge_uploaded", {"scope": "node", "pc_id": "PC-X"})
        assert rn["ok"] is True and rn["nonce"]

        eff_x = monitor_server._effective_control_for_node("PC-X")
        eff_y = monitor_server._effective_control_for_node("PC-Y")
        assert eff_x["purge_uploaded_nonces"] == [rg["nonce"], rn["nonce"]]
        assert eff_y["purge_uploaded_nonces"] == [rg["nonce"]]
    finally:
        srv.shutdown()
        srv.server_close()
        monitor_server._CONTROL_FILE, monitor_server._AUTH_USER, monitor_server._AUTH_PASS = old_vals
        with monitor_server._LOCK:
            monitor_server._CONTROL.clear()
            monitor_server._CONTROL.update(monitor_server._default_control())


def test_vps_pack_is_self_contained_with_embedded_update_bundle() -> None:
    import build_vps_pack

    build_vps_pack.main()
    zp = build_vps_pack.OUT_ZIP
    assert zp.is_file()
    with zipfile.ZipFile(zp, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert "kelan_monitor_vps/monitor_server.py" in names
        assert "kelan_monitor_vps/install_vps.sh" in names
        assert "kelan_monitor_vps/DEPLOY_VPS_README.md" in names
        assert "kelan_monitor_vps/updates/bundle.zip" in names
        assert "kelan_monitor_vps/updates/manifest.json" in names
        bundle_bytes = zf.read("kelan_monitor_vps/updates/bundle.zip")
        mf = json.loads(zf.read("kelan_monitor_vps/updates/manifest.json").decode("utf-8"))
        assert hashlib.sha256(bundle_bytes).hexdigest() == mf["sha256"]
        inst_txt = zf.read("kelan_monitor_vps/install_vps.sh").decode("utf-8")
        assert "updates/bundle.zip" in inst_txt
        assert "\r\n" not in inst_txt


def test_monitor_distinguishes_new_and_legacy_nodes_and_hides_ctrl_btn(tmp_path: Path) -> None:
    import monitor_server

    old_upd = monitor_server._UPDATES_DIR
    upd_dir = tmp_path / "updates"
    upd_dir.mkdir(parents=True)
    (upd_dir / "bundle.zip").write_bytes(b"PK")
    (upd_dir / "manifest.json").write_text(json.dumps({"version": "2026.12.29.2", "sha256": "a" * 64}), encoding="utf-8")
    monitor_server._UPDATES_DIR = upd_dir

    now = time.time()
    latest_node = {
        "pc_id": "PC-LATEST-119",
        "ts": now,
        "code_version": "2026.12.29.2",
        "control_revision": 1,
        "can_self_update": True,
        "gpu_name": "RTX 2080 Ti",
        "workers": 7,
        "hours_mode": "sim_1x",
        "num_cameras": 3,
        "ready_packs": 3,
        "upload_target": "",
    }
    outdated_node = {
        "pc_id": "PC-OUTDATED-22",
        "ts": now,
        "code_version": "2026.12.29.1",
        "control_revision": 1,
        "can_self_update": True,
        "gpu_name": "RTX 2060",
        "workers": 3,
        "hours_mode": "sim_1x",
        "num_cameras": 3,
        "ready_packs": 3,
        "upload_target": "",
    }
    legacy_node = {
        "pc_id": "PC-OLD-230",
        "ts": now,
        "gpu_name": "RTX 2080 Ti",
        "workers": 7,
        "hours_mode": "sim_1x",
        "num_cameras": 3,
    }
    with monitor_server._LOCK:
        monitor_server._NODES.clear()
        monitor_server._NODES["PC-LATEST-119"] = latest_node
        monitor_server._NODES["PC-OUTDATED-22"] = outdated_node
        monitor_server._NODES["PC-OLD-230"] = legacy_node
    try:
        html_txt = monitor_server._render_dashboard_html(live_mode=False).decode("utf-8")
        latest_row = html_txt.split("PC-LATEST-119", 1)[1].split("</tr>", 1)[0]
        outdated_row = html_txt.split("PC-OUTDATED-22", 1)[1].split("</tr>", 1)[0]
        old_row = html_txt.split("PC-OLD-230", 1)[1].split("</tr>", 1)[0]

        # Latest controllable node: NO badge, HAS 控制 button, shows 未配置上传
        assert "openNodeCtrl" in latest_row
        assert ">新版" not in latest_row
        assert ">待更新<" not in latest_row
        assert ">旧版<" not in latest_row
        assert "未配置上传" in latest_row

        # Outdated controllable node: HAS 待更新 badge & 控制 button
        assert "openNodeCtrl" in outdated_row
        assert ">待更新<" in outdated_row
        assert ">新版" not in outdated_row

        # Legacy node: HAS 旧版 badge & NO 控制 button
        assert "openNodeCtrl" not in old_row
        assert ">旧版<" in old_row
    finally:
        monitor_server._UPDATES_DIR = old_upd
        with monitor_server._LOCK:
            monitor_server._NODES.clear()


def test_launcher_waits_for_explicit_choice_and_switches_robot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import worker_launcher

    cfg_path = tmp_path / "machine_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "all_in_one": True,
                "robot_choice": "",
                "profile": "configs/robots/p320_max_spray.yaml",
                "approved_stations": "configs/approved_stations_3m2.json",
            }
        ),
        encoding="utf-8",
    )
    # Simulate interactive TTY where user types "3" (putty) on fresh All-in-One pack
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    inputs = iter(["invalid", "3"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    spec = worker_launcher.choose_robot(tmp_path, cli_robot="", skip_menu=False)
    assert spec["key"] == "putty"
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["robot_choice"] == "putty"
    assert saved["out_dir"] == "output_data/putty"

    # Pressing Enter on subsequent launch keeps saved "putty"
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    spec2 = worker_launcher.choose_robot(tmp_path, cli_robot="", skip_menu=False)
    assert spec2["key"] == "putty"

    # Pending remote robot switch file is consumed & deleted atomically
    sw_file = tmp_path / "_updates" / "pending_robot_switch.json"
    sw_file.parent.mkdir(parents=True, exist_ok=True)
    sw_file.write_text(json.dumps({"robot_choice": "sander"}), encoding="utf-8")
    assert worker_launcher._consume_pending_robot_switch(tmp_path) == "sander"
    assert not sw_file.exists()
    assert worker_launcher._consume_pending_robot_switch(tmp_path) == ""


def test_monitor_robot_choice_override_and_reset() -> None:
    import monitor_server

    with monitor_server._LOCK:
        monitor_server._CONTROL.clear()
        monitor_server._CONTROL.update(monitor_server._default_control())
        monitor_server._CONTROL["global"].update(monitor_server._sanitize_control_patch({"robot_choice": "sander"}))
        monitor_server._CONTROL["nodes"]["PC-A"] = monitor_server._sanitize_control_patch({"robot_choice": "spray"}, allow_none=True)
    try:
        assert monitor_server._effective_control_for_node("PC-A")["robot_choice"] == "spray"
        assert monitor_server._effective_control_for_node("PC-B")["robot_choice"] == "sander"
        with monitor_server._LOCK:
            monitor_server._CONTROL["nodes"].pop("PC-A", None)
        assert monitor_server._effective_control_for_node("PC-A")["robot_choice"] == "sander"
    finally:
        with monitor_server._LOCK:
            monitor_server._CONTROL.clear()
            monitor_server._CONTROL.update(monitor_server._default_control())

