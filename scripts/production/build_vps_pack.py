#!/usr/bin/env python3
"""Build ultra-lightweight Linux VPS deployment package `dist/kelan_monitor_vps.zip`
for hosting the kelan Wall Delivery Cluster Monitor at https://qiangmian.feiron.top
behind Nginx + systemd (zero pip dependencies, stdlib Python 3 only).
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROD_DIR = Path(__file__).resolve().parent
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))

import build_update_bundle

DIST_DIR = ROOT / "dist"
OUT_DIR = DIST_DIR / "kelan_monitor_vps"
OUT_ZIP = DIST_DIR / "kelan_monitor_vps.zip"


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Zero-dependency Python 3 monitor server (Unix LF)
    srv_src = (ROOT / "scripts" / "production" / "monitor_server.py").read_text(encoding="utf-8")
    _write_lf(OUT_DIR / "monitor_server.py", srv_src)

    # 1b. Embed latest lightweight worker hot-update bundle directly inside this single VPS package!
    upd_stage = OUT_DIR / "_upd_stage"
    upd_dir = OUT_DIR / "updates"
    upd_dir.mkdir(parents=True, exist_ok=True)
    bpath, mpath, manifest = build_update_bundle.build_bundle(out_dir=upd_stage)
    shutil.copy2(bpath, upd_dir / "bundle.zip")
    shutil.copy2(mpath, upd_dir / "manifest.json")
    shutil.rmtree(upd_stage, ignore_errors=True)
    upd_ver = str(manifest["version"])
    upd_sha = str(manifest["sha256"])
    upd_kb = float(manifest["size_bytes"]) / 1024.0
    upd_files = int(manifest["file_count"])

    # 2. systemd unit
    service = """[Unit]
Description=kelan Wall Delivery 2000h Cluster Monitor
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/kelan
Environment=PYTHONUNBUFFERED=1
Environment=MONITOR_USER=kelan
Environment=MONITOR_PASS=kelan@123
ExecStart=/usr/bin/python3 /opt/kelan/monitor_server.py --host 127.0.0.1 --port 8765 --goal-hours 2000 --state-file /opt/kelan/cluster_state.json --snapshot-html /opt/kelan/cluster_dashboard.html --control-file /opt/kelan/cluster_control.json --updates-dir /opt/kelan/updates
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
"""
    _write_lf(OUT_DIR / "kelan.service", service)

    # 3. Nginx reverse proxy config
    nginx_conf = """server {
    listen 80;
    server_name qiangmian.feiron.top;

    client_max_body_size 50m;

    location /healthz {
        proxy_pass http://127.0.0.1:8765/healthz;
        proxy_set_header Host $host;
        access_log off;
    }

    location / {
        proxy_pass http://127.0.0.1:8765;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Authorization $http_authorization;
        proxy_pass_header Authorization;
        proxy_read_timeout 120s;
    }
}
"""
    _write_lf(OUT_DIR / "nginx_qiangmian.feiron.top.conf", nginx_conf)

    # 4. One-command VPS installer script
    install_sh = """#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/kelan"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Installing kelan Monitor Service ==="
command -v python3 >/dev/null || { echo "ERROR: python3 not found"; exit 1; }
command -v nginx >/dev/null || { echo "ERROR: nginx not found"; exit 1; }

sudo mkdir -p "$APP_DIR"
sudo mkdir -p "$APP_DIR/updates"
sudo cp "$SRC_DIR/monitor_server.py" "$APP_DIR/monitor_server.py"
sudo chmod 755 "$APP_DIR/monitor_server.py"

if [ -f "$SRC_DIR/updates/bundle.zip" ] && [ -f "$SRC_DIR/updates/manifest.json" ]; then
    sudo cp "$SRC_DIR/updates/bundle.zip" "$APP_DIR/updates/bundle.zip.new"
    sudo mv -f "$APP_DIR/updates/bundle.zip.new" "$APP_DIR/updates/bundle.zip"
    sudo cp "$SRC_DIR/updates/manifest.json" "$APP_DIR/updates/manifest.json.new"
    sudo mv -f "$APP_DIR/updates/manifest.json.new" "$APP_DIR/updates/manifest.json"
    sudo chmod 644 "$APP_DIR/updates/bundle.zip" "$APP_DIR/updates/manifest.json"
    echo "Embedded worker update bundle installed -> /opt/kelan/updates/"
fi

sudo cp "$SRC_DIR/kelan.service" /etc/systemd/system/kelan.service
sudo systemctl daemon-reload
sudo systemctl enable --now kelan.service

if [ -d /etc/nginx/sites-available ]; then
    sudo cp "$SRC_DIR/nginx_qiangmian.feiron.top.conf" /etc/nginx/sites-available/qiangmian.feiron.top
    sudo ln -sf /etc/nginx/sites-available/qiangmian.feiron.top /etc/nginx/sites-enabled/qiangmian.feiron.top
else
    sudo cp "$SRC_DIR/nginx_qiangmian.feiron.top.conf" /etc/nginx/conf.d/qiangmian.feiron.top.conf
fi

sudo nginx -t
sudo systemctl reload nginx

echo ""
echo "=== kelan Service Installed & Running ==="
sudo systemctl --no-pager --full status kelan.service | head -n 12
echo ""
echo "Local health check: $(curl -fsS http://127.0.0.1:8765/healthz || echo FAIL)"
echo "Auth check (expect 401): $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8765/)"
echo "Update manifest: $(curl -fsS -u kelan:kelan@123 http://127.0.0.1:8765/api/updates/manifest || echo FAIL)"
echo ""
echo "Next (optional HTTPS via Let's Encrypt):"
echo "  sudo certbot --nginx -d qiangmian.feiron.top"
echo "Login: kelan / kelan@123"
"""
    _write_lf(OUT_DIR / "install_vps.sh", install_sh)

    # 5. Self-contained deployment README written DIRECTLY for the VPS assistant
    readme = f"""# 给 VPS 助手的部署说明 — kelan 总控 + 工作机热更新一体包（v{upd_ver}）

本压缩包**已内置**新版总控服务端 **和** 工作机热更新包（无需用户再额外传第二个文件）。
请直接按下方命令执行升级即可。

## 安全保证（必读）
1. **绝对不要删除或覆盖** `/opt/kelan/cluster_*.json`（历史节点状态、图表时序、硬盘权威汇总、远程控制策略）。
2. `install_vps.sh` 只会更新 `monitor_server.py`、`kelan.service`、`nginx` 配置和 `/opt/kelan/updates/`，**不会碰任何历史 JSON 数据**。
3. 本次升级对当前正在运行的**旧版工作机 100% 兼容、零中断**（旧机照常上报心跳、照常生产和上传）。
4. 本次更新**不会自动重启任何工作机**；更新包放入 `/opt/kelan/updates/` 后，需用户在网页端主动点击「推送更新」才会下发给工作机。

## 一键升级 / 首次部署命令
```bash
rm -rf /tmp/kelan_deploy && mkdir -p /tmp/kelan_deploy
unzip -o kelan_monitor_vps.zip -d /tmp/kelan_deploy
cd /tmp/kelan_deploy/kelan_monitor_vps
chmod +x install_vps.sh
sudo ./install_vps.sh
```

> 若域名 `qiangmian.feiron.top` 尚未开启 HTTPS，可继续执行：`sudo certbot --nginx -d qiangmian.feiron.top`（已开启则跳过）。

## 部署后验收命令（请全部执行并回报结果）
```bash
# 1. 服务状态
sudo systemctl is-active kelan.service

# 2. 健康检查（期望返回 200 ok）
curl -fsS https://qiangmian.feiron.top/healthz && echo ""

# 3. 未鉴权访问看板（期望返回 401）
curl -s -o /dev/null -w '%{{http_code}}\\n' https://qiangmian.feiron.top/

# 4. 校验内置工作机热更新包清单（期望返回 version={upd_ver}）
curl -fsS -u kelan:kelan@123 https://qiangmian.feiron.top/api/updates/manifest && echo ""
```

## 本版内置内容
- `monitor_server.py`：零依赖总控服务端，新增：
  - 全局 / 单机远程热控（运行模式、Worker 并发数、上传地址热切换、上传后自动删本地包开关）
  - **一键主动删除已上传本地包**（全局或单机，严格仅删除同时含 `READY.ok` 与 `UPLOADED.ok` 的目录）
  - 上传服务未运行时显示**黄色温和警告**（不标红、不超时、本地队列无限等待）
  - VPS 更新包托管与灰度推送 API（`/api/updates/*`）
- `updates/bundle.zip`（**{upd_kb:.1f} KB**，{upd_files} 个文件，版本 `v{upd_ver}`，SHA-256 `{upd_sha}`）
- `updates/manifest.json`（更新清单，已自动随脚本部署到 `/opt/kelan/updates/manifest.json`）

## 访问信息
- 看板地址：`https://qiangmian.feiron.top`
- 账号：`kelan`
- 密码：`kelan@123`
- 常用运维：`sudo systemctl status kelan` / `sudo journalctl -u kelan -f`
"""
    _write_lf(OUT_DIR / "DEPLOY_VPS_README.md", readme)

    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                arc = Path("kelan_monitor_vps") / p.relative_to(OUT_DIR)
                zf.write(p, arc.as_posix())

    print(f"=== VPS PACK READY ===")
    print(f"  Dir: {OUT_DIR}")
    print(f"  ZIP: {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()