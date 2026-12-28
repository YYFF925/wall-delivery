#!/usr/bin/env python3
"""Build ultra-lightweight Linux VPS deployment package `dist/kelan_monitor_vps.zip`
for hosting the kelan Wall Delivery Cluster Monitor at https://qiangmian.feiron.top
behind Nginx + systemd (zero pip dependencies, stdlib Python 3 only).
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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
ExecStart=/usr/bin/python3 /opt/kelan/monitor_server.py --host 127.0.0.1 --port 8765 --goal-hours 2000 --state-file /opt/kelan/cluster_state.json --snapshot-html /opt/kelan/cluster_dashboard.html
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

    client_max_body_size 10m;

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
        proxy_read_timeout 30s;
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
sudo cp "$SRC_DIR/monitor_server.py" "$APP_DIR/monitor_server.py"
sudo chmod 755 "$APP_DIR/monitor_server.py"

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
echo ""
echo "Next (optional HTTPS via Let's Encrypt):"
echo "  sudo certbot --nginx -d qiangmian.feiron.top"
echo "Login: kelan / kelan@123"
"""
    _write_lf(OUT_DIR / "install_vps.sh", install_sh)

    # 5. Concise deployment README for VPS assistant
    readme = """# kelan 墙面交付集群总控服务 — VPS 极简部署包

零第三方依赖（仅需系统自带 `python3` + `nginx` + `systemd`），压缩包仅约 6 KB。

## 包含文件
- `monitor_server.py` — 看板主程序（HTTP Basic Auth：`kelan` / `kelan@123`，`/healthz` 免鉴权，5 秒无闪烁刷新，灯箱放大，明暗切换，静态快照 `/opt/kelan/cluster_dashboard.html`）
- `kelan.service` — systemd 守护进程配置（监听 `127.0.0.1:8765`，开机自启，崩溃自动拉起）
- `nginx_qiangmian.feiron.top.conf` — Nginx 反向代理配置（域名 `qiangmian.feiron.top`，转发 `Authorization` 头，`client_max_body_size 10m`）
- `install_vps.sh` — 一键部署脚本

## 一键部署步骤（供 VPS 助手执行）
```bash
unzip kelan_monitor_vps.zip -d /tmp/kelan_deploy
cd /tmp/kelan_deploy/kelan_monitor_vps
chmod +x install_vps.sh
sudo ./install_vps.sh
```

## 开启 HTTPS（推荐）
```bash
sudo certbot --nginx -d qiangmian.feiron.top
```
> 工作机打包配置默认上报 `https://qiangmian.feiron.top`；若暂未签证书，工作机端已内置一次自动 `http://` 回退，不影响上报。

## 验收命令
```bash
# 健康检查（应返回 200 ok）
curl -i https://qiangmian.feiron.top/healthz

# 未带密码访问看板（应返回 401）
curl -s -o /dev/null -w '%{http_code}\n' https://qiangmian.feiron.top/

# 带账号密码访问状态 API（应返回 200 JSON）
curl -u kelan:kelan@123 https://qiangmian.feiron.top/api/status
```

## 访问信息
- 浏览器访问：`https://qiangmian.feiron.top`
- 用户名：`kelan`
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