#!/usr/bin/env python3
"""Build a lightweight VPS-served code/config hot-update bundle for Wall Delivery workers.

Outputs:
  - dist/kelan_update_bundle.zip
  - dist/kelan_update_manifest.json

Security guarantees:
  - Only whitelisted paths (`scripts/`, `configs/`, optional `assets/robots/`, and `VERSION.json`)
  - NEVER includes `machine_config.json`, `output_data/`, `outputs/`, `runtime/`, or `_updates/`
  - Validated against `worker_launcher.is_safe_update_member()` + ZIP CRC test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parent
ROOT = PROD_DIR.parents[1]
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))

from worker_launcher import is_safe_update_member

EXCLUDE_PROD_FILES = {
    "build_portable_pack.py",
    "build_update_bundle.py",
    "build_vps_pack.py",
    "screen_new_robots_stations.py",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_bundle(
    version: str = "",
    notes: str = "",
    include_robot_assets: bool = False,
    out_dir: Path | None = None,
) -> tuple[Path, Path, dict]:
    out_root = (out_dir or (ROOT / "dist")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    ver_file = PROD_DIR / "VERSION.json"
    ver_obj = {"version": time.strftime("%Y.%m.%d.%H%M"), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "notes": ""}
    if ver_file.is_file():
        try:
            loaded = json.loads(ver_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ver_obj.update(loaded)
        except Exception:
            pass
    if version:
        ver_obj["version"] = version.strip()
    if notes:
        ver_obj["notes"] = notes.strip()
    ver_obj["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    bundle_path = out_root / "kelan_update_bundle.zip"
    manifest_path = out_root / "kelan_update_manifest.json"
    if bundle_path.exists():
        bundle_path.unlink()

    files_to_pack: list[tuple[Path, str]] = []
    # scripts/production/*.py & VERSION.json
    for p in sorted(PROD_DIR.glob("*.py")):
        if p.name in EXCLUDE_PROD_FILES:
            continue
        files_to_pack.append((p, f"scripts/production/{p.name}"))
    files_to_pack.append((ROOT / "scripts" / "fast_rgbd_renderer.py", "scripts/fast_rgbd_renderer.py"))

    # configs/**
    for p in sorted((ROOT / "configs").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            rel = p.relative_to(ROOT).as_posix()
            files_to_pack.append((p, rel))

    # Optional robot MJCF assets
    if include_robot_assets:
        for rdir in (
            "assets/robots/P320_Max_mjcf",
            "assets/robots/Robot_01_TripleDisc_mjcf",
            "assets/robots/Robot_03_DualBlade_mjcf",
        ):
            rp = ROOT / rdir
            if rp.is_dir():
                for p in sorted(rp.rglob("*")):
                    if p.is_file():
                        files_to_pack.append((p, p.relative_to(ROOT).as_posix()))

    count = 0
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # Root VERSION.json
        assert is_safe_update_member("VERSION.json")
        zf.writestr("VERSION.json", json.dumps(ver_obj, indent=2, ensure_ascii=False).encode("utf-8"))
        count += 1
        zf.writestr("scripts/production/VERSION.json", json.dumps(ver_obj, indent=2, ensure_ascii=False).encode("utf-8"))
        count += 1
        for src, arc in files_to_pack:
            if not src.is_file():
                continue
            if not is_safe_update_member(arc):
                raise RuntimeError(f"Refusing to pack non-whitelisted path: {arc}")
            zf.write(src, arc)
            count += 1

    with zipfile.ZipFile(bundle_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Bundle ZIP CRC failed at {bad}")

    sha = _sha256_file(bundle_path)
    manifest = {
        "version": ver_obj["version"],
        "sha256": sha,
        "size_bytes": bundle_path.stat().st_size,
        "file_count": count,
        "built_at": ver_obj["built_at"],
        "notes": ver_obj["notes"],
        "includes_robot_assets": bool(include_robot_assets),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return bundle_path, manifest_path, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 VPS 轻量热更新包")
    parser.add_argument("--version", type=str, default="", help="Override version string")
    parser.add_argument("--notes", type=str, default="", help="Release notes")
    parser.add_argument("--include-robot-assets", action="store_true", help="Include robot MJCF assets")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default dist/)")
    args = parser.parse_args()

    bpath, mpath, manifest = build_bundle(
        version=args.version,
        notes=args.notes,
        include_robot_assets=args.include_robot_assets,
        out_dir=args.out_dir,
    )
    print("=== VPS UPDATE BUNDLE READY ===")
    print(f"  Bundle:   {bpath} ({manifest['size_bytes'] / 1024:.1f} KB, {manifest['file_count']} files)")
    print(f"  Manifest: {mpath}")
    print(f"  Version:  {manifest['version']}")
    print(f"  SHA-256:  {manifest['sha256']}")


if __name__ == "__main__":
    main()
