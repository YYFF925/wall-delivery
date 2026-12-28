"""Cross-platform mock and contract tests for scripts/production/platform_hw.py."""

from __future__ import annotations

import builtins
import glob
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_DIR = REPO_ROOT / "scripts" / "production"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(PROD_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import platform_hw  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for OS-agnostic virtual file & registry mocking
# ---------------------------------------------------------------------------


class _OsProxy:
    """Delegate all attributes to stdlib os while overriding .name without breaking pathlib."""

    def __init__(self, name: str):
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def __getattr__(self, item: str):
        return getattr(os, item)


def _patch_os_name(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(platform_hw, "os", _OsProxy(name))


def _patch_text_files(monkeypatch: pytest.MonkeyPatch, file_map: dict[str, str]) -> None:
    """Intercept reads of specific POSIX pseudo-files (e.g. /proc/*) across open() and Path."""
    norm_map = {k.replace("\\", "/"): v for k, v in file_map.items()}
    real_open = builtins.open
    real_path_open = Path.open
    real_read_text = Path.read_text

    def _lookup(p: object) -> str | None:
        s = os.fspath(p) if isinstance(p, (str, bytes, os.PathLike)) else str(p)
        if isinstance(s, bytes):
            s = s.decode("utf-8", errors="ignore")
        s_norm = s.replace("\\", "/")
        if s_norm in norm_map:
            return norm_map[s_norm]
        # On Windows, Path("/proc/meminfo") stringifies to "\\proc\\meminfo" or "C:\\proc\\meminfo"
        for key, val in norm_map.items():
            if s_norm.endswith(key) and (len(s_norm) == len(key) or s_norm[-len(key) - 1] in (":", "/")):
                return val
        return None

    def _fake_open(file, mode="r", *args, **kwargs):
        if "r" in str(mode) or mode == "":
            hit = _lookup(file)
            if hit is not None:
                if "b" in str(mode):
                    return io.BytesIO(hit.encode("utf-8"))
                return io.StringIO(hit)
        return real_open(file, mode, *args, **kwargs)

    def _fake_path_open(self, mode="r", *args, **kwargs):
        if "r" in str(mode) or mode == "":
            hit = _lookup(self)
            if hit is not None:
                if "b" in str(mode):
                    return io.BytesIO(hit.encode("utf-8"))
                return io.StringIO(hit)
        return real_path_open(self, mode, *args, **kwargs)

    def _fake_read_text(self, *args, **kwargs):
        hit = _lookup(self)
        if hit is not None:
            return hit
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _fake_open)
    monkeypatch.setattr(Path, "open", _fake_path_open)
    monkeypatch.setattr(Path, "read_text", _fake_read_text)


def _install_fake_winreg(
    monkeypatch: pytest.MonkeyPatch,
    tree: dict[str, dict[str, tuple[object, int]]],
    subkeys: dict[str, list[str]] | None = None,
) -> types.ModuleType:
    """Install a fake winreg module backed by in-memory dicts."""
    subkeys = subkeys or {}

    class _FakeKey:
        def __init__(self, path: str):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def Close(self):
            pass

    def _norm(path: str) -> str:
        return path.strip("\\").lower()

    norm_tree = {_norm(k): {vk.lower(): vv for vk, vv in v.items()} for k, v in tree.items()}
    norm_subkeys = {_norm(k): list(v) for k, v in subkeys.items()}

    def OpenKey(root, subkey, *args, **kwargs):
        key_path = f"{root}\\{subkey}" if isinstance(root, str) else f"{root.path}\\{subkey}"
        np = _norm(key_path)
        if np not in norm_tree and np not in norm_subkeys:
            raise FileNotFoundError(key_path)
        return _FakeKey(key_path)

    def EnumKey(key, index):
        children = norm_subkeys.get(_norm(key.path), [])
        if index < 0 or index >= len(children):
            raise OSError(259, "No more data is available")
        return children[index]

    def QueryValueEx(key, name):
        vals = norm_tree.get(_norm(key.path), {})
        key_name = name.lower()
        if key_name not in vals:
            raise FileNotFoundError(name)
        return vals[key_name]

    fake = types.ModuleType("winreg")
    fake.HKEY_LOCAL_MACHINE = "HKLM"
    fake.HKEY_CURRENT_USER = "HKCU"
    fake.REG_SZ = 1
    fake.REG_BINARY = 3
    fake.REG_DWORD = 4
    fake.REG_QWORD = 11
    fake.KEY_READ = 0x20019
    fake.OpenKey = OpenKey
    fake.OpenKeyEx = OpenKey
    fake.EnumKey = EnumKey
    fake.QueryValueEx = QueryValueEx
    fake.CloseKey = lambda k: None

    monkeypatch.setitem(sys.modules, "winreg", fake)
    return fake


def _patch_sys_prefix(monkeypatch: pytest.MonkeyPatch, prefix: str, target_root: Path) -> None:
    """Remap POSIX absolute prefix (e.g. /sys/class/drm) to a real tmp_path directory."""
    prefix = prefix.replace("\\", "/").rstrip("/")
    target_str = str(target_root)

    def _remap_str(raw: object) -> object:
        if not isinstance(raw, (str, os.PathLike)):
            return raw
        s = os.fspath(raw)
        if isinstance(s, bytes):
            return raw
        s_norm = s.replace("\\", "/")
        # Handle Windows drive-letter normalized form like C:/sys/class/drm/...
        idx = s_norm.find(prefix)
        if idx == 0 or (idx == 2 and s_norm[1] == ":"):
            after = s_norm[idx + len(prefix) :]
            if after == "" or after.startswith("/"):
                rel = after.lstrip("/")
                return str(target_root / rel) if rel else target_str
        return raw

    def _remap_path(p: Path) -> Path:
        r = _remap_str(str(p))
        return Path(r) if r != str(p) else p

    real_exists = os.path.exists
    real_isdir = os.path.isdir
    real_isfile = os.path.isfile
    real_listdir = os.listdir
    real_glob = glob.glob
    real_open = builtins.open

    real_p_exists = Path.exists
    real_p_isdir = Path.is_dir
    real_p_isfile = Path.is_file
    real_p_iterdir = Path.iterdir
    real_p_glob = Path.glob
    real_p_read_text = Path.read_text
    real_p_open = Path.open

    monkeypatch.setattr(os.path, "exists", lambda p: real_exists(_remap_str(p)))
    monkeypatch.setattr(os.path, "isdir", lambda p: real_isdir(_remap_str(p)))
    monkeypatch.setattr(os.path, "isfile", lambda p: real_isfile(_remap_str(p)))
    monkeypatch.setattr(os, "listdir", lambda p=".": real_listdir(_remap_str(p)))
    monkeypatch.setattr(glob, "glob", lambda pattern, *a, **kw: real_glob(_remap_str(pattern), *a, **kw))
    monkeypatch.setattr(builtins, "open", lambda f, *a, **kw: real_open(_remap_str(f), *a, **kw))

    monkeypatch.setattr(Path, "exists", lambda self: real_p_exists(_remap_path(self)))
    monkeypatch.setattr(Path, "is_dir", lambda self: real_p_isdir(_remap_path(self)))
    monkeypatch.setattr(Path, "is_file", lambda self: real_p_isfile(_remap_path(self)))
    monkeypatch.setattr(Path, "iterdir", lambda self: real_p_iterdir(_remap_path(self)))
    monkeypatch.setattr(Path, "glob", lambda self, pattern: real_p_glob(_remap_path(self), pattern))
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **kw: real_p_read_text(_remap_path(self), *a, **kw))
    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: real_p_open(_remap_path(self), *a, **kw))


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def test_subprocess_creationflags_windows_and_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "nt")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    assert platform_hw.subprocess_creationflags() == 0x08000000

    _patch_os_name(monkeypatch, "posix")
    assert platform_hw.subprocess_creationflags() == 0


def test_find_system_font_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import ImageFont

    sentinel = object()
    monkeypatch.setattr(ImageFont, "truetype", MagicMock(side_effect=OSError("missing")))
    monkeypatch.setattr(ImageFont, "load_default", MagicMock(return_value=sentinel))
    assert platform_hw.find_system_font(18) is sentinel


def test_find_system_font_returns_font() -> None:
    font = platform_hw.find_system_font(16)
    assert font is not None


def test_gpu_device_dataclass_to_dict() -> None:
    dev = platform_hw.GPUDevice(
        index=0,
        name="AMD Radeon RX 7900 XTX",
        vendor="amd",
        vram_mb=24576,
        render_node="/dev/dri/renderD128",
        card_path="/sys/class/drm/card0",
        pci_bus_id="0000:03:00.0",
        is_discrete=True,
        is_virtual=False,
    )
    d = dev.to_dict()
    assert d == {
        "index": 0,
        "name": "AMD Radeon RX 7900 XTX",
        "vendor": "amd",
        "vram_mb": 24576,
        "render_node": "/dev/dri/renderD128",
        "card_path": "/sys/class/drm/card0",
        "pci_bus_id": "0000:03:00.0",
        "is_discrete": True,
        "is_virtual": False,
    }


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Amyuni Virtual Display Adapter", True),
        ("GameViewer Virtual Display", True),
        ("Virtual Display Driver", True),
        ("SudoMaker Virtual Display", True),
        ("Microsoft Basic Display Adapter", True),
        ("Microsoft Basic Render Driver", True),
        ("llvmpipe (LLVM 15.0.7, 256 bits)", True),
        ("softpipe", True),
        ("swrast", True),
        ("Parsec Virtual Display Adapter", True),
        ("VMware SVGA 3D", True),
        ("Hyper-V Video", True),
        ("QXL paravirtual graphic card", True),
        ("NVIDIA GeForce RTX 4090 D", False),
        ("AMD Radeon RX 7900 XTX", False),
        ("Intel(R) Arc(TM) A770 Graphics", False),
        ("Intel(R) UHD Graphics 770", False),
    ],
)
def test_is_virtual_gpu_name(name: str, expected: bool) -> None:
    assert platform_hw.is_virtual_gpu_name(name) is expected


# ---------------------------------------------------------------------------
# CPU & Memory detection
# ---------------------------------------------------------------------------


def test_detect_cpu_name_windows_winreg(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "nt")
    _install_fake_winreg(
        monkeypatch,
        tree={
            r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0": {
                "ProcessorNameString": (
                    "Intel(R) Core(TM) i9-14900K CPU @ 3.20GHz Processor   Extra Long Suffix Here 1234567890",
                    1,
                )
            }
        },
    )
    name = platform_hw.detect_cpu_name()
    assert "i9-14900K" in name
    assert "(R)" not in name
    assert "(TM)" not in name
    assert len(name) <= 60


def test_detect_cpu_name_linux_proc_cpuinfo(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    cpuinfo = (
        "processor\t: 0\n"
        "vendor_id\t: AuthenticAMD\n"
        "model name\t: AMD Ryzen 9 7950X 16-Core Processor\n"
    )
    _patch_text_files(monkeypatch, {"/proc/cpuinfo": cpuinfo})
    name = platform_hw.detect_cpu_name()
    assert "Ryzen 9 7950X" in name
    assert len(name) <= 60


def test_detect_cpu_name_fallback_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    monkeypatch.setattr(platform_hw.platform, "processor", lambda: "ARMv8 Cortex-A78 Processor")
    _patch_text_files(monkeypatch, {"/proc/cpuinfo": ""})
    monkeypatch.setattr(subprocess, "check_output", MagicMock(side_effect=FileNotFoundError()))
    name = platform_hw.detect_cpu_name()
    assert "ARMv8" in name or "Cortex-A78" in name


def test_get_memory_info_linux_memavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    meminfo = (
        "MemTotal:       33554432 kB\n"  # 32 GiB
        "MemFree:         4194304 kB\n"
        "MemAvailable:   25165824 kB\n"  # 24 GiB -> 8 GiB used (25%)
        "Buffers:         1048576 kB\n"
        "Cached:         10485760 kB\n"
    )
    _patch_text_files(monkeypatch, {"/proc/meminfo": meminfo})
    used_gb, total_gb, pct = platform_hw.get_memory_info()
    assert total_gb == pytest.approx(32.0, abs=0.2)
    assert used_gb == pytest.approx(8.0, abs=0.2)
    assert pct == pytest.approx(25.0, abs=0.8)


def test_get_memory_info_linux_fallback_free_buffers_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    meminfo = (
        "MemTotal:       16777216 kB\n"  # 16 GiB
        "MemFree:         4194304 kB\n"  # 4 GiB
        "Buffers:         2097152 kB\n"  # 2 GiB
        "Cached:          2097152 kB\n"  # 2 GiB -> 8 GiB free, 8 GiB used (50%)
    )
    _patch_text_files(monkeypatch, {"/proc/meminfo": meminfo})
    used_gb, total_gb, pct = platform_hw.get_memory_info()
    assert total_gb == pytest.approx(16.0, abs=0.2)
    assert used_gb == pytest.approx(8.0, abs=0.2)
    assert pct == pytest.approx(50.0, abs=0.8)


# ---------------------------------------------------------------------------
# GPU detection (Windows & Linux)
# ---------------------------------------------------------------------------


def test_detect_gpus_windows_64bit_vram_and_virtual_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "nt")
    monkeypatch.setattr(shutil, "which", lambda cmd: None)  # Force registry path
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no nvidia-smi")))
    monkeypatch.setattr(
        subprocess, "check_output", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no nvidia-smi"))
    )

    class_root = r"HKLM\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    vram_24gb_bytes = 25769803776  # Exactly 24576 MiB (overflows 32-bit uint!)

    _install_fake_winreg(
        monkeypatch,
        subkeys={class_root: ["0000", "0001", "0002", "0003", "0004", "0005", "0006"]},
        tree={
            f"{class_root}\\0000": {
                "DriverDesc": ("Amyuni Virtual Display Adapter", 1),
                "MatchingDeviceId": ("ROOT\\AMYUNI", 1),
            },
            f"{class_root}\\0001": {
                "DriverDesc": ("GameViewer Virtual Display", 1),
                "MatchingDeviceId": ("ROOT\\GAMEVIEWER", 1),
            },
            f"{class_root}\\0002": {
                "DriverDesc": ("Virtual Display Driver", 1),
                "MatchingDeviceId": ("ROOT\\VDD", 1),
            },
            f"{class_root}\\0003": {
                "DriverDesc": ("SudoMaker Virtual Display", 1),
                "MatchingDeviceId": ("ROOT\\SUDOMAKER", 1),
            },
            f"{class_root}\\0004": {
                "DriverDesc": ("Microsoft Basic Display Adapter", 1),
                "MatchingDeviceId": ("PCI\\VEN_1414&DEV_008E", 1),
            },
            f"{class_root}\\0005": {
                "DriverDesc": ("Intel(R) UHD Graphics 770", 1),
                "MatchingDeviceId": ("PCI\\VEN_8086&DEV_A780", 1),
                "HardwareInformation.qwMemorySize": (1073741824, 11),  # 1024 MB integrated
            },
            f"{class_root}\\0006": {
                "DriverDesc": ("NVIDIA GeForce RTX 4090 D", 1),
                "MatchingDeviceId": ("PCI\\VEN_10DE&DEV_2685", 1),
                "HardwareInformation.qwMemorySize": (vram_24gb_bytes, 11),  # REG_QWORD int
            },
        },
    )

    gpus = platform_hw.detect_gpus()
    assert len(gpus) == 2
    assert gpus[0].index == 0
    assert gpus[0].vendor == "nvidia"
    assert "RTX 4090 D" in gpus[0].name
    assert gpus[0].vram_mb == 24576
    assert gpus[0].is_discrete is True
    assert gpus[1].index == 1
    assert gpus[1].vendor == "intel"
    assert all(not platform_hw.is_virtual_gpu_name(g.name) for g in gpus)


def test_detect_gpus_windows_reg_binary_64bit_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "nt")
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no nvidia-smi")))
    monkeypatch.setattr(
        subprocess, "check_output", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no nvidia-smi"))
    )

    class_root = r"HKLM\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    vram_24gb_le = struct.pack("<Q", 25769803776)

    _install_fake_winreg(
        monkeypatch,
        subkeys={class_root: ["0000"]},
        tree={
            f"{class_root}\\0000": {
                "DriverDesc": ("NVIDIA GeForce RTX 4090 D", 1),
                "MatchingDeviceId": ("PCI\\VEN_10DE&DEV_2685", 1),
                "HardwareInformation.qwMemorySize": (vram_24gb_le, 3),  # 8-byte LE REG_BINARY
            },
        },
    )

    gpus = platform_hw.detect_gpus()
    assert len(gpus) == 1
    assert gpus[0].vram_mb == 24576


def test_detect_gpus_linux_sysfs_and_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    drm = tmp_path / "sys" / "class" / "drm"

    def _mk_card(name: str, vendor: str, device: str, slot: str, vram_bytes: int, render_node: str) -> None:
        c = drm / name / "device"
        c.mkdir(parents=True)
        (c / "vendor").write_text(vendor + "\n", encoding="utf-8")
        (c / "device").write_text(device + "\n", encoding="utf-8")
        (c / "uevent").write_text(f"DRIVER=test\nPCI_SLOT_NAME={slot}\n", encoding="utf-8")
        (c / "mem_info_vram_total").write_text(f"{vram_bytes}\n", encoding="utf-8")
        (c / "drm" / render_node).mkdir(parents=True)

    # Intel iGPU (lower VRAM)
    _mk_card("card0", "0x8086", "0xa780", "0000:00:02.0", 2 * 1024**3, "renderD128")
    # Connector subdir (must be skipped!)
    (drm / "card0-DP-1").mkdir(parents=True)
    # AMD discrete GPU (16 GiB)
    _mk_card("card1", "0x1002", "0x744c", "0000:03:00.0", 16 * 1024**3, "renderD129")
    # NVIDIA discrete GPU (24 GiB) also reported by nvidia-smi -> should dedup on PCI bus ID
    _mk_card("card2", "0x10de", "0x2685", "0000:05:00.0", 24 * 1024**3, "renderD130")

    _patch_sys_prefix(monkeypatch, "/sys/class/drm", drm)

    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None,
    )

    def _fake_run(cmd, *args, **kwargs):
        if cmd and "nvidia-smi" in str(cmd[0]):
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="0, NVIDIA GeForce RTX 4090 D, 24576, 00000000:05:00.0\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not found")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda cmd, *a, **kw: "0, NVIDIA GeForce RTX 4090 D, 24576, 00000000:05:00.0\n"
        if (cmd and "nvidia-smi" in str(cmd[0]))
        else (_ for _ in ()).throw(FileNotFoundError()),
    )

    gpus = platform_hw.detect_gpus()
    # Expect 3 unique GPUs (card2 deduped with nvidia-smi)
    assert len(gpus) == 3
    vendors = [g.vendor for g in gpus]
    assert set(vendors) == {"nvidia", "amd", "intel"}

    # Sorted discrete before integrated, VRAM descending: NVIDIA (24GB) -> AMD (16GB) -> Intel (2GB)
    assert gpus[0].vendor == "nvidia"
    assert gpus[0].vram_mb == 24576
    assert gpus[0].render_node == "/dev/dri/renderD130"
    assert gpus[0].index == 0

    assert gpus[1].vendor == "amd"
    assert gpus[1].vram_mb == 16384
    assert gpus[1].render_node == "/dev/dri/renderD129"
    assert gpus[1].index == 1

    assert gpus[2].vendor == "intel"
    assert gpus[2].render_node == "/dev/dri/renderD128"
    assert gpus[2].index == 2


# ---------------------------------------------------------------------------
# LAN IP parsing and ranking
# ---------------------------------------------------------------------------


def test_is_valid_lan_ip() -> None:
    assert platform_hw.is_valid_lan_ip("192.168.1.50") is True
    assert platform_hw.is_valid_lan_ip("10.0.0.15") is True
    assert platform_hw.is_valid_lan_ip("127.0.0.1") is False
    assert platform_hw.is_valid_lan_ip("169.254.1.2") is False
    assert platform_hw.is_valid_lan_ip("0.0.0.0") is False


def test_parse_ipconfig_text_and_select_primary() -> None:
    sample = """
Ethernet adapter vEthernet (WSL):
   IPv4 Address. . . . . . . . . . . : 172.25.16.1
   Default Gateway . . . . . . . . . :

Ethernet adapter Ethernet:
   IPv4 Address. . . . . . . . . . . : 192.168.10.22
   Default Gateway . . . . . . . . . : 192.168.10.1
"""
    info = platform_hw.parse_ipconfig_text(sample)
    assert "192.168.10.22" in info
    assert "172.25.16.1" in info
    primary, all_ips = platform_hw.select_primary_lan_ip(
        {"172.25.16.1", "192.168.10.22"},
        outbound_ip="",
        adapter_info=info,
    )
    assert primary == "192.168.10.22"
    assert all_ips[0] == "192.168.10.22"


def test_parse_linux_ip_addr_json_filters_virtual_and_prefers_default_route() -> None:
    addr_json = json.dumps(
        [
            {"ifname": "lo", "addr_info": [{"family": "inet", "local": "127.0.0.1"}]},
            {"ifname": "docker0", "addr_info": [{"family": "inet", "local": "172.17.0.1"}]},
            {"ifname": "vethabc123", "addr_info": [{"family": "inet", "local": "172.18.0.5"}]},
            {"ifname": "br-9999aaa", "addr_info": [{"family": "inet", "local": "172.19.0.1"}]},
            {"ifname": "tailscale0", "addr_info": [{"family": "inet", "local": "100.80.1.2"}]},
            {"ifname": "enp5s0", "addr_info": [{"family": "inet", "local": "192.168.50.88"}]},
        ]
    )
    route_json = json.dumps([{"dst": "default", "gateway": "192.168.50.1", "dev": "enp5s0"}])

    info = platform_hw.parse_linux_ip_addr_json(addr_json, route_json)
    assert info["192.168.50.88"]["is_virtual"] is False
    assert info["192.168.50.88"]["has_gateway"] is True
    for vip in ("172.17.0.1", "172.18.0.5", "172.19.0.1", "100.80.1.2"):
        assert info[vip]["is_virtual"] is True

    primary, ranked = platform_hw.select_primary_lan_ip(
        {"172.17.0.1", "172.18.0.5", "172.19.0.1", "100.80.1.2", "192.168.50.88"},
        outbound_ip="",
        adapter_info=info,
    )
    assert primary == "192.168.50.88"
    assert ranked[0] == "192.168.50.88"


# ---------------------------------------------------------------------------
# SystemMetricsSampler
# ---------------------------------------------------------------------------


def test_metrics_sampler_linux_cpu_delta_and_amd_sysfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")

    card_dir = tmp_path / "sys" / "class" / "drm" / "card0"
    dev_dir = card_dir / "device"
    hwmon_dir = dev_dir / "hwmon" / "hwmon0"
    hwmon_dir.mkdir(parents=True)
    (dev_dir / "gpu_busy_percent").write_text("73\n", encoding="utf-8")
    (dev_dir / "mem_info_vram_used").write_text(str(4096 * 1024 * 1024) + "\n", encoding="utf-8")
    (dev_dir / "mem_info_vram_total").write_text(str(16384 * 1024 * 1024) + "\n", encoding="utf-8")
    (hwmon_dir / "temp1_input").write_text("64500\n", encoding="utf-8")

    stat_seq = iter(
        [
            "cpu  100 0 100 800 0 0 0 0 0 0\n",  # total=1000, idle=800
            "cpu  200 0 200 1100 0 0 0 0 0 0\n",  # delta total=500, delta idle=300 -> 40% busy
        ]
    )
    meminfo = "MemTotal: 33554432 kB\nMemAvailable: 16777216 kB\n"

    real_open = builtins.open
    real_read_text = Path.read_text

    def _remap(p: object) -> str:
        s = os.fspath(p).replace("\\", "/")
        prefix = "/sys/class/drm"
        idx = s.find(prefix)
        if idx == 0 or (idx == 2 and s[1] == ":"):
            after = s[idx + len(prefix) :]
            if after == "" or after.startswith("/"):
                rel = after.lstrip("/")
                return str(tmp_path / "sys" / "class" / "drm" / rel) if rel else str(tmp_path / "sys" / "class" / "drm")
        return os.fspath(p)

    def _fake_open(file, mode="r", *a, **kw):
        s = os.fspath(file).replace("\\", "/")
        if s.endswith("/proc/stat"):
            return io.StringIO(next(stat_seq))
        if s.endswith("/proc/meminfo"):
            return io.StringIO(meminfo)
        return real_open(_remap(file), mode, *a, **kw)

    def _fake_read_text(self, *a, **kw):
        s = str(self).replace("\\", "/")
        if s.endswith("/proc/stat"):
            return next(stat_seq)
        if s.endswith("/proc/meminfo"):
            return meminfo
        return real_read_text(Path(_remap(self)), *a, **kw)

    _patch_sys_prefix(monkeypatch, "/sys/class/drm", tmp_path / "sys" / "class" / "drm")
    monkeypatch.setattr(builtins, "open", _fake_open)
    monkeypatch.setattr(Path, "read_text", _fake_read_text)
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(platform_hw.time, "sleep", lambda _s: None)

    gpu = platform_hw.GPUDevice(
        index=0,
        name="AMD Radeon RX 7800 XT",
        vendor="amd",
        vram_mb=16384,
        render_node="/dev/dri/renderD128",
        card_path="/sys/class/drm/card0",
    )

    sampler = platform_hw.SystemMetricsSampler()
    snap = sampler.sample(gpus=[gpu])  # reads baseline + delta across the internal sleep

    assert snap["cpu_pct"] == pytest.approx(40.0, abs=1.0)
    assert snap["gpu_util_pct"] == pytest.approx(73.0, abs=0.5)
    assert snap["vram_used_mb"] == 4096
    assert snap["vram_total_mb"] == 16384
    assert snap["gpu_temp_c"] == pytest.approx(64.5, abs=0.5)


def test_metrics_sampler_backward_compat_has_gpu_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    sampler = platform_hw.SystemMetricsSampler()
    snap = sampler.sample(has_gpu=False)
    for key in (
        "cpu_pct",
        "ram_used_gb",
        "ram_total_gb",
        "ram_pct",
        "gpu_util_pct",
        "vram_used_mb",
        "vram_total_mb",
        "gpu_temp_c",
    ):
        assert key in snap
    assert snap["gpu_util_pct"] is None


# ---------------------------------------------------------------------------
# detect_hardware contract keys
# ---------------------------------------------------------------------------


def test_detect_hardware_returns_legacy_and_new_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    import gl_backend
    import video_encoder

    fake_gpu = platform_hw.GPUDevice(
        index=0,
        name="AMD Radeon RX 7900 XTX",
        vendor="amd",
        vram_mb=24576,
        render_node="/dev/dri/renderD128",
        card_path="/sys/class/drm/card0",
        pci_bus_id="0000:03:00.0",
        is_discrete=True,
        is_virtual=False,
    )
    monkeypatch.setattr(platform_hw, "detect_cpu_name", lambda: "AMD Ryzen 9 7950X")
    monkeypatch.setattr(platform_hw, "get_memory_info", lambda: (12.0, 64.0, 18.8))
    monkeypatch.setattr(platform_hw, "detect_gpus", lambda: [fake_gpu])
    monkeypatch.setattr(
        gl_backend,
        "select_gl_backend",
        lambda preferred="auto", device_id=None, probe=True: {
            "backend": "egl",
            "device_id": 0,
            "probed": {"egl": "ok"},
        },
    )
    monkeypatch.setattr(
        video_encoder,
        "detect_available_encoders",
        lambda preferred="auto", gpu_vendor="unknown", vaapi_device=None: {
            "selected": "h264_vaapi",
            "available": ["h264_vaapi", "libx264"],
            "probe_log": {"h264_vaapi": "ok"},
            "vaapi_device": "/dev/dri/renderD128",
            "is_hardware": True,
        },
    )

    hw = platform_hw.detect_hardware(encoder_pref="auto", gl_backend_pref="auto", skip_probe=False)

    legacy_keys = {
        "cpu_name",
        "cpu_logical",
        "ram_gb",
        "gpu_name",
        "vram_mb",
        "has_nvenc",
        "cpu_cap",
        "vram_cap",
        "ram_cap",
        "recommended_workers",
        "nvenc_workers",
    }
    new_keys = {
        "os_name",
        "gpu_vendor",
        "gpus",
        "gpu_count",
        "gl_backend",
        "gl_details",
        "selected_encoder",
        "available_encoders",
        "hw_enc_workers",
        "encoder_summary",
        "vaapi_device",
    }
    assert legacy_keys.issubset(hw.keys())
    assert new_keys.issubset(hw.keys())
    assert hw["gpu_vendor"] == "amd"
    assert hw["gpu_count"] == 1
    assert hw["gl_backend"] == "egl"
    assert hw["selected_encoder"] == "h264_vaapi"
    assert hw["vaapi_device"] == "/dev/dri/renderD128"
    assert hw["has_nvenc"] is False
    assert hw["recommended_workers"] >= 1
