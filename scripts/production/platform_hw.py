#!/usr/bin/env python3
"""Cross-platform hardware detection, LAN IP selection, and telemetry sampling.

Pure standard library at module import time (PIL/gl_backend/video_encoder imported lazily).
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import re
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

_VIRTUAL_GPU_KEYWORDS: tuple[str, ...] = (
    "microsoft basic",
    "basic render",
    "virtual display",
    "amyuni",
    "gameviewer",
    "sudomaker",
    "parsec",
    "indirect display",
    "hyper-v",
    "vmware",
    "virtualbox",
    "qxl",
    "bochs",
    "cirrus",
    "llvmpipe",
    "softpipe",
    "swrast",
    "spacedesk",
    "iddsample",
    "displaylink",
)

_INVALID_LAN_PREFIXES: tuple[str, ...] = ("127.", "169.254.", "198.18.", "0.")
_VIRTUAL_ADAPTER_KEYWORDS: tuple[str, ...] = (
    "vethernet",
    "hyper-v",
    "wsl",
    "vmware",
    "virtualbox",
    "vbox",
    "docker",
    "virtual",
    "loopback",
    "clash",
    "mihomo",
    "meta",
    "wintun",
    "wireguard",
    "zerotier",
    "tailscale",
    "sangfor",
    "tap-",
    "tun",
)
_LINUX_VIRTUAL_IFACE_PREFIXES: tuple[str, ...] = (
    "lo",
    "docker",
    "br-",
    "veth",
    "virbr",
    "tailscale",
    "wg",
    "tun",
    "tap",
    "cni",
    "flannel",
    "kube",
)
_IPV4_RE = re.compile(r"\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")
_DISPLAY_CLASS_REG_KEY = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def subprocess_creationflags() -> int:
    """Return CREATE_NO_WINDOW on Windows and 0 elsewhere."""
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def find_system_font(size: int = 16):
    """Load a readable TrueType system font via PIL, falling back to default bitmap font."""
    from PIL import ImageFont

    candidates = (
        "arial.ttf",
        "msyh.ttc",
        "segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


@dataclasses.dataclass
class GPUDevice:
    index: int
    name: str
    vendor: str
    vram_mb: int
    render_node: str = ""
    card_path: str = ""
    pci_bus_id: str = ""
    is_discrete: bool = True
    is_virtual: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def is_virtual_gpu_name(name: str) -> bool:
    """Return True if the adapter name matches a known virtual/software display driver."""
    low = (name or "").strip().lower()
    return any(kw in low for kw in _VIRTUAL_GPU_KEYWORDS)


def _clean_cpu_name(raw: str) -> str:
    clean = re.sub(r"\(R\)|\(TM\)|CPU|Processor|@\s*[\d.]+\s*GHz", "", raw or "", flags=re.I)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:60]


def detect_cpu_name() -> str:
    """Detect and normalize the host CPU marketing name."""
    raw = ""
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                raw = str(val or "")
        except Exception:
            raw = ""
    else:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            hardware_fallback = ""
            for line in cpuinfo.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                key = k.strip().lower()
                val = v.strip()
                if key == "model name" and val:
                    raw = val
                    break
                if key == "hardware" and val and not hardware_fallback:
                    hardware_fallback = val
            if not raw and hardware_fallback:
                raw = hardware_fallback
        except Exception:
            raw = ""

        if not raw:
            try:
                out = subprocess.check_output(
                    ["lscpu"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                    creationflags=subprocess_creationflags(),
                )
                for line in out.splitlines():
                    if line.lower().startswith("model name:") and ":" in line:
                        raw = line.split(":", 1)[1].strip()
                        break
            except Exception:
                pass

    if not raw:
        raw = platform.processor() or ""
    return _clean_cpu_name(raw)


def _parse_proc_meminfo(text: str) -> tuple[float, float, float] | None:
    vals_kb: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        parts = v.strip().split()
        if not parts:
            continue
        try:
            vals_kb[k.strip()] = int(parts[0])
        except ValueError:
            continue
    total_kb = vals_kb.get("MemTotal", 0)
    if total_kb <= 0:
        return None
    if "MemAvailable" in vals_kb:
        avail_kb = vals_kb["MemAvailable"]
    else:
        avail_kb = vals_kb.get("MemFree", 0) + vals_kb.get("Buffers", 0) + vals_kb.get("Cached", 0)
    used_kb = max(0, total_kb - avail_kb)
    total_gb = total_kb / (1024 ** 2)
    used_gb = used_kb / (1024 ** 2)
    pct = 100.0 * used_kb / total_kb
    return round(used_gb, 2), round(total_gb, 2), round(max(0.0, min(100.0, pct)), 1)


def get_memory_info() -> tuple[float, float, float]:
    """Return (used_gb, total_gb, pct) using native OS APIs with zero third-party deps."""
    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                tot = ms.ullTotalPhys / (1024 ** 3)
                used = (ms.ullTotalPhys - ms.ullAvailPhys) / (1024 ** 3)
                pct = float(ms.dwMemoryLoad)
                return round(used, 2), round(tot, 2), round(pct, 1)
        except Exception:
            pass
    else:
        try:
            text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            parsed = _parse_proc_meminfo(text)
            if parsed is not None:
                return parsed
        except Exception:
            pass
    return 0.0, 16.0, 0.0


def _normalize_pci_bus_id(bus_id: str) -> str:
    raw = (bus_id or "").strip().lower()
    if not raw:
        return ""
    m = re.match(r"^(?:([0-9a-f]+):)?([0-9a-f]{2}):([0-9a-f]{2})\.([0-9a-f])$", raw)
    if not m:
        return raw
    dom = m.group(1) or "0000"
    if len(dom) > 4:
        dom = dom[-4:]
    else:
        dom = dom.zfill(4)
    return f"{dom}:{m.group(2)}:{m.group(3)}.{m.group(4)}"


def _vendor_from_id_or_name(device_id: str = "", name: str = "") -> str:
    dev_low = (device_id or "").lower()
    name_low = (name or "").lower()
    if "ven_10de" in dev_low or dev_low == "0x10de" or "10de" == dev_low:
        return "nvidia"
    if "ven_1002" in dev_low or dev_low == "0x1002" or "1002" == dev_low:
        return "amd"
    if "ven_8086" in dev_low or dev_low == "0x8086" or "8086" == dev_low:
        return "intel"

    if any(k in name_low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        return "nvidia"
    if any(k in name_low for k in ("amd", "radeon", "instinct", "firepro")):
        return "amd"
    if any(k in name_low for k in ("intel", "arc", "iris", "uhd graphics", "hd graphics")):
        return "intel"
    return "unknown"


def _guess_is_discrete(vendor: str, name: str, vram_mb: int) -> bool:
    low = (name or "").lower()
    if is_virtual_gpu_name(low) or vendor == "cpu":
        return False
    if vendor == "nvidia":
        return True
    if vendor == "intel":
        if "arc" in low or vram_mb >= 4096:
            return True
        if any(k in low for k in ("uhd", "iris", "hd graphics")):
            return False
        return vram_mb >= 2048
    if vendor == "amd":
        if any(k in low for k in ("rx ", "instinct", "firepro", "radeon pro", "w6", "w7", "vega 56", "vega 64")):
            return True
        if any(k in low for k in ("radeon(tm) graphics", "680m", "780m", "890m", "610m", "740m", "760m")):
            return vram_mb >= 4096
        if "radeon graphics" in low and vram_mb < 2048:
            return False
        return vram_mb >= 2048
    return vram_mb >= 2048


def _parse_registry_vram_mb(val: Any) -> int:
    """Parse Windows HardwareInformation.(qw)MemorySize (REG_QWORD int or 4/8-byte LE REG_BINARY)."""
    if isinstance(val, int) and not isinstance(val, bool):
        return max(0, val // (1024 * 1024))
    if isinstance(val, (bytes, bytearray)):
        if len(val) == 8:
            return int(struct.unpack("<Q", val)[0] // (1024 * 1024))
        if len(val) == 4:
            return int(struct.unpack("<I", val)[0] // (1024 * 1024))
    return 0


def _query_nvidia_smi_gpus() -> list[GPUDevice]:
    gpus: list[GPUDevice] = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,pci.bus_id",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
            creationflags=subprocess_creationflags(),
        ).strip()
    except Exception:
        return gpus

    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            idx = len(gpus)
        name = parts[1]
        try:
            vram_mb = int(float(parts[2]))
        except ValueError:
            vram_mb = 0
        bus_id = _normalize_pci_bus_id(parts[3]) if len(parts) >= 4 else ""
        if not name or is_virtual_gpu_name(name):
            continue
        gpus.append(
            GPUDevice(
                index=idx,
                name=name,
                vendor="nvidia",
                vram_mb=vram_mb,
                pci_bus_id=bus_id,
                is_discrete=True,
                is_virtual=False,
            )
        )
    return gpus


def _read_windows_registry_gpus() -> list[GPUDevice]:
    gpus: list[GPUDevice] = []
    if os.name != "nt":
        return gpus
    try:
        import winreg
    except Exception:
        return gpus

    try:
        base_key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_REG_KEY)
    except Exception:
        return gpus

    with base_key:
        idx = 0
        while True:
            try:
                sub_name = winreg.EnumKey(base_key, idx)
                idx += 1
            except OSError:
                break
            if not re.match(r"^\d{4}$", sub_name):
                continue
            try:
                with winreg.OpenKey(base_key, sub_name) as sub_key:
                    try:
                        desc, _ = winreg.QueryValueEx(sub_key, "DriverDesc")
                        name = str(desc or "").strip()
                    except OSError:
                        continue
                    if not name or is_virtual_gpu_name(name):
                        continue

                    match_id = ""
                    try:
                        mid, _ = winreg.QueryValueEx(sub_key, "MatchingDeviceId")
                        match_id = str(mid or "")
                    except OSError:
                        pass

                    vram_mb = 0
                    for value_name in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                        try:
                            raw_vram, _ = winreg.QueryValueEx(sub_key, value_name)
                            parsed = _parse_registry_vram_mb(raw_vram)
                            if parsed > 0:
                                vram_mb = parsed
                                break
                        except OSError:
                            continue

                    vendor = _vendor_from_id_or_name(match_id, name)
                    gpus.append(
                        GPUDevice(
                            index=len(gpus),
                            name=name,
                            vendor=vendor,
                            vram_mb=vram_mb,
                            is_discrete=_guess_is_discrete(vendor, name, vram_mb),
                            is_virtual=False,
                        )
                    )
            except OSError:
                continue
    return gpus


def _read_windows_cim_gpus_fallback() -> list[GPUDevice]:
    """Last-resort WMI/CIM fallback only when registry and nvidia-smi yield nothing."""
    gpus: list[GPUDevice] = []
    if os.name != "nt":
        return gpus
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,PNPDeviceID | ConvertTo-Json -Compress",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=6,
            creationflags=subprocess_creationflags(),
        ).strip()
        if not out:
            return gpus
        data = json.loads(out)
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("Name") or "").strip()
            if not name or is_virtual_gpu_name(name):
                continue
            pnp = str(item.get("PNPDeviceID") or "")
            raw_ram = item.get("AdapterRAM") or 0
            try:
                vram_mb = max(0, int(raw_ram) // (1024 * 1024))
            except Exception:
                vram_mb = 0
            vendor = _vendor_from_id_or_name(pnp, name)
            gpus.append(
                GPUDevice(
                    index=len(gpus),
                    name=name,
                    vendor=vendor,
                    vram_mb=vram_mb,
                    is_discrete=_guess_is_discrete(vendor, name, vram_mb),
                    is_virtual=False,
                )
            )
    except Exception:
        pass
    return gpus


def _query_linux_amd_smi_names() -> dict[str, str]:
    """Optionally enrich AMD GPU names via amd-smi or rocm-smi."""
    names: dict[str, str] = {}
    for cmd in (
        ["rocm-smi", "--showproductname", "--showmeminfo", "vram"],
        ["amd-smi", "static", "--asic"],
    ):
        try:
            out = subprocess.check_output(
                cmd,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=subprocess_creationflags(),
            )
        except Exception:
            continue
        for line in out.splitlines():
            m = re.search(r"GPU\[(\d+)\].*Card Series:\s*(.+)", line, re.I)
            if m:
                names[m.group(1)] = m.group(2).strip()
        if names:
            break
    return names


def _query_lspci_gpu_name(pci_slot: str) -> str:
    if not pci_slot:
        return ""
    try:
        out = subprocess.check_output(
            ["lspci", "-mm", "-s", pci_slot],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
            creationflags=subprocess_creationflags(),
        ).strip()
        if not out:
            return ""
        fields = re.findall(r'"([^"]*)"', out)
        # lspci -mm fields: slot, class, vendor, device, ...
        if len(fields) >= 4:
            vendor_name, device_name = fields[1].strip(), fields[2].strip()
            if vendor_name and device_name:
                return f"{vendor_name} {device_name}" if vendor_name.lower() not in device_name.lower() else device_name
    except Exception:
        pass
    return ""


def _sort_and_reindex_gpus(gpus: list[GPUDevice]) -> list[GPUDevice]:
    filtered = [g for g in gpus if not g.is_virtual and not is_virtual_gpu_name(g.name)]
    filtered.sort(key=lambda g: (0 if g.is_discrete else 1, -int(g.vram_mb), g.name.lower()))
    for idx, dev in enumerate(filtered):
        dev.index = idx
    return filtered


def _detect_windows_gpus() -> list[GPUDevice]:
    nv_gpus = _query_nvidia_smi_gpus()
    reg_gpus = _read_windows_registry_gpus()

    merged: list[GPUDevice] = list(nv_gpus)
    nv_names = {g.name.lower() for g in nv_gpus}

    for rg in reg_gpus:
        if rg.vendor == "nvidia" and nv_gpus:
            # Prefer nvidia-smi metadata for NVIDIA devices to avoid duplicate entries.
            if rg.name.lower() in nv_names or len(nv_gpus) >= 1:
                continue
        merged.append(rg)

    if not merged:
        merged = _read_windows_cim_gpus_fallback()

    return _sort_and_reindex_gpus(merged)


def _detect_linux_gpus() -> list[GPUDevice]:
    nv_gpus = _query_nvidia_smi_gpus()
    nv_by_bus: dict[str, GPUDevice] = {g.pci_bus_id: g for g in nv_gpus if g.pci_bus_id}

    drm_root = Path("/sys/class/drm")
    amd_smi_names: dict[str, str] | None = None
    amd_idx = 0
    discovered: list[GPUDevice] = []
    seen_buses: set[str] = set()

    if drm_root.is_dir():
        for entry in sorted(drm_root.iterdir(), key=lambda p: p.name):
            if not entry.name.startswith("card") or "-" in entry.name:
                continue
            dev_dir = entry / "device"
            if not dev_dir.is_dir():
                continue

            vendor_hex = ""
            device_hex = ""
            pci_slot = ""
            vram_mb = 0
            render_node = ""

            try:
                vendor_hex = (dev_dir / "vendor").read_text(encoding="utf-8", errors="replace").strip().lower()
            except Exception:
                pass
            try:
                device_hex = (dev_dir / "device").read_text(encoding="utf-8", errors="replace").strip().lower()
            except Exception:
                pass
            try:
                uevent = (dev_dir / "uevent").read_text(encoding="utf-8", errors="replace")
                for line in uevent.splitlines():
                    if line.startswith("PCI_SLOT_NAME="):
                        pci_slot = _normalize_pci_bus_id(line.split("=", 1)[1])
                        break
            except Exception:
                pass
            try:
                vram_bytes = int((dev_dir / "mem_info_vram_total").read_text(encoding="utf-8").strip())
                vram_mb = max(0, vram_bytes // (1024 * 1024))
            except Exception:
                vram_mb = 0

            drm_sub = dev_dir / "drm"
            if drm_sub.is_dir():
                renders = sorted(p.name for p in drm_sub.iterdir() if p.name.startswith("renderD"))
                if renders:
                    render_node = f"/dev/dri/{renders[0]}"

            vendor = _vendor_from_id_or_name(vendor_hex, "")
            if pci_slot and pci_slot in nv_by_bus:
                nv_dev = nv_by_bus[pci_slot]
                nv_dev.render_node = render_node or nv_dev.render_node
                nv_dev.card_path = str(entry)
                seen_buses.add(pci_slot)
                discovered.append(nv_dev)
                continue

            name = ""
            if vendor == "amd":
                if amd_smi_names is None:
                    amd_smi_names = _query_linux_amd_smi_names()
                name = amd_smi_names.get(str(amd_idx), "")
                amd_idx += 1
            if not name and pci_slot:
                name = _query_lspci_gpu_name(pci_slot)
            if not name:
                name = f"{vendor.upper()} GPU ({device_hex or 'unknown'})"

            if is_virtual_gpu_name(name):
                continue

            if pci_slot:
                seen_buses.add(pci_slot)
            discovered.append(
                GPUDevice(
                    index=len(discovered),
                    name=name,
                    vendor=vendor,
                    vram_mb=vram_mb,
                    render_node=render_node,
                    card_path=str(entry),
                    pci_bus_id=pci_slot,
                    is_discrete=_guess_is_discrete(vendor, name, vram_mb),
                    is_virtual=False,
                )
            )

    for nv_dev in nv_gpus:
        if nv_dev.pci_bus_id and nv_dev.pci_bus_id in seen_buses:
            continue
        discovered.append(nv_dev)

    return _sort_and_reindex_gpus(discovered)


def detect_gpus() -> list[GPUDevice]:
    """Detect physical GPUs across Windows and Linux, excluding virtual adapters."""
    if os.name == "nt":
        return _detect_windows_gpus()
    return _detect_linux_gpus()


def _ipv4_key(ip: str) -> tuple[int, int, int, int]:
    try:
        parts = [int(x) for x in ip.split(".")]
        if len(parts) == 4 and all(0 <= x <= 255 for x in parts):
            return (parts[0], parts[1], parts[2], parts[3])
    except Exception:
        pass
    return (999, 999, 999, 999)


def is_valid_lan_ip(ip: str) -> bool:
    """Return True if `ip` is a valid non-loopback, non-link-local IPv4 address."""
    if not ip or ip.startswith(_INVALID_LAN_PREFIXES):
        return False
    return _ipv4_key(ip) != (999, 999, 999, 999)


def parse_ipconfig_text(text: str) -> dict[str, dict[str, Any]]:
    """Parse Windows `ipconfig` output (English or Chinese) into per-IP adapter metadata."""
    adapter_info: dict[str, dict[str, Any]] = {}
    cur_adapter = ""
    cur_virtual = False
    cur_ips: list[str] = []
    cur_has_gw = False
    in_gateway = False

    def _flush() -> None:
        if not cur_adapter:
            return
        for ip in cur_ips:
            adapter_info[ip] = {
                "is_virtual": cur_virtual,
                "has_gateway": cur_has_gw,
                "adapter": cur_adapter,
            }

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if not stripped:
            in_gateway = False
            continue
        if not line[:1].isspace() and stripped.endswith(":"):
            _flush()
            cur_adapter = stripped[:-1].strip()
            low = cur_adapter.lower()
            cur_virtual = any(k in low for k in _VIRTUAL_ADAPTER_KEYWORDS)
            cur_ips = []
            cur_has_gw = False
            in_gateway = False
            continue
        if not cur_adapter:
            continue
        low_line = stripped.lower()
        if "ipv4" in low_line and ":" in stripped:
            in_gateway = False
            val = stripped.split(":", 1)[1]
            for m in _IPV4_RE.findall(val):
                if is_valid_lan_ip(m):
                    cur_ips.append(m)
            continue
        if ("default gateway" in low_line or "默认网关" in stripped) and ":" in stripped:
            in_gateway = True
            val = stripped.split(":", 1)[1]
            for m in _IPV4_RE.findall(val):
                if m != "0.0.0.0" and _ipv4_key(m) != (999, 999, 999, 999):
                    cur_has_gw = True
            continue
        if in_gateway:
            if ":" in stripped and any(ch.isalpha() or ord(ch) > 127 for ch in stripped.split(":", 1)[0]):
                in_gateway = False
            else:
                for m in _IPV4_RE.findall(stripped):
                    if m != "0.0.0.0" and _ipv4_key(m) != (999, 999, 999, 999):
                        cur_has_gw = True
    _flush()
    return adapter_info


def parse_linux_ip_addr_json(addr_json: str, default_route_json: str = "") -> dict[str, dict[str, Any]]:
    """Parse Linux `ip -j -4 addr show` (and optional default route JSON) into per-IP metadata."""
    adapter_info: dict[str, dict[str, Any]] = {}
    gw_ifaces: set[str] = set()
    if default_route_json and default_route_json.strip():
        try:
            routes = json.loads(default_route_json)
            if isinstance(routes, list):
                for r in routes:
                    if isinstance(r, dict) and r.get("dev"):
                        gw_ifaces.add(str(r["dev"]))
        except Exception:
            pass

    if not addr_json or not addr_json.strip():
        return adapter_info
    try:
        ifaces = json.loads(addr_json)
    except Exception:
        return adapter_info
    if not isinstance(ifaces, list):
        return adapter_info

    for iface in ifaces:
        if not isinstance(iface, dict):
            continue
        ifname = str(iface.get("ifname") or "").strip()
        if not ifname:
            continue
        low = ifname.lower()
        is_virtual = any(low == p or low.startswith(p) for p in _LINUX_VIRTUAL_IFACE_PREFIXES)
        has_gw = ifname in gw_ifaces
        for addr in iface.get("addr_info") or []:
            if not isinstance(addr, dict):
                continue
            if addr.get("family") not in ("inet", None):
                continue
            ip = str(addr.get("local") or "").strip()
            if is_valid_lan_ip(ip):
                adapter_info[ip] = {
                    "is_virtual": is_virtual,
                    "has_gateway": has_gw,
                    "adapter": ifname,
                }
    return adapter_info


def select_primary_lan_ip(
    ips: set[str],
    outbound_ip: str = "",
    adapter_info: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    """Select the primary LAN IPv4 address, preferring physical default-route NICs."""
    info_map = adapter_info or {}
    valid_ips = {ip for ip in ips if is_valid_lan_ip(ip)}
    if outbound_ip and is_valid_lan_ip(outbound_ip):
        valid_ips.add(outbound_ip)
    if not valid_ips:
        return "", []

    def _rank(ip: str) -> tuple[int, int, int, int, int, tuple[int, int, int, int]]:
        meta = info_map.get(ip, {})
        is_virtual = 1 if meta.get("is_virtual") else 0
        has_gw = bool(meta.get("has_gateway")) or (bool(outbound_ip) and ip == outbound_ip)
        no_gateway = 0 if has_gw else 1
        not_outbound = 0 if (outbound_ip and ip == outbound_ip) else 1
        is_bridge_dot1 = 1 if ip.endswith(".1") else 0
        if ip.startswith("172.17."):
            subnet_prio = 0
        elif ip.startswith(("192.168.", "10.", "172.")):
            subnet_prio = 1
        else:
            subnet_prio = 2
        return (is_virtual, no_gateway, not_outbound, is_bridge_dot1, subnet_prio, _ipv4_key(ip))

    ranked = sorted(valid_ips, key=_rank)
    primary = ranked[0]
    non_virtual = [ip for ip in valid_ips if not info_map.get(ip, {}).get("is_virtual")]
    sorted_ips = sorted(non_virtual or valid_ips, key=_ipv4_key)
    return primary, sorted_ips


def _detect_adapter_info() -> dict[str, dict[str, Any]]:
    if os.name == "nt":
        try:
            raw = subprocess.check_output(
                ["ipconfig"],
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=subprocess_creationflags(),
            )
            try:
                text = raw.decode("mbcs")
            except Exception:
                text = raw.decode("utf-8", errors="replace")
            return parse_ipconfig_text(text)
        except Exception:
            return {}

    try:
        addr_json = subprocess.check_output(
            ["ip", "-j", "-4", "addr", "show"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
            creationflags=subprocess_creationflags(),
        )
        route_json = ""
        try:
            route_json = subprocess.check_output(
                ["ip", "-j", "-4", "route", "show", "default"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=subprocess_creationflags(),
            )
        except Exception:
            pass
        return parse_linux_ip_addr_json(addr_json, route_json)
    except Exception:
        return {}


def detect_lan_ips() -> tuple[str, list[str]]:
    """Detect local IPv4 addresses across Windows and Linux, prioritizing physical NICs."""
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if is_valid_lan_ip(ip):
                ips.add(ip)
    except Exception:
        pass

    if os.name != "nt":
        try:
            out = subprocess.check_output(
                ["hostname", "-I"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
                creationflags=subprocess_creationflags(),
            )
            for token in out.split():
                if is_valid_lan_ip(token):
                    ips.add(token)
        except Exception:
            pass

    outbound_ip = ""
    for probe_host in ("223.5.5.5", "114.114.114.114"):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(0.5)
            try:
                s.connect((probe_host, 80))
                cand = str(s.getsockname()[0])
                if is_valid_lan_ip(cand):
                    outbound_ip = cand
                    ips.add(cand)
                    break
            finally:
                s.close()
        except Exception:
            continue

    adapter_info = _detect_adapter_info()
    ips.update(ip for ip in adapter_info if is_valid_lan_ip(ip))
    return select_primary_lan_ip(ips, outbound_ip=outbound_ip, adapter_info=adapter_info)


class SystemMetricsSampler:
    """Cross-platform CPU/RAM/GPU/VRAM/Temp sampler for heartbeat telemetry."""

    def __init__(self) -> None:
        self._prev_win_cpu: tuple[int, int, int] | None = None
        self._prev_linux_cpu: tuple[int, int] | None = None

    def _read_win_cpu_times(self) -> tuple[int, int, int] | None:
        if os.name != "nt":
            return None
        try:
            import ctypes

            class _FILETIME(ctypes.Structure):
                _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

            def _ft2i(ft) -> int:
                return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)

            idle, kern, user = _FILETIME(), _FILETIME(), _FILETIME()
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return _ft2i(idle), _ft2i(kern), _ft2i(user)
        except Exception:
            pass
        return None

    def _read_linux_cpu_times(self) -> tuple[int, int] | None:
        try:
            first = Path("/proc/stat").read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if not first.startswith("cpu "):
                return None
            parts = [int(x) for x in first.split()[1:]]
            if len(parts) < 4:
                return None
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            total = sum(parts)
            return idle, total
        except Exception:
            return None

    def _sample_cpu_pct(self) -> float | None:
        if os.name == "nt":
            cur = self._read_win_cpu_times()
            if cur is None:
                return None
            if self._prev_win_cpu is None:
                self._prev_win_cpu = cur
                time.sleep(0.15)
                cur = self._read_win_cpu_times()
                if cur is None:
                    return None
            di = cur[0] - self._prev_win_cpu[0]
            dk = cur[1] - self._prev_win_cpu[1]
            du = cur[2] - self._prev_win_cpu[2]
            tot = dk + du
            if tot <= 0:
                return None
            self._prev_win_cpu = cur
            pct = 100.0 * (tot - di) / tot
            return round(max(0.0, min(100.0, pct)), 1)

        cur_l = self._read_linux_cpu_times()
        if cur_l is None:
            return None
        if self._prev_linux_cpu is None:
            self._prev_linux_cpu = cur_l
            time.sleep(0.15)
            cur_l = self._read_linux_cpu_times()
            if cur_l is None:
                return None
        di = cur_l[0] - self._prev_linux_cpu[0]
        dt = cur_l[1] - self._prev_linux_cpu[1]
        if dt <= 0:
            return None
        self._prev_linux_cpu = cur_l
        pct = 100.0 * (dt - di) / dt
        return round(max(0.0, min(100.0, pct)), 1)

    def _sample_nvidia_smi(self, out: dict[str, Any]) -> bool:
        try:
            raw = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=subprocess_creationflags(),
            ).strip()
            if raw:
                parts = [p.strip() for p in raw.splitlines()[0].split(",")]
                if len(parts) >= 4:
                    out["gpu_util_pct"] = int(float(parts[0]))
                    out["vram_used_mb"] = int(float(parts[1]))
                    out["vram_total_mb"] = int(float(parts[2]))
                    out["gpu_temp_c"] = int(float(parts[3]))
                    return True
        except Exception:
            pass
        return False

    def _sample_linux_sysfs_gpu(self, card_path: str, out: dict[str, Any]) -> None:
        if not card_path:
            return
        dev_dir = Path(card_path) / "device"
        if not dev_dir.is_dir():
            return
        try:
            busy = (dev_dir / "gpu_busy_percent").read_text(encoding="utf-8").strip()
            out["gpu_util_pct"] = int(float(busy))
        except Exception:
            pass
        try:
            used_b = int((dev_dir / "mem_info_vram_used").read_text(encoding="utf-8").strip())
            out["vram_used_mb"] = int(used_b // (1024 * 1024))
        except Exception:
            pass
        try:
            tot_b = int((dev_dir / "mem_info_vram_total").read_text(encoding="utf-8").strip())
            out["vram_total_mb"] = int(tot_b // (1024 * 1024))
        except Exception:
            pass
        hwmon_dir = dev_dir / "hwmon"
        if hwmon_dir.is_dir():
            for hm in sorted(hwmon_dir.glob("hwmon*")):
                temp_file = hm / "temp1_input"
                if temp_file.is_file():
                    try:
                        millic = float(temp_file.read_text(encoding="utf-8").strip())
                        out["gpu_temp_c"] = int(round(millic / 1000.0))
                        break
                    except Exception:
                        continue

    def _sample_amd_smi_fallback(self, out: dict[str, Any]) -> None:
        if out["gpu_util_pct"] is not None and out["vram_used_mb"] is not None and out["gpu_temp_c"] is not None:
            return
        try:
            raw = subprocess.check_output(
                ["rocm-smi", "--showuse", "--showtemp", "--showmeminfo", "vram", "--json"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=subprocess_creationflags(),
            ).strip()
            data = json.loads(raw)
            if isinstance(data, dict) and data:
                card = next(iter(data.values()))
                if isinstance(card, dict):
                    if out["gpu_util_pct"] is None and "GPU use (%)" in card:
                        out["gpu_util_pct"] = int(float(card["GPU use (%)"]))
                    if out["gpu_temp_c"] is None:
                        for k, v in card.items():
                            if "temperature" in k.lower():
                                out["gpu_temp_c"] = int(round(float(v)))
                                break
                    if out["vram_used_mb"] is None and "VRAM Total Used Memory (B)" in card:
                        out["vram_used_mb"] = int(int(card["VRAM Total Used Memory (B)"]) // (1024 * 1024))
                    if out["vram_total_mb"] is None and "VRAM Total Memory (B)" in card:
                        out["vram_total_mb"] = int(int(card["VRAM Total Memory (B)"]) // (1024 * 1024))
        except Exception:
            pass

    def sample(
        self,
        gpus: list[GPUDevice] | None = None,
        has_gpu: bool | None = None,
    ) -> dict[str, Any]:
        """Sample host CPU, RAM, and GPU telemetry."""
        used_gb, tot_gb, ram_pct = get_memory_info()
        out: dict[str, Any] = {
            "cpu_pct": self._sample_cpu_pct(),
            "ram_used_gb": used_gb,
            "ram_total_gb": tot_gb,
            "ram_pct": ram_pct,
            "gpu_util_pct": None,
            "vram_used_mb": None,
            "vram_total_mb": None,
            "gpu_temp_c": None,
        }
        if gpus:
            if any(g.vendor == "nvidia" for g in gpus):
                self._sample_nvidia_smi(out)
            else:
                primary = gpus[0]
                if os.name != "nt" and primary.card_path:
                    self._sample_linux_sysfs_gpu(primary.card_path, out)
                if primary.vendor == "amd":
                    self._sample_amd_smi_fallback(out)
        elif has_gpu:
            self._sample_nvidia_smi(out)
        return out


def detect_hardware(
    encoder_pref: str = "auto",
    gl_backend_pref: str = "auto",
    gpu_ids: list[int] | None = None,
    skip_probe: bool = False,
) -> dict[str, Any]:
    """Detect CPU, RAM, GPUs, GL backend, H.264 encoders, and safe worker concurrency."""
    import gl_backend
    import video_encoder

    cpu_cnt = os.cpu_count() or 4
    cpu_name = detect_cpu_name()
    _, ram_gb, _ = get_memory_info()
    all_gpus = detect_gpus()

    if gpu_ids is not None:
        wanted = {int(i) for i in gpu_ids}
        selected_gpus = [g for g in all_gpus if g.index in wanted]
    else:
        discrete = [g for g in all_gpus if g.is_discrete]
        selected_gpus = discrete if discrete else list(all_gpus)

    primary_gpu = selected_gpus[0] if selected_gpus else None
    gpu_name = primary_gpu.name if primary_gpu else "CPU-only"
    gpu_vendor = primary_gpu.vendor if primary_gpu else "cpu"
    vram_mb = int(primary_gpu.vram_mb) if primary_gpu else 0
    vaapi_device = (
        primary_gpu.render_node
        if primary_gpu and primary_gpu.render_node
        else video_encoder.find_vaapi_device()
    )

    gl_details = gl_backend.select_gl_backend(
        preferred=gl_backend_pref,
        device_id=(primary_gpu.index if primary_gpu else None),
        probe=not skip_probe,
    )
    chosen_gl = str(gl_details.get("backend") or "glfw")

    if skip_probe:
        pref_enc = video_encoder.normalize_encoder_name(encoder_pref)
        cands = video_encoder.encoder_candidates_for_platform(os.name, gpu_vendor=gpu_vendor)
        if pref_enc != "auto":
            chosen_enc = pref_enc
            avail_encs = [pref_enc]
        else:
            chosen_enc = cands[0] if cands else "libx264"
            avail_encs = list(cands)
        enc_info: dict[str, Any] = {
            "selected": chosen_enc,
            "available": avail_encs,
            "probe_log": {},
            "vaapi_device": vaapi_device,
            "is_hardware": chosen_enc != "libx264",
        }
    else:
        enc_info = video_encoder.detect_available_encoders(
            preferred=encoder_pref,
            gpu_vendor=gpu_vendor,
            vaapi_device=vaapi_device,
        )

    selected_encoder = str(enc_info.get("selected") or "libx264")
    available_encoders = list(enc_info.get("available") or ["libx264"])
    vaapi_device = enc_info.get("vaapi_device") or vaapi_device

    # Four-guardrail auto concurrency (CPU, VRAM, physical RAM, hard cap)
    cpu_cap = max(2, (cpu_cnt - 2) // 2)
    ram_cap = max(2, int((ram_gb - 4.0) // 1.5))
    vram_gpus = [g for g in selected_gpus if g.vram_mb > 0]
    if vram_gpus:
        vram_cap = sum(max(2, int((g.vram_mb - 2000) // 1100)) for g in vram_gpus)
        rec_workers = min(cpu_cap, vram_cap, ram_cap, 12)
    else:
        vram_cap = 0
        rec_workers = min(cpu_cap, ram_cap, 8)

    gpu_count = len(selected_gpus)
    planned = video_encoder.plan_worker_encoders(
        rec_workers,
        selected_encoder,
        gpu_count=max(1, gpu_count),
    )
    hw_enc_workers = sum(1 for e in planned if e != "libx264")
    nvenc_workers = sum(1 for e in planned if e == "h264_nvenc")
    has_nvenc = "h264_nvenc" in available_encoders

    cpu_enc_workers = rec_workers - hw_enc_workers
    if hw_enc_workers > 0 and cpu_enc_workers > 0:
        encoder_summary = f"{hw_enc_workers}x{selected_encoder} + {cpu_enc_workers}xlibx264"
    elif hw_enc_workers > 0:
        encoder_summary = f"{hw_enc_workers}x{selected_encoder}"
    else:
        encoder_summary = f"{rec_workers}xlibx264"

    return {
        # Legacy keys
        "cpu_logical": cpu_cnt,
        "cpu_name": cpu_name,
        "ram_gb": round(ram_gb, 1),
        "ram_total_gb": round(ram_gb, 1),
        "gpu_name": gpu_name,
        "vram_mb": vram_mb,
        "has_nvenc": has_nvenc,
        "cpu_cap": cpu_cap,
        "vram_cap": vram_cap,
        "ram_cap": ram_cap,
        "recommended_workers": rec_workers,
        "nvenc_workers": nvenc_workers,
        # New cross-platform keys
        "os_name": os.name,
        "gpu_vendor": gpu_vendor,
        "gpus": [g.to_dict() for g in selected_gpus],
        "gpu_count": gpu_count,
        "gl_backend": chosen_gl,
        "gl_details": gl_details,
        "selected_encoder": selected_encoder,
        "available_encoders": available_encoders,
        "hw_enc_workers": hw_enc_workers,
        "encoder_summary": encoder_summary,
        "vaapi_device": vaapi_device,
    }
