"""
What this machine has: CPU, RAM and every GPU, on Windows, Linux and macOS.

Read automatically, never asked of the user. Each platform needs its
own sources, because no single one is right everywhere:

    NVIDIA (any OS)   nvidia-smi, installed with the driver. Exact total
                      and free memory per card.
    Windows, others   the display-adapter entries in the registry.
                      HardwareInformation.qwMemorySize is a 64-bit size;
                      the better-known Win32_VideoController.AdapterRAM
                      is 32-bit and reports any card over 4 GB as 4 GB.
    Linux, others     /sys/class/drm. amdgpu publishes total and used
                      VRAM there; names come from lspci when installed.
    macOS             system_profiler for the GPU, sysctl for the CPU
                      and RAM. Apple Silicon has no separate VRAM: the
                      GPU shares system memory and macOS lets it use
                      roughly two-thirds to three-quarters of it, so that
                      share is what is reported, marked as shared.

The parsing is kept apart from the probing, so every format is tested
without needing the hardware it describes.
"""

import ctypes
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# PCI vendor ids, as they appear in device ids and sysfs.
_VENDORS = {
    "10de": "nvidia",
    "1002": "amd",
    "1022": "amd",
    "8086": "intel",
    "106b": "apple",
    "5143": "qualcomm",
    "1414": "microsoft",   # Basic Display Adapter, Hyper-V: not a real GPU
}

# Below this a GPU's "dedicated" memory is a carve-out of system RAM, as
# on most integrated graphics, not memory a model could live in.
_SHARED_BELOW_GB = 2.0


def _run(args, timeout=10):
    """A command's stdout, or "" if it is missing or fails."""

    try:
        return subprocess.run(
            args, capture_output=True, timeout=timeout,
            # Decoded leniently: with Python 3.15's UTF-8 default, a tool
            # printing in the console's code page would otherwise raise
            # UnicodeDecodeError out of hardware detection.
            encoding="utf-8", errors="replace",
            creationflags=_NO_WINDOW,
        ).stdout or ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def vendor_from_pci(text: str):
    """Vendor name from anything containing a PCI vendor id."""

    # Case-insensitive: NVIDIA's registry entries say "pci\ven_10de",
    # most others "PCI\VEN_1002".
    match = re.search(r"(?:VEN_|0x|^)([0-9a-f]{4})", text or "", re.IGNORECASE)
    return _VENDORS.get(match.group(1).lower()) if match else None


def _gpu(name, vendor, vram_gb, shared=None):
    if shared is None:
        shared = vram_gb is None or vram_gb < _SHARED_BELOW_GB

    return {
        "name": " ".join((name or "Unknown GPU").split()),
        "vendor": vendor,
        "vram_gb": round(vram_gb, 1) if vram_gb else None,
        "shared": bool(shared),
    }


# ----------------------------------------------------------------
# Parsers (pure, tested)
# ----------------------------------------------------------------

def parse_nvidia_csv(text: str) -> list:
    """GPUs from `nvidia-smi --query-gpu=name,memory.total` CSV output."""

    gpus = []

    for index, line in enumerate((text or "").strip().splitlines()):
        parts = [part.strip() for part in line.split(",")]

        if len(parts) < 2:
            continue

        try:
            vram = float(parts[1]) / 1024
        except ValueError:
            vram = None

        gpu = _gpu(parts[0], "nvidia", vram, shared=False)
        # nvidia-smi's own numbering, for asking about this card later.
        gpu["index"] = index
        gpus.append(gpu)

    return gpus


def gpu_from_registry(values: dict):
    """A GPU from one Windows display-adapter registry key, or None.

    `values` maps value names to what winreg returned. The memory size
    is a QWORD on current drivers and raw little-endian bytes on some
    older ones.
    """

    vendor = vendor_from_pci(values.get("MatchingDeviceId", ""))
    name = values.get("DriverDesc") or ""

    # Windows' fallback and remote-desktop adapters are not real GPUs.
    # The Basic Display Adapter has no PCI vendor id at all, so it is
    # recognised by name as well.
    if (vendor == "microsoft" or not name
            or re.search(r"Basic (?:Display|Render)|Remote Display", name)):
        return None

    size = values.get("HardwareInformation.qwMemorySize")
    if size is None:
        size = values.get("HardwareInformation.MemorySize")

    if isinstance(size, (bytes, bytearray)):
        size = int.from_bytes(size, "little")

    vram = size / 1024 ** 3 if isinstance(size, int) and size > 0 else None

    return _gpu(name, vendor, vram)


def parse_macos_displays(text: str, ram_gb, wired_limit_mb: int = 0) -> list:
    """GPUs from `system_profiler SPDisplaysDataType -json`.

    Apple Silicon reports no VRAM. Its GPU may use as much unified
    memory as macOS allows: iogpu.wired_limit_mb when someone has raised
    it, otherwise about two-thirds of RAM, three-quarters above 36 GB.
    """

    try:
        entries = json.loads(text or "{}").get("SPDisplaysDataType") or []
    except ValueError:
        return []

    gpus = []

    for entry in entries:
        name = entry.get("sppci_model") or entry.get("_name")
        vendor_text = str(entry.get("spdisplays_vendor") or entry.get("sppci_vendor") or "")
        vram_text = entry.get("spdisplays_vram") or entry.get("spdisplays_vram_shared") or ""

        if "apple" in vendor_text.lower() or str(name).lower().startswith("apple"):
            if wired_limit_mb and wired_limit_mb > 0:
                usable = wired_limit_mb / 1024
            elif ram_gb:
                usable = ram_gb * (0.75 if ram_gb >= 36 else 2 / 3)
            else:
                usable = None

            cores = entry.get("sppci_cores")
            label = f"{name} GPU ({cores}-core)" if cores else f"{name} GPU"
            gpus.append(_gpu(label, "apple", usable, shared=True))
            continue

        match = re.match(r"\s*([\d.]+)\s*(GB|MB)", str(vram_text), re.IGNORECASE)
        vram = None
        if match:
            vram = float(match.group(1)) / (1 if match.group(2).upper() == "GB" else 1024)

        vendor = next(
            (v for key, v in (("amd", "amd"), ("ati", "amd"), ("nvidia", "nvidia"),
                              ("intel", "intel")) if key in vendor_text.lower()),
            vendor_from_pci(vendor_text),
        )
        gpus.append(_gpu(name, vendor, vram,
                         shared=bool(entry.get("spdisplays_vram_shared")) or None))

    return gpus


def read_linux_drm(root=Path("/sys/class/drm"), names: dict = None) -> list:
    """GPUs from sysfs. `names` maps PCI slot to a display name.

    Each card appears once as cardN; the connector entries beside it
    (card0-HDMI-A-1 and so on) are skipped.
    """

    gpus = []
    root = Path(root)

    if not root.is_dir():
        return gpus

    for card in sorted(root.glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue

        device = card / "device"

        def read(name):
            try:
                return (device / name).read_text().strip()
            except OSError:
                return ""

        vendor = vendor_from_pci(read("vendor"))

        try:
            vram = int(read("mem_info_vram_total")) / 1024 ** 3
        except ValueError:
            vram = None

        slot = next(
            (line.split("=", 1)[1] for line in read("uevent").splitlines()
             if line.startswith("PCI_SLOT_NAME=")),
            "",
        )
        name = (names or {}).get(slot) or read("product_name") \
            or f"{(vendor or 'unknown').upper()} GPU"

        gpus.append(_gpu(name, vendor, vram))

    return gpus


def pick_primary(gpus: list):
    """The GPU a model would use: the largest one with its own memory,
    else the largest shared one, else None."""

    if not gpus:
        return None

    return max(
        gpus,
        key=lambda g: (not g["shared"], g["vram_gb"] or 0),
    )


# ----------------------------------------------------------------
# Probes (per platform)
# ----------------------------------------------------------------

def _nvidia_gpus() -> list:
    return parse_nvidia_csv(_run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    ))


def _windows_gpus() -> list:
    import winreg

    gpus = []
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"

    try:
        adapters = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path)
    except OSError:
        return gpus

    with adapters:
        index = 0
        while True:
            try:
                sub = winreg.EnumKey(adapters, index)
            except OSError:
                break
            index += 1

            if not sub.isdigit():
                continue

            values = {}
            try:
                with winreg.OpenKey(adapters, sub) as key:
                    for name in ("DriverDesc", "MatchingDeviceId",
                                 "HardwareInformation.qwMemorySize",
                                 "HardwareInformation.MemorySize"):
                        try:
                            values[name] = winreg.QueryValueEx(key, name)[0]
                        except OSError:
                            pass
            except OSError:
                continue

            gpu = gpu_from_registry(values)
            if gpu:
                gpus.append(gpu)

    return gpus


def _linux_gpus() -> list:
    names = {}

    for line in _run(["lspci", "-mm", "-D"]).splitlines():
        fields = re.findall(r'"([^"]*)"', line)
        slot = line.split(" ", 1)[0]
        # Class, vendor, device: display controllers only.
        if len(fields) >= 3 and re.search(r"VGA|3D|Display", fields[0]):
            names[slot] = f"{fields[1]} {fields[2]}"

    return read_linux_drm(names=names)


def _macos_gpus(ram_gb) -> list:
    try:
        limit = int(_run(["sysctl", "-n", "iogpu.wired_limit_mb"]).strip() or 0)
    except ValueError:
        limit = 0

    return parse_macos_displays(
        _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=30),
        ram_gb, limit,
    )


def _all_gpus(ram_gb) -> list:
    nvidia = _nvidia_gpus()

    if sys.platform == "win32":
        others = _windows_gpus()
    elif sys.platform == "darwin":
        others = _macos_gpus(ram_gb)
    else:
        others = _linux_gpus()

    # nvidia-smi is exact; the generic entry for the same card is not.
    if nvidia:
        others = [g for g in others if g["vendor"] != "nvidia"]

    return nvidia + others


def _total_ram_gb():
    if sys.platform == "win32":

        class MemoryStatus(ctypes.Structure):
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

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)

        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / 1024 ** 3, 1)

        return None

    if sys.platform == "darwin":
        try:
            return round(int(_run(["sysctl", "-n", "hw.memsize"]).strip()) / 1024 ** 3, 1)
        except ValueError:
            return None

    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _physical_cores():
    """Physical CPU cores (not threads), or None if they can't be read.

    llama.cpp's CPU work is often fastest with one thread per physical
    core, so the benchmark tries that count as well as every thread.
    """

    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class ProcessorInfo(ctypes.Structure):
                # SYSTEM_LOGICAL_PROCESSOR_INFORMATION: the union holds a
                # ULONGLONG, so it is 8-byte aligned (32 bytes on x64).
                _fields_ = [
                    ("ProcessorMask", ctypes.c_size_t),
                    ("Relationship", ctypes.c_int),
                    ("Union", ctypes.c_ulonglong * 2),
                ]

            kernel32 = ctypes.windll.kernel32
            size = wintypes.DWORD(0)
            kernel32.GetLogicalProcessorInformation(None, ctypes.byref(size))
            count = size.value // ctypes.sizeof(ProcessorInfo)
            buffer = (ProcessorInfo * count)()

            if not kernel32.GetLogicalProcessorInformation(buffer, ctypes.byref(size)):
                return None

            # Relationship 0 is RelationProcessorCore: one entry per core.
            return sum(1 for entry in buffer if entry.Relationship == 0) or None

        if sys.platform == "darwin":
            return int(_run(["sysctl", "-n", "hw.physicalcpu"]).strip()) or None

        cores = set()
        physical = core = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            key = key.strip()
            if key == "physical id":
                physical = value.strip()
            elif key == "core id":
                core = value.strip()
                cores.add((physical, core))
        return len(cores) or None

    except (OSError, ValueError, AttributeError):
        return None


def _cpu_name():
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0]

        elif sys.platform == "darwin":
            name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])

        else:
            text = Path("/proc/cpuinfo").read_text()
            match = re.search(r"^(?:model name|Hardware|Model)\s*:\s*(.+)$", text, re.MULTILINE)
            name = match.group(1) if match else ""

    except (OSError, ImportError):
        return None

    name = " ".join(str(name).split())
    return name or None


# ----------------------------------------------------------------
# Public
# ----------------------------------------------------------------

@lru_cache(maxsize=1)
def hardware() -> dict:
    """CPU, RAM and GPUs. Read once per run; hardware rarely changes
    while Athena is open."""

    ram = _total_ram_gb()
    gpus = _all_gpus(ram)
    primary = pick_primary(gpus)

    return {
        "cpu": _cpu_name(),
        "cpu_threads": os.cpu_count() or 1,
        "cpu_physical": _physical_cores(),
        "ram_gb": ram,
        "gpus": gpus,
        # The one a model would use, kept flat for the limits.
        "gpu": primary["name"] if primary else None,
        "vram_gb": primary["vram_gb"] if primary else None,
        "gpu_shared": primary["shared"] if primary else False,
    }


def free_vram_gb():
    """Memory free on the primary GPU right now, or None if that can't
    be read here. Not cached: other programs change it constantly."""

    primary = pick_primary(hardware()["gpus"])

    if not primary:
        return None

    if primary["vendor"] == "nvidia":
        # The card the cap applies to, not simply the first one listed.
        first = _run(["nvidia-smi", f"--id={primary.get('index', 0)}",
                      "--query-gpu=memory.free",
                      "--format=csv,noheader,nounits"]).strip().splitlines()
        try:
            return float(first[0]) / 1024 if first else None
        except ValueError:
            return None

    if sys.platform.startswith("linux") and primary["vendor"] == "amd":
        for card in Path("/sys/class/drm").glob("card[0-9]*/device"):
            try:
                total = int((card / "mem_info_vram_total").read_text())
                used = int((card / "mem_info_vram_used").read_text())
                return (total - used) / 1024 ** 3
            except (OSError, ValueError):
                continue

    return None
