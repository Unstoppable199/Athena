"""
Cores, RAM and priority for Ollama's runner processes.

Ollama has options for threads and GPU layers but none for which cores
a model runs on, how much RAM it may hold, or its priority. Those are
set from outside instead, on the runner process Ollama starts for each
loaded model, the same way Ultra's writer is limited:

    cores      processor affinity: the first N logical processors
    RAM        a hard working-set cap (Windows; see resource_limits)
    priority   below normal, so the user's other programs go first

A new runner starts whenever Ollama loads a model, so these are applied
around every call (models/ollama_model.py) and when the limits are saved.
"""

import ctypes
import os
import subprocess
import sys

from services.resource_limits import apply_ram_cap

# Off in the regression tests, which must not pin the user's real Ollama.
ENABLED = True

_PROCESS_SET_INFORMATION = 0x0200
_PROCESS_QUERY_INFORMATION = 0x0400
_BELOW_NORMAL = 0x4000
_NORMAL = 0x0020

# Runner pid -> the limits last applied to it, so repeat calls are free.
_applied = {}


def supported() -> bool:
    """Whether cores can be set here (Windows and Linux)."""

    return sys.platform == "win32" or hasattr(os, "sched_setaffinity")


def _windows_processes() -> list:
    """(pid, parent pid, exe name) for every process, via a snapshot."""

    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(Entry)]
    kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(Entry)]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        return []

    found = []
    try:
        entry = Entry()
        entry.dwSize = ctypes.sizeof(Entry)
        more = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            found.append((entry.th32ProcessID, entry.th32ParentProcessID,
                          entry.szExeFile.lower()))
            more = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)

    return found


def ollama_runners() -> list:
    """Process ids of Ollama's model runners (not its server).

    A runner is any process the Ollama server starts: ollama.exe
    itself, llama-server.exe in recent builds, ollama_llama_server.exe
    in older ones. Athena's own writer is a llama-server too, but its
    parent is Python, so it is never mistaken for one.
    """

    if sys.platform == "win32":
        processes = _windows_processes()
    else:
        try:
            listing = subprocess.run(["ps", "-axo", "pid=,ppid=,comm="], capture_output=True,
                                     text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        processes = []
        for line in listing.splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                processes.append((int(parts[0]), int(parts[1]),
                                  os.path.basename(parts[2]).lower()))

    names = {pid: name for pid, _, name in processes}

    def is_ollama(name):
        return name in ("ollama.exe", "ollama")

    # The server is an ollama process whose parent isn't one.
    servers = {pid for pid, parent, name in processes
               if is_ollama(name) and not is_ollama(names.get(parent, ""))}
    return [pid for pid, parent, _ in processes if parent in servers]


def set_affinity(pid: int, cores) -> tuple:
    """Run a process on its first `cores` logical processors (None: all).
    (ok, message)"""

    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetProcessAffinityMask.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

        handle = kernel32.OpenProcess(_PROCESS_SET_INFORMATION | _PROCESS_QUERY_INFORMATION,
                                      False, pid)
        if not handle:
            return False, f"Could not open process {pid} (error {kernel32.GetLastError()})."
        try:
            current, system = ctypes.c_size_t(), ctypes.c_size_t()
            if not kernel32.GetProcessAffinityMask(handle, ctypes.byref(current),
                                                   ctypes.byref(system)):
                return False, f"Could not read the affinity of process {pid}."
            mask = system.value
            if cores:
                mask, kept, bit = 0, 0, 0
                while kept < cores and (system.value >> bit):
                    if system.value >> bit & 1:
                        mask |= 1 << bit
                        kept += 1
                    bit += 1
            if not kernel32.SetProcessAffinityMask(handle, mask):
                return False, f"Windows refused the core limit (error {kernel32.GetLastError()})."
        finally:
            kernel32.CloseHandle(handle)
        return True, ""

    if hasattr(os, "sched_setaffinity"):
        try:
            total = os.cpu_count() or 1
            os.sched_setaffinity(pid, set(range(min(cores or total, total))))
            return True, ""
        except OSError as error:
            return False, f"Could not set the cores of process {pid}: {error}"

    return False, "Limiting cores isn't supported on this system."


def set_low_priority(pid: int, low: bool) -> tuple:
    """Below-normal priority, or back to normal. (ok, message)"""

    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.OpenProcess(_PROCESS_SET_INFORMATION, False, pid)
        if not handle:
            return False, f"Could not open process {pid}."
        try:
            ok = kernel32.SetPriorityClass(handle, _BELOW_NORMAL if low else _NORMAL)
        finally:
            kernel32.CloseHandle(handle)
        return bool(ok), "" if ok else "Windows refused the priority change."

    try:
        os.setpriority(os.PRIO_PROCESS, pid, 10 if low else 0)
        return True, ""
    except (OSError, AttributeError) as error:
        return False, f"Could not change the priority of process {pid}: {error}"


def apply(limits: dict) -> list:
    """Apply the cores, RAM and priority caps to every Ollama runner.
    Returns notes on anything that couldn't be applied."""

    if not ENABLED:
        return []

    wanted = (limits.get("cpu_cores"), limits.get("ram_gb"), bool(limits.get("low_priority")))
    notes = []
    runners = ollama_runners()

    for pid in runners:
        if _applied.get(pid) == wanted:
            continue
        cores, ram_gb, low = wanted
        for ok, message in (set_affinity(pid, cores) if (cores or pid in _applied) else (True, ""),
                            apply_ram_cap(pid, ram_gb) if (ram_gb or pid in _applied) else (True, ""),
                            set_low_priority(pid, low) if (low or pid in _applied) else (True, "")):
            if not ok and message:
                notes.append(message)
        _applied[pid] = wanted

    # Forget runners that have exited.
    for pid in list(_applied):
        if pid not in runners:
            del _applied[pid]

    return notes
