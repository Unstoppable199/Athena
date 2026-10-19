"""
Hardware samples taken while the benchmark runs, about once a second.

    GPU    utilisation %, memory used (MB), power (W), temperature (C)
           from nvidia-smi, where there is an NVIDIA card
    CPU    total utilisation %          } Windows performance counters,
    disk   bytes read per second        } through typeperf
    RAM    available MB                 }

Both tools are started once and stream samples with their own
timestamps, which are kept rather than the time a line was read, so a
buffered pipe can't shift a sample into the wrong measurement. Every
sample is also written to a CSV for timeline charts. Anything missing on
this machine is simply left out.
"""

import csv
import subprocess
import sys
import threading
import time
from datetime import datetime

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_COUNTERS = {
    r"\Processor(_Total)\% Processor Time": "cpu_pct",
    r"\PhysicalDisk(_Total)\Disk Read Bytes/sec": "disk_read_bps",
    r"\Memory\Available MBytes": "ram_free_mb",
}

FIELDS = ("time", "gpu_pct", "vram_mb", "power_w", "gpu_temp_c",
          "cpu_pct", "disk_read_bps", "ram_free_mb")


def parse_typeperf(line: str):
    """(epoch seconds, {field: value}) from one typeperf CSV line, or None."""

    try:
        cells = next(csv.reader([line]))
        stamp = datetime.strptime(cells[0], "%m/%d/%Y %H:%M:%S.%f").timestamp()
    except (ValueError, IndexError, StopIteration):
        return None

    values = {}
    for name, cell in zip(_COUNTERS.values(), cells[1:]):
        try:
            values[name] = float(cell)
        except ValueError:
            pass
    return stamp, values


def parse_nvidia(line: str):
    """(epoch seconds, {field: value}) from one nvidia-smi CSV line, or None."""

    cells = [c.strip() for c in line.split(",")]
    if len(cells) < 5:
        return None
    try:
        stamp = datetime.strptime(cells[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
    except ValueError:
        return None

    values = {}
    for name, cell in zip(("gpu_pct", "vram_mb", "power_w", "gpu_temp_c"), cells[1:]):
        try:
            values[name] = float(cell)
        except ValueError:
            pass
    return stamp, values


def summarise(samples: list, start: float, end: float) -> dict:
    """Average and peak of each field between two times."""

    window = [values for stamp, values in samples if start <= stamp <= end]
    summary = {"samples": len(window)}

    for field in FIELDS[1:]:
        series = [v[field] for v in window if field in v]
        if series:
            summary[f"{field}_avg"] = round(sum(series) / len(series), 2)
            summary[f"{field}_max"] = round(max(series), 2)
            summary[f"{field}_min"] = round(min(series), 2)

    return summary


class Telemetry:
    """Samples in the background from start() until stop()."""

    def __init__(self, csv_path=None):
        self.csv_path = csv_path
        self.samples = []
        self._lock = threading.Lock()
        self._processes = []
        self._writer = None
        self._file = None

    def start(self):
        if self.csv_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.csv_path, "w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
            self._writer.writeheader()

        commands = [
            (["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu",
              "--format=csv,noheader,nounits", "-lms", "1000"], parse_nvidia),
        ]
        if sys.platform == "win32":
            commands.append((["typeperf", *_COUNTERS, "-si", "1"], parse_typeperf))

        for command, parse in commands:
            try:
                process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                           stderr=subprocess.DEVNULL, text=True,
                                           bufsize=1, creationflags=_NO_WINDOW)
            except OSError:
                continue
            self._processes.append(process)
            threading.Thread(target=self._read, args=(process, parse), daemon=True).start()

        return self

    def _read(self, process, parse):
        for line in process.stdout:
            parsed = parse(line.strip())
            if not parsed:
                continue
            with self._lock:
                self.samples.append(parsed)
                if self._writer:
                    stamp, values = parsed
                    self._writer.writerow({"time": round(stamp, 3), **values})
                    self._file.flush()

    def summary(self, start: float, end: float) -> dict:
        # The tools report about once a second; a short measurement may
        # end before its last sample arrives.
        time.sleep(1.2)
        with self._lock:
            return summarise(list(self.samples), start, end)

    def stop(self):
        for process in self._processes:
            if process.poll() is None:
                process.terminate()
        self._processes = []
        with self._lock:
            if self._file:
                self._file.close()
                self._file = self._writer = None
