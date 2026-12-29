"""
Python Runner.

Executes Python files and captures the results.
"""

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from core.code_approval import is_pure_computation


# Environment variables that look like credentials. Athena loads .env
# into its own environment, so without this every script it runs -
# including code a model wrote, possibly steered by a web page - could
# read API keys and tokens and print or send them.
_SECRET_NAME = re.compile(
    r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|AUTH|COOKIE|SESSION|PRIVATE)",
    re.IGNORECASE,
)


def child_environment(environ=None) -> dict:
    """The environment for a script Athena runs, without anything that
    looks like a secret."""

    environ = os.environ if environ is None else environ
    return {k: v for k, v in environ.items() if not _SECRET_NAME.search(k)}


class PythonRunnerService:

    TIMEOUT = 30

    # Output kept per stream. A generated loop that prints forever used to
    # be captured in full - gigabytes in 30 seconds - and even ordinary
    # large output went straight into the next prompt.
    MAX_OUTPUT_BYTES = 200_000

    @staticmethod
    def _drain(stream, kept: list, total: list, limit: int):
        """Read a pipe to the end, keeping only the first `limit` bytes.

        The rest is read and thrown away rather than left in the pipe,
        where it would fill the buffer and stall the child process.
        """

        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            room = limit - total[0]
            if room > 0:
                kept.append(chunk[:room])
            total[0] += len(chunk)

    def run(self, path: str):

        try:

            file = Path(path)

            if not file.exists():

                return {
                    "success": False,
                    "error": "File does not exist."
                }

            if not file.is_file():

                return {
                    "success": False,
                    "error": "Path is not a file."
                }

            if file.suffix != ".py":

                return {
                    "success": False,
                    "error": "Not a Python file."
                }

            # UTF-8 both ways. On Windows a child printing "₹" crashed with
            # UnicodeEncodeError, and "25°C ✓" came back as "25Â°C âœ“".
            env = {**child_environment(), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}

            command = [sys.executable, str(file)]
            # A script that only computes imports nothing from beside
            # itself, so its folder is left off the import path: a
            # "statistics.py" put there would otherwise run in place of
            # the library, without ever being checked.
            if is_pure_computation(file.read_text(encoding="utf-8", errors="replace")):
                command.insert(1, "-P")

            process = subprocess.Popen(
                command,
                # No console to read from: input() fails at once instead of
                # waiting on Athena's terminal until the timeout.
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                # Relative paths in the script mean its own folder, not
                # Athena's project - a cleanup script run from here could
                # otherwise delete Athena's files.
                cwd=str(file.parent),
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

            streams = {}
            readers = []

            for name, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
                kept, total = [], [0]
                streams[name] = (kept, total)
                reader = threading.Thread(
                    target=self._drain,
                    args=(pipe, kept, total, self.MAX_OUTPUT_BYTES),
                    daemon=True,
                )
                reader.start()
                readers.append(reader)

            try:
                return_code = process.wait(timeout=self.TIMEOUT)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                for reader in readers:
                    reader.join(timeout=5)
                return {
                    "success": False,
                    "error": "Execution timed out."
                }

            for reader in readers:
                reader.join(timeout=5)

            def text(name):
                kept, total = streams[name]
                out = b"".join(kept).decode("utf-8", errors="replace")
                if total[0] > self.MAX_OUTPUT_BYTES:
                    out += f"\n[... output truncated: {total[0]:,} bytes in total]"
                return out

            return {
                "success": True,
                "data": {
                    "stdout": text("stdout"),
                    "stderr": text("stderr"),
                    "return_code": return_code
                }
            }

        except Exception as e:

            return {
                "success": False,
                "error": str(e)
            }
