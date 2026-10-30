"""
Encrypted storage for what Athena reads from the user's files.

Find remembers what each document or image says, so a later search
does not read everything again. That text is as sensitive as the files
themselves (fee receipts, IDs), so it is never written in the clear:
it is encrypted with Windows' Data Protection API (DPAPI), keyed to the
user's Windows login, with an extra secret that only Athena passes.

What that protects against: anyone who copies the file to another
machine or account, opens it in an editor, finds it in a backup or
reads the disk. What it cannot: another program already running as the
same Windows user that knows Athena's secret. Nothing short of a
separate password typed at each start could, and that would make the
cache pointless.

On other systems there is no DPAPI, so nothing is written at all and
the cache stays in memory.
"""

import ctypes
import sys
from pathlib import Path

MAGIC = b"ATHENA-ENC1\n"

# Passed with every call, so a program using DPAPI without it cannot
# decrypt the file even under the same Windows login.
_ENTROPY = b"Athena find cache - local only - v1"

_CRYPTPROTECT_UI_FORBIDDEN = 0x1


def available() -> bool:
    return sys.platform == "win32"


if available():
    from ctypes import wintypes

    class _Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    _crypt32 = ctypes.windll.crypt32
    _kernel32 = ctypes.windll.kernel32
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p

    def _blob(data: bytes):
        buffer = ctypes.create_string_buffer(data, len(data))
        return _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), buffer

    def _call(function, data: bytes) -> bytes:
        source, keep_source = _blob(data)
        entropy, keep_entropy = _blob(_ENTROPY)
        result = _Blob()
        ok = function(ctypes.byref(source), None, ctypes.byref(entropy), None, None,
                      _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(result))
        if not ok:
            raise OSError(ctypes.get_last_error() or "DPAPI call failed")
        try:
            return ctypes.string_at(result.pbData, result.cbData)
        finally:
            _kernel32.LocalFree(ctypes.cast(result.pbData, ctypes.c_void_p))

    def encrypt(data: bytes) -> bytes:
        return _call(lambda s, d, e, r, p, f, o: _crypt32.CryptProtectData(s, None, e, r, p, f, o), data)

    def decrypt(data: bytes) -> bytes:
        return _call(lambda s, d, e, r, p, f, o: _crypt32.CryptUnprotectData(s, None, e, r, p, f, o), data)

else:  # pragma: no cover - only Windows has DPAPI

    def encrypt(data: bytes) -> bytes:
        raise OSError("Encrypted storage needs Windows.")

    def decrypt(data: bytes) -> bytes:
        raise OSError("Encrypted storage needs Windows.")


def save(path: Path, data: bytes) -> bool:
    """Encrypt and write atomically. False (nothing written) when
    encryption is not available."""

    if not available():
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(MAGIC + encrypt(data))
    temporary.replace(path)
    return True


def load(path: Path):
    """The decrypted bytes, or None if there is no readable file. A
    file that cannot be decrypted (another account, damaged) is
    deleted rather than kept."""

    path = Path(path)
    if not available() or not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        if not raw.startswith(MAGIC):
            raise ValueError("not an Athena encrypted file")
        return decrypt(raw[len(MAGIC):])
    except (OSError, ValueError) as error:
        print(f"[SECURE] could not read {path.name}, starting fresh: {error}")
        try:
            path.unlink()
        except OSError:
            pass
        return None
