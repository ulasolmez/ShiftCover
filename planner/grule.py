"""Reader for GroundStar rule grids (*.GRule, MFC archive of CPSField name/value pairs).

Each rule line is a list of fields: CString name, then a typed value
(3 = int32, 8 = UTF-16 string with byte length, 0x0b = bool, 5 = double, 0x13 = uint32).
Unknown types stop the reader for that line.
"""
from __future__ import annotations

import struct

MARK = b"\xff\xfe\xff"


def _cstring(b, i):
    """MFC CString after the ff fe ff marker: u8 length (0xff → u16, 0xffff → u32) in chars."""
    n = b[i]; i += 1
    if n == 0xFF:
        n = struct.unpack_from("<H", b, i)[0]; i += 2
        if n == 0xFFFF:
            n = struct.unpack_from("<I", b, i)[0]; i += 4
    s = b[i:i + 2 * n].decode("utf-16le", "replace")
    return s, i + 2 * n


def fields(b: bytes):
    """Yield (name, value) for every field in the file, in order."""
    i = 0
    L = len(b)
    while True:
        j = b.find(MARK, i)
        if j < 0 or j + 4 > L:
            return
        try:
            name, k = _cstring(b, j + 3)
        except Exception:
            i = j + 3
            continue
        if not name or not name.replace("_", "").replace(".", "").isalnum():
            i = j + 3
            continue
        if k + 2 > L:
            return
        t = struct.unpack_from("<H", b, k)[0]
        k += 2
        val = None
        ok = True
        try:
            if t == 3:
                val = struct.unpack_from("<i", b, k)[0]; k += 4
            elif t == 0x13:
                val = struct.unpack_from("<I", b, k)[0]; k += 4
            elif t == 2:
                val = struct.unpack_from("<h", b, k)[0]; k += 2
            elif t == 0x0B:
                val = struct.unpack_from("<h", b, k)[0] != 0; k += 2
            elif t == 5:
                val = struct.unpack_from("<d", b, k)[0]; k += 8
            elif t == 4:
                val = struct.unpack_from("<f", b, k)[0]; k += 4
            elif t == 8:
                n = struct.unpack_from("<I", b, k)[0]; k += 4
                val = b[k:k + n].decode("utf-16le", "replace").rstrip("\x00"); k += n
            else:
                ok = False
        except struct.error:
            return
        yield name, (val if ok else ("?type", t))
        i = k if ok else j + 3


def records(b: bytes, first="ruleDescription"):
    """Group fields into rule lines; a new line starts at ``first``."""
    out, cur = [], None
    for name, val in fields(b):
        if name == first:
            if cur:
                out.append(cur)
            cur = {}
        if cur is None:
            cur = {}
        if name not in cur:
            cur[name] = val
    if cur:
        out.append(cur)
    return out
