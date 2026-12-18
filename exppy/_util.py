"""Small helpers shared by the readers: XML access, times, paths."""
from __future__ import annotations

import math
import os
import re
from datetime import datetime, timedelta, timezone


# --------------------------------------------------------------------------- XML
def txt(node, tag: str, default: str = "") -> str:
    """Stripped text of child `tag` of `node` (default if absent or empty)."""
    if node is None:
        return default
    e = node.find(tag)
    if e is None or e.text is None:
        return default
    return e.text.strip()


def num(node, tag: str, default: float = 0.0) -> float:
    """Number of child `tag` (decimal comma accepted; NaN / Inf / unreadable = default)."""
    t = txt(node, tag, "")
    try:
        v = float(t.replace(",", "."))
    except ValueError:
        return default
    return v if math.isfinite(v) else default


def flag(node, tag: str, default: bool = True) -> bool:
    t = txt(node, tag, "")
    return default if not t else t.lower() in ("true", "1", "yes")


def file_nodes(node) -> list:
    """<File> children of the <Files> block of `node`."""
    if node is None:
        return []
    fs = node.find("Files")
    return [] if fs is None else fs.findall("File")


def argb_to_hex(v: str) -> str:
    """Colour: '#rrggbb' (v2/v3) or decimal ARGB integer (v1 / MATLAB)."""
    v = (v or "").strip()
    if v.startswith("#"):
        return v.lower()
    try:
        n = int(float(v))
    except ValueError:
        return "#808080"
    return "#{:02x}{:02x}{:02x}".format((n >> 16) & 255, (n >> 8) & 255, n & 255)


# --------------------------------------------------------------------------- times
def localize(dt: datetime) -> datetime:
    """Naive date -> local time zone of this computer (as SnooPy and SlipAnalysis do)."""
    return dt.astimezone() if dt.tzinfo is None else dt


def parse_time(s: str) -> datetime:
    """ISO 8601 (with or without offset, 'Z' accepted) or MATLAB datenum -> aware datetime."""
    s = (s or "").strip()
    try:
        return localize(datetime.fromisoformat(s.replace("Z", "+00:00")))
    except ValueError:
        pass
    v = float(s)                                   # MATLAB datenum (days since year 0)
    return localize(datetime.fromordinal(int(v)) + timedelta(days=v % 1) - timedelta(days=366))


def parse_utc_offset(s: str):
    """'+01:00', '-3', 'UTC+5:30', '2' -> hours (float); None if empty or unreadable."""
    s = (s or "").strip().upper().replace("UTC", "").replace("GMT", "").strip()
    if not s:
        return None
    sign = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("+-").strip()
    try:
        if ":" in s:
            h, m = s.split(":", 1)
            return sign * (int(h) + int(m) / 60)
        return sign * float(s)
    except ValueError:
        return None


def tz(hours: float) -> timezone:
    return timezone(timedelta(hours=float(hours)))


def corrected(t_orig: datetime, shift: float = 0.0, scale: float = 1.0, anchor: datetime | None = None,
              scale_gaps: bool = True, file_start: datetime | None = None) -> datetime:
    """Corrected time of an original instant of a source (SnooPy resynchronisation model):

        offset only : t = t_orig + shift
        drift       : t = a + shift + scale * (t_orig - a)
                      a = anchor (scale_gaps true) or the file start (scale_gaps false)
    """
    if scale == 1.0:
        return t_orig + timedelta(seconds=shift)
    a = (anchor or file_start or t_orig) if scale_gaps else (file_start or t_orig)
    return a + timedelta(seconds=shift + scale * (t_orig - a).total_seconds())


# --------------------------------------------------------------------------- paths
def files_dir(node, exp_dir: str) -> str:
    """Folder of the files of a block: <Files><FileDir>, relative to the .exp, absolute or UNC."""
    fs = node.find("Files") if node is not None else None
    d = txt(fs, "FileDir", "") if fs is not None else ""
    if not d:
        return exp_dir
    d = d.replace("\\", os.sep).replace("/", os.sep)
    return os.path.normpath(os.path.join(exp_dir, d))


def resolve_path(exp_dir: str, name: str, file_dir: str | None = None, search: bool = True) -> str:
    """Path of a file named in the .exp: in <FileDir>, then relative to the .exp, then the bare
    name next to the .exp, then (search=True) anywhere below the .exp folder, like loadEXP.m.
    Not found: the expected path in <FileDir>."""
    name = (name or "").replace("\\", os.sep).replace("/", os.sep)
    if not name:
        return ""
    if os.path.isabs(name) and os.path.isfile(name):
        return name
    for cand in ((os.path.join(file_dir, name) if file_dir else None),
                 os.path.join(exp_dir, name),
                 os.path.join(exp_dir, os.path.basename(name))):
        if cand and os.path.isfile(cand):
            return cand
    if search:
        base = os.path.basename(name)
        for root, _dirs, files in os.walk(exp_dir):
            if base in files:
                return os.path.join(root, base)
    return os.path.join(file_dir or exp_dir, name)


_DATE_SUFFIX = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:-\d+)?\.[^.]+)$", re.I)


def find_hypno_file(exp_dir: str, name: str, file_dir: str, animal: str) -> str:
    """Like resolve_path, then fallback: SlipAnalysis often renamed the .H files
    (<animal>_<date>.H in Hypno_<animal>/) without updating the .exp; look for a file
    that ends with the same date."""
    p = resolve_path(exp_dir, name, file_dir)
    if os.path.isfile(p):
        return p
    m = _DATE_SUFFIX.search(os.path.basename((name or "").replace("\\", "/")))
    if not m:
        return p
    suffix = m.group(1).lower()
    preferred = os.path.join(exp_dir, f"Hypno_{animal}") if animal else ""
    if preferred and os.path.isdir(preferred):
        for f in sorted(os.listdir(preferred)):
            if f.lower().endswith(suffix):
                return os.path.join(preferred, f)
    for root, _dirs, files in os.walk(exp_dir):
        for f in sorted(files):
            if f.lower().endswith(suffix):
                return os.path.join(root, f)
    return p
