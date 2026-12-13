"""Real trace-driven critical-path and CoZ-style virtual-speedup analyzer.

ZERO synthetic multipliers, ZERO hardcoded toy DAGs, ZERO linear p95 summation.

Ingests real observed spans from:
  1. `epem` JSONL traces (`epem analyze --emit-jsonl` is the canonical Tier 1
     AV/IO trace pipeline; pass `--format epem` on pre-emitted JSONL, or pass
     `--prefer-epem` / `prefer_epem=True` to delegate raw `strace`/`procmon`
     files to `epem analyze --emit-jsonl` for filesystem/spawn AV subsets)
  2. `strace -f -T -tt` or `-ttt` logs (Tier 2 frozen best-effort full-syscall
     DAG parser, used by default for raw `strace` files so non-AV syscalls such
     as `read`/`write`/`clone`/`clone3`/`wait4` and cross-thread DAG edges are
     preserved; supports `<unfinished ...>` / `<... syscall resumed>` reassembly
     keyed by `(tid, syscall)`, `execve`/`execveat` argv attribution, and
     process-tree `parent_tid` tracking)
  3. Chrome Trace (`tracing-chrome`) JSON (`traceEvents` with `ph: "X"` or `"B"`/`"E"`)
  4. Windows Process Monitor (`procmon`) CSV exports (`--format procmon`,
     Tier 2 frozen best-effort parser used by default for raw Procmon CSV,
     including UTF-8 BOM and 12-hour AM/PM midnight normalization)

Computes:
  - Observed wall-clock makespan across all threads/processes
  - Per-thread and per-category active span durations (using an exclusive-time
    interval stack so nested child spans are properly accounted for)
  - Process-tree `execve` attribution (`threads[].cmdline`, `threads[].parent_tid`,
    and `makespan_boundary_chain`)
  - CoZ-style virtual-speedup sensitivity per category AND per `execve`'d
    subprocess subtree (`subprocesses[]`, speeding up the subprocess and all its
    descendant TIDs simultaneously to collapse pipe `read`/`wait4`/`pselect6`
    deadlocks)
"""

from __future__ import annotations

from collections import defaultdict, deque
import csv
from dataclasses import asdict, dataclass, field
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from perfgate import __version__

SCHEMA_VERSION = "1.0"

MODELING_CAVEATS: tuple[str, ...] = (
    "Virtual-speedup simulation propagates cross-thread happens-before edges for observed clone/clone3/fork/vfork and wait4/waitpid syscalls; subprocess-subtree CoZ counterfactuals additionally collapse overlapping pipe/poll/wait blocking spans during the subprocess lifetime.",
    "Nested spans on the same thread are decomposed into exclusive (self) time intervals so child spans are never double-counted or dropped.",
    "Measured makespan reflects observed trace spans only; uninstrumented CPU work between spans is preserved as fixed gaps. Raw strace/procmon uses the Tier 2 full-syscall DAG parser by default; use `epem analyze --emit-jsonl` (or `--prefer-epem`) for the Tier 1 canonical AV/IO trace pipeline.",
)

_SPAWN_SYSCALLS = frozenset({"clone", "clone3", "fork", "vfork"})
_JOIN_SYSCALLS = frozenset({"wait4", "waitpid", "waitid"})
_EXECVE_SYSCALLS = frozenset({"execve", "execveat"})
_BLOCKING_WAIT_SYSCALLS = frozenset(
    {
        "read",
        "pselect6",
        "poll",
        "ppoll",
        "epoll_wait",
        "epoll_pwait",
        "wait4",
        "waitpid",
        "waitid",
        "futex",
    }
)
_QUOTED_STR_RE = re.compile(r'"((?:\\.|[^"\\])*)"')


@dataclass(frozen=True)
class TraceSpan:
    name: str
    category: str
    pid: int
    tid: int
    start_ns: int
    end_ns: int
    sync_kind: str | None = None  # "spawn" | "join" | None
    sync_target_tid: int | None = None
    cmdline: str | None = None

    @property
    def duration_ns(self) -> int:
        return max(0, self.end_ns - self.start_ns)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["duration_ns"] = self.duration_ns
        return d


class _IdMapper:
    """Deterministically map arbitrary (possibly string) PID/TID values to integers."""

    def __init__(self) -> None:
        self._map: dict[str, int] = {}
        self._next = 1

    def to_int(self, val: Any, default: int = 0) -> int:
        if val is None or val == "":
            return default
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        s = str(val).strip()
        try:
            return int(s)
        except ValueError:
            if s not in self._map:
                self._map[s] = self._next
                self._next += 1
            return self._map[s]


def _parse_strace_timestamp_ns(
    ts_str: str,
    day_offset_ns: int,
    prev_tod_ns: int | None,
) -> tuple[int, int, int | None]:
    """Parse either `-tt` (`HH:MM:SS.uuuuuu`) or `-ttt` (`EPOCH.uuuuuu`) timestamp to ns."""
    if ":" in ts_str:
        if "." in ts_str:
            hms, frac = ts_str.split(".", 1)
        else:
            hms, frac = ts_str, "0"
        hh, mm, ss = (int(p) for p in hms.split(":"))
        nsec = int(frac[:9].ljust(9, "0"))
        tod_ns = (hh * 3600 + mm * 60 + ss) * 1_000_000_000 + nsec
        if prev_tod_ns is not None and tod_ns + 60_000_000_000 < prev_tod_ns:
            day_offset_ns += 86_400 * 1_000_000_000
        prev_tod_ns = tod_ns
        return day_offset_ns + tod_ns, day_offset_ns, prev_tod_ns
    sec_s, frac_s = ts_str.split(".", 1)
    ns = int(sec_s) * 1_000_000_000 + int(frac_s[:9].ljust(9, "0"))
    return ns, day_offset_ns, prev_tod_ns


def _normalize_procmon_tod(tod_raw: str) -> str:
    """Normalize 12-hour Procmon `Time of Day` (`12:00:01.123 AM/PM`) to 24-hour `HH:MM:SS.fffffff`
    BEFORE midnight-wrap tracking so `12:xx:xx AM` becomes `00:xx:xx` and `12:xx:xx PM` stays `12:xx:xx`.
    """
    parts = tod_raw.strip().split()
    hms_part = parts[0]
    if len(parts) > 1 and parts[1].upper() in ("AM", "PM"):
        ampm = parts[1].upper()
        if "." in hms_part:
            hms, frac = hms_part.split(".", 1)
        else:
            hms, frac = hms_part, "0"
        hh, mm, ss = (int(p) for p in hms.split(":"))
        if ampm == "AM":
            if hh == 12:
                hh = 0
        else:  # PM
            if hh < 12:
                hh += 12
        return f"{hh:02d}:{mm:02d}:{ss:02d}.{frac}"
    return hms_part


_TS_PAT = r"(?:\d{2}:\d{2}:\d{2}\.\d+|\d+\.\d+)"
_PID_PAT = r"(?:\[pid\s+(\d+)\]|(\d+))?"

_STRACE_COMPLETE_RE = re.compile(
    rf"^{_PID_PAT}\s*({_TS_PAT})\s+([A-Za-z0-9_]+)\((.*?)\)\s*=\s*([^\s<]+).*?<([0-9.]+)>\s*$"
)
_STRACE_UNFINISHED_RE = re.compile(
    rf"^{_PID_PAT}\s*({_TS_PAT})\s+([A-Za-z0-9_]+)\((.*)<unfinished\s*\.\.\.>\s*$"
)
_STRACE_RESUMED_RE = re.compile(
    rf"^{_PID_PAT}\s*({_TS_PAT})\s+<\.\.\.\s*([A-Za-z0-9_]+)\s+resumed>.*?=\s*([^\s<]+).*?<([0-9.]+)>\s*$"
)


def _extract_sync_edge(syscall: str, ret_token: str, tid: int) -> tuple[str | None, int | None]:
    if syscall not in _SPAWN_SYSCALLS and syscall not in _JOIN_SYSCALLS:
        return None, None
    try:
        ret_tid = int(ret_token)
    except ValueError:
        return None, None
    if ret_tid <= 0 or ret_tid == tid:
        return None, None
    if syscall in _SPAWN_SYSCALLS:
        return "spawn", ret_tid
    return "join", ret_tid


def _extract_execve_cmdline(args_str: str) -> str | None:
    """Extract argv command line from an `execve`/`execveat` strace argument string (<=160 chars)."""
    if not args_str:
        return None
    lb = args_str.find("[")
    if lb != -1:
        rb = args_str.find("]", lb + 1)
        argv_part = args_str[lb + 1 : rb] if rb != -1 else args_str[lb + 1 :]
        toks = _QUOTED_STR_RE.findall(argv_part)
        if toks:
            return " ".join(toks)[:160]
    toks = _QUOTED_STR_RE.findall(args_str)
    if toks:
        return toks[0][:160]
    return None


def parse_strace_lines(lines: list[str]) -> tuple[list[TraceSpan], int]:
    """Parse `strace -f -T -tt` / `-ttt` lines with `<unfinished ...>` / `resumed` reassembly."""
    spans: list[TraceSpan] = []
    skipped = 0
    day_offset_ns = 0
    prev_tod_ns: int | None = None
    pending: dict[tuple[int, str], tuple[int, str]] = {}

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        try:
            m = _STRACE_COMPLETE_RE.match(s)
            if m:
                tid = int(m.group(1) or m.group(2) or "0")
                start_ns, day_offset_ns, prev_tod_ns = _parse_strace_timestamp_ns(
                    m.group(3), day_offset_ns, prev_tod_ns
                )
                syscall = m.group(4)
                args_str = m.group(5)
                ret_tok = m.group(6)
                dur_ns = max(0, int(round(float(m.group(7)) * 1_000_000_000)))
                sync_kind, sync_target = _extract_sync_edge(syscall, ret_tok, tid)
                cmdline = (
                    _extract_execve_cmdline(args_str)
                    if syscall in _EXECVE_SYSCALLS and ret_tok == "0"
                    else None
                )
                spans.append(
                    TraceSpan(
                        name=syscall,
                        category=f"syscall:{syscall}",
                        pid=tid,
                        tid=tid,
                        start_ns=start_ns,
                        end_ns=start_ns + dur_ns,
                        sync_kind=sync_kind,
                        sync_target_tid=sync_target,
                        cmdline=cmdline,
                    )
                )
                continue

            um = _STRACE_UNFINISHED_RE.match(s)
            if um:
                tid = int(um.group(1) or um.group(2) or "0")
                start_ns, day_offset_ns, prev_tod_ns = _parse_strace_timestamp_ns(
                    um.group(3), day_offset_ns, prev_tod_ns
                )
                syscall = um.group(4)
                pending[(tid, syscall)] = (start_ns, um.group(5))
                continue

            rm = _STRACE_RESUMED_RE.match(s)
            if rm:
                tid = int(rm.group(1) or rm.group(2) or "0")
                resumed_ns, day_offset_ns, prev_tod_ns = _parse_strace_timestamp_ns(
                    rm.group(3), day_offset_ns, prev_tod_ns
                )
                syscall = rm.group(4)
                ret_tok = rm.group(5)
                dur_ns = max(0, int(round(float(rm.group(6)) * 1_000_000_000)))
                pend_entry = pending.pop((tid, syscall), None)
                if pend_entry is not None:
                    start_ns, args_prefix = pend_entry
                else:
                    start_ns, args_prefix = max(0, resumed_ns - dur_ns), ""
                end_ns = max(start_ns + dur_ns, resumed_ns)
                sync_kind, sync_target = _extract_sync_edge(syscall, ret_tok, tid)
                cmdline = (
                    _extract_execve_cmdline(args_prefix)
                    if syscall in _EXECVE_SYSCALLS and ret_tok == "0"
                    else None
                )
                spans.append(
                    TraceSpan(
                        name=syscall,
                        category=f"syscall:{syscall}",
                        pid=tid,
                        tid=tid,
                        start_ns=start_ns,
                        end_ns=end_ns,
                        sync_kind=sync_kind,
                        sync_target_tid=sync_target,
                        cmdline=cmdline,
                    )
                )
                continue
        except (ValueError, IndexError):
            skipped += 1
            continue

    return spans, skipped


def parse_procmon_lines(lines: list[str]) -> tuple[list[TraceSpan], int]:
    """Parse Windows Process Monitor (Procmon) CSV export into `TraceSpan` records.

    Strips UTF-8 BOM (`\\ufeff`) from headers and normalizes 12-hour AM/PM
    timestamps (`12:xx:xx AM` -> `00:xx:xx`, `12:xx:xx PM` -> `12:xx:xx`)
    before midnight-wrap tracking.
    """
    spans: list[TraceSpan] = []
    skipped = 0
    if not lines:
        return spans, 0
    cleaned_lines = list(lines)
    cleaned_lines[0] = cleaned_lines[0].lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO("\n".join(cleaned_lines)))
    if not reader.fieldnames:
        return spans, 0
    reader.fieldnames = [fn.lstrip("\ufeff").strip() if fn else fn for fn in reader.fieldnames]

    pid_map = _IdMapper()
    tid_map = _IdMapper()
    day_offset_ns = 0
    prev_tod_ns: int | None = None

    for row in reader:
        try:
            op = (row.get("Operation") or "").strip()
            if not op:
                skipped += 1
                continue
            dur_raw = (row.get("Duration") or "0").strip()
            dur_s = float(dur_raw) if dur_raw else 0.0
            dur_ns = max(0, int(round(dur_s * 1_000_000_000)))

            rel_raw = (row.get("Relative Time") or "").strip()
            tod_raw = (row.get("Time of Day") or "").strip()
            if rel_raw:
                if ":" in rel_raw:
                    start_ns, day_offset_ns, prev_tod_ns = _parse_strace_timestamp_ns(
                        rel_raw.split()[0], day_offset_ns, prev_tod_ns
                    )
                else:
                    start_ns = int(round(float(rel_raw) * 1_000_000_000))
            elif tod_raw:
                norm_hms = _normalize_procmon_tod(tod_raw)
                start_ns, day_offset_ns, prev_tod_ns = _parse_strace_timestamp_ns(
                    norm_hms, day_offset_ns, prev_tod_ns
                )
            else:
                skipped += 1
                continue

            pid = pid_map.to_int(row.get("PID"), 0)
            tid = tid_map.to_int(row.get("TID") or row.get("PID"), pid)
            spans.append(
                TraceSpan(
                    name=op,
                    category=f"procmon:{op}",
                    pid=pid,
                    tid=tid,
                    start_ns=start_ns,
                    end_ns=start_ns + dur_ns,
                )
            )
        except (ValueError, KeyError, IndexError):
            skipped += 1
            continue

    return spans, skipped


def parse_chrome_trace(data: Any) -> tuple[list[TraceSpan], int]:
    """Parse Chrome Trace (`tracing-chrome`) JSON array or `{"traceEvents": [...]}`."""
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    if not isinstance(events, list):
        raise ValueError("Chrome trace JSON must be a list or an object with `traceEvents`")

    spans: list[TraceSpan] = []
    skipped = 0
    pid_map = _IdMapper()
    tid_map = _IdMapper()
    open_stacks: dict[tuple[int, int, str], list[tuple[int, str]]] = defaultdict(list)

    for ev in events:
        if not isinstance(ev, dict):
            skipped += 1
            continue
        try:
            ph = str(ev.get("ph", ""))
            name = str(ev.get("name", "unknown"))
            cat = str(ev.get("cat") or name)
            pid = pid_map.to_int(ev.get("pid"), 0)
            tid = tid_map.to_int(ev.get("tid"), pid)
            ts_us = ev.get("ts")
            if ts_us is None:
                continue
            start_ns = int(round(float(ts_us) * 1_000))

            if ph == "X":
                dur_us = float(ev.get("dur", 0.0) or 0.0)
                dur_ns = max(0, int(round(dur_us * 1_000)))
                spans.append(
                    TraceSpan(
                        name=name,
                        category=cat,
                        pid=pid,
                        tid=tid,
                        start_ns=start_ns,
                        end_ns=start_ns + dur_ns,
                    )
                )
            elif ph == "B":
                open_stacks[(pid, tid, name)].append((start_ns, cat))
            elif ph == "E":
                stack = open_stacks.get((pid, tid, name))
                if stack:
                    b_start, b_cat = stack.pop()
                    if start_ns >= b_start:
                        spans.append(
                            TraceSpan(
                                name=name,
                                category=b_cat,
                                pid=pid,
                                tid=tid,
                                start_ns=b_start,
                                end_ns=start_ns,
                            )
                        )
        except (ValueError, TypeError):
            skipped += 1
            continue
    return spans, skipped


def parse_jsonl_trace(lines: list[str]) -> tuple[list[TraceSpan], int]:
    """Parse `epem analyze --emit-jsonl` or generic span JSONL (`start_ns`/`end_ns`)."""
    spans: list[TraceSpan] = []
    skipped = 0
    pid_map = _IdMapper()
    tid_map = _IdMapper()

    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if not isinstance(obj, dict):
            skipped += 1
            continue

        try:
            if "start_ns" in obj and "end_ns" in obj:
                start_ns = int(obj["start_ns"])
                end_ns = max(start_ns, int(obj["end_ns"]))
                pid = pid_map.to_int(obj.get("pid", obj.get("tid")), 0)
                tid = tid_map.to_int(obj.get("tid"), pid)
                name = str(obj.get("name") or obj.get("event") or "span")
                cat = str(obj.get("category") or obj.get("subsystem") or name)
                spans.append(TraceSpan(name=name, category=cat, pid=pid, tid=tid, start_ns=start_ns, end_ns=end_ns))
                continue

            if "t_ms" in obj:
                t_ms = float(obj["t_ms"])
                dur_ms = float(obj.get("duration_ms", 0.0) or 0.0)
                if dur_ms <= 0.0:
                    dur_ms = float(obj.get("injected_ms", 0.0) or 0.0)
                start_ns = int(round(t_ms * 1_000_000))
                dur_ns = max(0, int(round(dur_ms * 1_000_000)))
                tid = tid_map.to_int(obj.get("tid"), 0)
                pid = pid_map.to_int(obj.get("pid"), tid)
                event = str(obj.get("event", "syscall"))
                subsystem = str(obj.get("subsystem") or event)
                spans.append(
                    TraceSpan(
                        name=event,
                        category=subsystem,
                        pid=pid,
                        tid=tid,
                        start_ns=start_ns,
                        end_ns=start_ns + dur_ns,
                    )
                )
        except (ValueError, TypeError):
            skipped += 1
            continue
    return spans, skipped


def _try_parse_via_epem(path: Path) -> tuple[tuple[list[TraceSpan], int] | None, str | None]:
    """Delegate raw `strace`/`procmon` parsing to canonical `epem analyze --emit-jsonl` when requested.

    Returns `(result, fallback_reason)` where `result` is `(spans, skipped)` on success, or
    `(None, reason)` when falling back to the built-in Python parser.
    """
    epem_bin = shutil.which("epem")
    if not epem_bin:
        return None, "epem binary not found on PATH; fell back to python_fallback"
    with tempfile.TemporaryDirectory(prefix="perfgate-epem-") as td:
        out_jsonl = Path(td) / "trace.jsonl"
        try:
            proc = subprocess.run(
                [epem_bin, "analyze", str(path), "--emit-jsonl", str(out_jsonl)],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, f"epem analyze execution failed ({exc}); fell back to python_fallback"
        if proc.returncode != 0 or not out_jsonl.is_file():
            return None, f"epem analyze exited with code {proc.returncode}; fell back to python_fallback"
        try:
            jsonl_text = out_jsonl.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None, "epem analyze output unreadable; fell back to python_fallback"
        spans, skipped = parse_jsonl_trace(jsonl_text.splitlines())
        if not spans:
            return None, "epem analyze produced no spans; fell back to python_fallback"
        return (spans, skipped), None


def _parse_trace_file_with_meta(
    trace_path: str | Path,
    fmt: str = "auto",
    *,
    prefer_epem: bool = False,
) -> tuple[str, list[TraceSpan], int, str, str | None]:
    path = Path(trace_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Trace file not found: {trace_path}")
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    stripped = text.lstrip()
    norm_fmt = "epem_jsonl" if fmt == "epem" else fmt

    lines = stripped.splitlines()
    first_line = lines[0].strip() if lines else ""

    if norm_fmt == "procmon":
        fallback_reason: str | None = None
        if prefer_epem:
            epem_res, fallback_reason = _try_parse_via_epem(path)
            if epem_res is not None:
                return "procmon", epem_res[0], epem_res[1], "epem_canonical", None
        spans, skipped = parse_procmon_lines(text.splitlines())
        return "procmon", spans, skipped, "python_fallback", fallback_reason

    if norm_fmt == "auto" and "Operation" in first_line and "Duration" in first_line and "," in first_line:
        fallback_reason = None
        if prefer_epem:
            epem_res, fallback_reason = _try_parse_via_epem(path)
            if epem_res is not None:
                return "procmon", epem_res[0], epem_res[1], "epem_canonical", None
        spans, skipped = parse_procmon_lines(text.splitlines())
        if spans:
            return "procmon", spans, skipped, "python_fallback", fallback_reason

    if norm_fmt == "epem_jsonl":
        spans, skipped = parse_jsonl_trace(text.splitlines())
        return "epem_jsonl", spans, skipped, "epem_canonical", None

    if norm_fmt == "auto" and first_line.startswith("{"):
        try:
            first_obj = json.loads(first_line)
            if isinstance(first_obj, dict) and ("t_ms" in first_obj or ("start_ns" in first_obj and "end_ns" in first_obj)):
                spans, skipped = parse_jsonl_trace(text.splitlines())
                return "epem_jsonl", spans, skipped, "epem_canonical", None
        except json.JSONDecodeError:
            pass

    if norm_fmt == "chrome_trace" or (norm_fmt == "auto" and stripped.startswith(("[", "{"))):
        try:
            data = json.loads(text)
            if isinstance(data, list) or (isinstance(data, dict) and "traceEvents" in data):
                spans, skipped = parse_chrome_trace(data)
                return "chrome_trace", spans, skipped, "python_fallback", None
        except json.JSONDecodeError:
            if norm_fmt == "chrome_trace":
                raise

    if norm_fmt == "auto" and stripped.startswith("{"):
        spans, skipped = parse_jsonl_trace(text.splitlines())
        if spans:
            return "epem_jsonl", spans, skipped, "epem_canonical", None

    if norm_fmt in ("strace", "auto"):
        fallback_reason = None
        if prefer_epem:
            epem_res, fallback_reason = _try_parse_via_epem(path)
            if epem_res is not None:
                return "strace", epem_res[0], epem_res[1], "epem_canonical", None
        spans, skipped = parse_strace_lines(text.splitlines())
        return "strace", spans, skipped, "python_fallback", fallback_reason

    raise ValueError(f"Unsupported trace format: {fmt}")


def parse_trace_file(
    trace_path: str | Path,
    fmt: str = "auto",
    *,
    prefer_epem: bool = False,
) -> tuple[str, list[TraceSpan], int, str]:
    """Load spans from a trace file.

    - Pre-emitted `epem` JSONL (`fmt="epem"` or auto-detected) records
      `parser_backend = "epem_canonical"` directly.
    - Raw `strace`/`procmon` defaults to the built-in full-syscall DAG parser
      (`parser_backend = "python_fallback"`) so non-AV syscalls (`read`, `write`,
      `clone`/`clone3`, `wait4`) and cross-thread DAG edges are preserved.
    - When `prefer_epem=True`, raw `strace`/`procmon` delegates to
      `epem analyze --emit-jsonl` (`parser_backend = "epem_canonical"`) when
      `epem` is on `PATH`, falling back cleanly to `"python_fallback"` if `epem`
      is absent or exits non-zero.
    """
    detected_fmt, spans, skipped, parser_backend, _ = _parse_trace_file_with_meta(
        trace_path, fmt=fmt, prefer_epem=prefer_epem
    )
    return detected_fmt, spans, skipped, parser_backend


def load_trace(trace_path: str | Path, fmt: str = "auto") -> tuple[str, list[TraceSpan], int]:
    """Load spans from a trace file (backwards-compatible 3-tuple wrapper around `parse_trace_file`)."""
    detected_fmt, spans, skipped, _ = parse_trace_file(trace_path, fmt=fmt)
    return detected_fmt, spans, skipped


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _interval_overlap_ns(intervals: list[tuple[int, int]], win_start: int, win_end: int) -> int:
    total = 0
    for s, e in intervals:
        if e <= win_start:
            continue
        if s >= win_end:
            break
        ov = min(e, win_end) - max(s, win_start)
        if ov > 0:
            total += ov
    return total


def _compute_thread_exclusive_times(sorted_spans: list[TraceSpan]) -> tuple[int, dict[str, int]]:
    """Decompose a thread's sorted spans into exclusive (self) time per category via an interval stack."""
    if not sorted_spans:
        return 0, {}

    coords: set[int] = set()
    for sp in sorted_spans:
        coords.add(sp.start_ns)
        coords.add(sp.end_ns)
    pts = sorted(coords)

    exclusive: dict[str, int] = defaultdict(int)
    active: list[TraceSpan] = []
    span_idx = 0
    n_spans = len(sorted_spans)

    for i in range(len(pts) - 1):
        t_cur = pts[i]
        t_nxt = pts[i + 1]
        if t_nxt <= t_cur:
            continue
        if active:
            active = [sp for sp in active if sp.end_ns > t_cur]
        while span_idx < n_spans and sorted_spans[span_idx].start_ns <= t_cur:
            sp = sorted_spans[span_idx]
            if sp.end_ns > t_cur:
                active.append(sp)
            span_idx += 1
        if active:
            owner = max(active, key=lambda s: (s.start_ns, -s.end_ns))
            exclusive[owner.category] += t_nxt - t_cur

    t_finish = max(sp.end_ns for sp in sorted_spans)
    return t_finish, dict(exclusive)


@dataclass
class _DagNode:
    node_id: int
    tid: int
    orig_start: int
    orig_end: int
    excl_map: dict[str, int]
    is_join_wait: bool = False
    wait_intervals: list[tuple[int, int]] = field(default_factory=list)


class _SyncDagModel:
    """Topological DAG model of per-thread segments + cross-thread clone/wait4 happens-before edges."""

    def __init__(
        self,
        nodes: list[_DagNode],
        preds: list[list[tuple[int, int]]],  # node_id -> [(pred_id, fixed_gap_ns)]
        topo_order: list[int],
        edge_count: int,
    ) -> None:
        self.nodes = nodes
        self.preds = preds
        self.topo_order = topo_order
        self.edge_count = edge_count


def _build_sync_dag(sorted_by_tid: dict[int, list[TraceSpan]]) -> _SyncDagModel | None:
    """Build a cross-thread DAG when observed `spawn` (`clone`/`fork`) or `join` (`wait4`) edges exist."""
    known_tids = set(sorted_by_tid.keys())
    has_cross_edge = False
    for tid, t_spans in sorted_by_tid.items():
        for sp in t_spans:
            if sp.sync_kind in ("spawn", "join") and sp.sync_target_tid in known_tids and sp.sync_target_tid != tid:
                has_cross_edge = True
                break
        if has_cross_edge:
            break
    if not has_cross_edge:
        return None

    nodes: list[_DagNode] = []
    preds: list[list[tuple[int, int]]] = []
    succs: list[list[int]] = []
    first_node_of_tid: dict[int, int] = {}
    last_node_of_tid: dict[int, int] = {}
    spawn_edges: list[tuple[int, int]] = []  # (spawn_node_id, child_tid)
    join_edges: list[tuple[int, int]] = []  # (join_node_id, child_tid)

    def _add_node(
        tid: int,
        seg_spans: list[TraceSpan],
        is_join_wait: bool = False,
    ) -> int:
        nid = len(nodes)
        orig_start = min(s.start_ns for s in seg_spans)
        if is_join_wait:
            orig_end = max(s.end_ns for s in seg_spans)
            excl_map: dict[str, int] = {}
            wait_iv: list[tuple[int, int]] = []
        else:
            orig_end, excl_map = _compute_thread_exclusive_times(seg_spans)
            wait_iv = _merge_intervals(
                [
                    (s.start_ns, s.end_ns)
                    for s in seg_spans
                    if s.name in _BLOCKING_WAIT_SYSCALLS and s.end_ns > s.start_ns
                ]
            )
        nodes.append(
            _DagNode(
                node_id=nid,
                tid=tid,
                orig_start=orig_start,
                orig_end=orig_end,
                excl_map=excl_map,
                is_join_wait=is_join_wait,
                wait_intervals=wait_iv,
            )
        )
        preds.append([])
        succs.append([])
        return nid

    for tid, t_spans in sorted(sorted_by_tid.items()):
        cur_buf: list[TraceSpan] = []
        prev_nid: int | None = None

        def _flush_buf() -> None:
            nonlocal cur_buf, prev_nid
            if not cur_buf:
                return
            nid = _add_node(tid, cur_buf, is_join_wait=False)
            if tid not in first_node_of_tid:
                first_node_of_tid[tid] = nid
            if prev_nid is not None:
                gap = max(0, nodes[nid].orig_start - nodes[prev_nid].orig_end)
                preds[nid].append((prev_nid, gap))
                succs[prev_nid].append(nid)
            prev_nid = nid
            cur_buf = []

        for sp in t_spans:
            if sp.sync_kind == "spawn" and sp.sync_target_tid in known_tids and sp.sync_target_tid != tid:
                cur_buf.append(sp)
                _flush_buf()
                assert prev_nid is not None
                spawn_edges.append((prev_nid, sp.sync_target_tid))
            elif sp.sync_kind == "join" and sp.sync_target_tid in known_tids and sp.sync_target_tid != tid:
                _flush_buf()
                jnid = _add_node(tid, [sp], is_join_wait=True)
                if tid not in first_node_of_tid:
                    first_node_of_tid[tid] = jnid
                if prev_nid is not None:
                    gap = max(0, nodes[jnid].orig_start - nodes[prev_nid].orig_end)
                    preds[jnid].append((prev_nid, gap))
                    succs[prev_nid].append(jnid)
                prev_nid = jnid
                join_edges.append((jnid, sp.sync_target_tid))
            else:
                cur_buf.append(sp)

        _flush_buf()
        if prev_nid is not None:
            last_node_of_tid[tid] = prev_nid

    cross_edges = 0
    for spawn_nid, child_tid in spawn_edges:
        child_first = first_node_of_tid.get(child_tid)
        if child_first is not None:
            gap = max(0, nodes[child_first].orig_start - nodes[spawn_nid].orig_end)
            preds[child_first].append((spawn_nid, gap))
            succs[spawn_nid].append(child_first)
            cross_edges += 1

    for join_nid, child_tid in join_edges:
        child_last = last_node_of_tid.get(child_tid)
        if child_last is not None:
            gap = max(0, nodes[join_nid].orig_end - nodes[child_last].orig_end)
            preds[join_nid].append((child_last, gap))
            succs[child_last].append(join_nid)
            cross_edges += 1

    # Kahn's topological sort
    indeg = [len(p) for p in preds]
    q: deque[int] = deque(i for i, d in enumerate(indeg) if d == 0)
    topo: list[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(topo) != len(nodes):
        # Cycle detected in noisy trace timestamps; gracefully fall back to independent threads
        return None
    return _SyncDagModel(nodes=nodes, preds=preds, topo_order=topo, edge_count=cross_edges)


def _simulate_virtual_speedup_precomputed(
    thread_models: list[tuple[int, dict[str, int]]],
    target_category: str,
    speedup_fraction: float,
    t0: int,
    sync_dag: _SyncDagModel | None = None,
) -> int:
    """Compute simulated end-to-end makespan (ns) from precomputed per-thread or DAG models."""
    if sync_dag is not None:
        end_times: dict[int, int] = {}
        max_end = t0
        for nid in sync_dag.topo_order:
            node = sync_dag.nodes[nid]
            if node.is_join_wait:
                # A join-wait finishes as soon as all predecessors (including the joined child) finish
                if sync_dag.preds[nid]:
                    new_end = max(end_times[p] + gap for p, gap in sync_dag.preds[nid])
                else:
                    new_end = node.orig_end
            else:
                if sync_dag.preds[nid]:
                    new_start = max(end_times[p] + gap for p, gap in sync_dag.preds[nid])
                else:
                    new_start = node.orig_start
                orig_dur = max(0, node.orig_end - node.orig_start)
                excl_ns = node.excl_map.get(target_category, 0)
                saved = int(round(excl_ns * speedup_fraction))
                new_end = new_start + max(0, orig_dur - saved)
            end_times[nid] = new_end
            if new_end > max_end:
                max_end = new_end
        return max(0, max_end - t0)

    max_end = t0
    for t_finish, excl_map in thread_models:
        excl_ns = excl_map.get(target_category, 0)
        saved = int(round(excl_ns * speedup_fraction))
        new_end = t_finish - saved
        if new_end > max_end:
            max_end = new_end
    return max(0, max_end - t0)


def _simulate_subprocess_speedup(
    thread_finish_by_tid: dict[int, int],
    thread_wait_intervals: dict[int, list[tuple[int, int]]],
    subtree_tids: set[int],
    sub_start: int,
    sub_end: int,
    speedup_fraction: float,
    t0: int,
    sync_dag: _SyncDagModel | None = None,
) -> int:
    """Virtually speed up an entire subprocess subtree simultaneously, collapsing pipe/wait deadlocks."""
    sub_wall_ns = max(0, sub_end - sub_start)
    max_sub_save = int(round(sub_wall_ns * speedup_fraction))

    if sync_dag is not None:
        end_times: dict[int, int] = {}
        max_end = t0
        for nid in sync_dag.topo_order:
            node = sync_dag.nodes[nid]
            in_sub = node.tid in subtree_tids
            if node.is_join_wait:
                if sync_dag.preds[nid]:
                    new_end = max(
                        end_times[p] + (int(round(gap * (1.0 - speedup_fraction))) if (in_sub and sync_dag.nodes[p].tid in subtree_tids) else gap)
                        for p, gap in sync_dag.preds[nid]
                    )
                else:
                    new_end = node.orig_end
            elif in_sub:
                if sync_dag.preds[nid]:
                    new_start = max(
                        end_times[p] + (int(round(gap * (1.0 - speedup_fraction))) if sync_dag.nodes[p].tid in subtree_tids else gap)
                        for p, gap in sync_dag.preds[nid]
                    )
                else:
                    new_start = node.orig_start
                orig_dur = max(0, node.orig_end - node.orig_start)
                saved = int(round(orig_dur * speedup_fraction))
                new_end = new_start + max(0, orig_dur - saved)
            else:
                if sync_dag.preds[nid]:
                    new_start = max(end_times[p] + gap for p, gap in sync_dag.preds[nid])
                else:
                    new_start = node.orig_start
                orig_dur = max(0, node.orig_end - node.orig_start)
                ov_ns = _interval_overlap_ns(node.wait_intervals, sub_start, sub_end)
                saved = min(int(round(ov_ns * speedup_fraction)), max_sub_save)
                new_end = new_start + max(0, orig_dur - saved)
            end_times[nid] = new_end
            if new_end > max_end:
                max_end = new_end
        return max(0, max_end - t0)

    max_end = t0
    for tid, t_finish in thread_finish_by_tid.items():
        if tid in subtree_tids:
            saved = min(int(round(max(0, t_finish - sub_start) * speedup_fraction)), max_sub_save)
        else:
            ov_ns = _interval_overlap_ns(thread_wait_intervals.get(tid, []), sub_start, sub_end)
            saved = min(int(round(ov_ns * speedup_fraction)), max_sub_save)
        new_end = t_finish - saved
        if new_end > max_end:
            max_end = new_end
    return max(0, max_end - t0)


def analyze_spans(
    spans: list[TraceSpan],
    *,
    trace_format: str = "unknown",
    source: str = "<memory>",
    speedup_grid: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 1.00),
    skipped_malformed_lines: int = 0,
    parser_backend: str = "python_fallback",
    epem_fallback_reason: str | None = None,
) -> dict[str, Any]:
    """Analyze observed spans for makespan, concurrency, process-tree attribution, and CoZ sensitivity."""
    if not spans:
        empty_res: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "tool": "perfgate-critical-path",
            "version": __version__,
            "trace_format": trace_format,
            "parser_backend": parser_backend,
            "source": source,
            "skipped_malformed_lines": skipped_malformed_lines,
            "cross_thread_sync_edges": 0,
            "modeling_caveats": list(MODELING_CAVEATS),
            "span_count": 0,
            "thread_count": 0,
            "makespan_ns": 0,
            "makespan_ms": 0.0,
            "makespan_boundary_chain": [],
            "subprocesses": [],
            "categories": [],
        }
        if epem_fallback_reason is not None:
            empty_res["epem_fallback_reason"] = epem_fallback_reason
        return empty_res

    t0 = min(s.start_ns for s in spans)
    t_end = max(s.end_ns for s in spans)
    makespan_ns = max(0, t_end - t0)

    spans_by_tid: dict[int, list[TraceSpan]] = defaultdict(list)
    cat_total_ns: dict[str, int] = defaultdict(int)
    cat_counts: dict[str, int] = defaultdict(int)
    cat_tids: dict[str, set[int]] = defaultdict(set)
    tid_cmdline: dict[int, str] = {}
    parent_of: dict[int, int] = {}
    children_of: dict[int, set[int]] = defaultdict(set)

    for sp in spans:
        spans_by_tid[sp.tid].append(sp)
        cat_total_ns[sp.category] += sp.duration_ns
        cat_counts[sp.category] += 1
        cat_tids[sp.category].add(sp.tid)
        if sp.cmdline:
            tid_cmdline[sp.tid] = sp.cmdline
        if sp.sync_kind == "spawn" and sp.sync_target_tid is not None and sp.sync_target_tid != sp.tid:
            parent_of.setdefault(sp.sync_target_tid, sp.tid)
            children_of[sp.tid].add(sp.sync_target_tid)

    sorted_by_tid: dict[int, list[TraceSpan]] = {}
    thread_models: list[tuple[int, dict[str, int]]] = []
    thread_finish_by_tid: dict[int, int] = {}
    thread_wait_intervals: dict[int, list[tuple[int, int]]] = {}
    cat_exclusive_ns: dict[str, int] = defaultdict(int)
    thread_summaries = []
    thread_summary_by_tid: dict[int, dict[str, Any]] = {}
    total_active_across_threads_ns = 0

    for tid, t_spans in sorted(spans_by_tid.items()):
        ordered = sorted(t_spans, key=lambda s: (s.start_ns, -s.end_ns))
        sorted_by_tid[tid] = ordered
        t_finish, excl_map = _compute_thread_exclusive_times(ordered)
        thread_models.append((t_finish, excl_map))
        thread_finish_by_tid[tid] = t_finish
        thread_wait_intervals[tid] = _merge_intervals(
            [
                (s.start_ns, s.end_ns)
                for s in ordered
                if s.name in _BLOCKING_WAIT_SYSCALLS and s.end_ns > s.start_ns
            ]
        )
        for c, ens in excl_map.items():
            cat_exclusive_ns[c] += ens

        t_start = ordered[0].start_ns
        merged = _merge_intervals([(s.start_ns, s.end_ns) for s in ordered])
        active_ns = sum(e - s for s, e in merged)
        total_active_across_threads_ns += active_ns
        tsum = {
            "tid": tid,
            "parent_tid": parent_of.get(tid),
            "cmdline": tid_cmdline.get(tid),
            "span_count": len(ordered),
            "wall_start_offset_ms": round((t_start - t0) / 1e6, 4),
            "wall_end_offset_ms": round((t_finish - t0) / 1e6, 4),
            "active_ms": round(active_ns / 1e6, 4),
            "on_makespan_boundary": t_finish == t_end,
        }
        thread_summaries.append(tsum)
        thread_summary_by_tid[tid] = tsum

    # Build makespan_boundary_chain walking `parent_of` from boundary TID up to root
    boundary_tids = [t["tid"] for t in thread_summaries if t["on_makespan_boundary"]]
    makespan_boundary_chain: list[dict[str, Any]] = []
    if boundary_tids:
        def _ancestry_depth(t: int) -> int:
            d = 0
            cur = t
            seen: set[int] = set()
            while cur in parent_of and cur not in seen:
                seen.add(cur)
                cur = parent_of[cur]
                d += 1
            return d

        boundary_tid = max(
            boundary_tids,
            key=lambda t: (1 if t in tid_cmdline else 0, _ancestry_depth(t), -t),
        )
        cur_t: int | None = boundary_tid
        seen_chain: set[int] = set()
        while cur_t is not None and cur_t not in seen_chain:
            seen_chain.add(cur_t)
            tsum = thread_summary_by_tid.get(cur_t)
            makespan_boundary_chain.append(
                {
                    "tid": cur_t,
                    "parent_tid": parent_of.get(cur_t),
                    "cmdline": tid_cmdline.get(cur_t),
                    "wall_start_offset_ms": tsum["wall_start_offset_ms"] if tsum else None,
                    "wall_end_offset_ms": tsum["wall_end_offset_ms"] if tsum else None,
                    "active_ms": tsum["active_ms"] if tsum else None,
                }
            )
            cur_t = parent_of.get(cur_t)

    sync_dag = _build_sync_dag(sorted_by_tid)

    # Subprocess-subtree CoZ counterfactuals
    subprocess_reports: list[dict[str, Any]] = []
    sub_roots = [tid for tid in sorted(tid_cmdline.keys()) if tid in parent_of and tid in sorted_by_tid]
    for sub_tid in sub_roots:
        subtree_tids: set[int] = set()
        q_sub: deque[int] = deque([sub_tid])
        while q_sub:
            u = q_sub.popleft()
            if u in subtree_tids:
                continue
            if u in sorted_by_tid:
                subtree_tids.add(u)
            for child in children_of.get(u, ()):
                if child not in subtree_tids:
                    q_sub.append(child)
        if not subtree_tids:
            continue
        sub_start = min(sorted_by_tid[t][0].start_ns for t in subtree_tids)
        sub_end = max(thread_finish_by_tid[t] for t in subtree_tids)
        sub_wall_ns = max(0, sub_end - sub_start)
        sub_span_count = sum(len(sorted_by_tid[t]) for t in subtree_tids)

        curve = []
        for frac in speedup_grid:
            new_ms_ns = _simulate_subprocess_speedup(
                thread_finish_by_tid,
                thread_wait_intervals,
                subtree_tids,
                sub_start,
                sub_end,
                frac,
                t0,
                sync_dag=sync_dag,
            )
            saved_ns = max(0, makespan_ns - new_ms_ns)
            pct = (saved_ns / makespan_ns * 100.0) if makespan_ns > 0 else 0.0
            curve.append(
                {
                    "virtual_speedup": frac,
                    "simulated_makespan_ms": round(new_ms_ns / 1e6, 4),
                    "makespan_reduction_ms": round(saved_ns / 1e6, 4),
                    "makespan_reduction_pct": round(pct, 3),
                }
            )
        at_pt = next((pt for pt in curve if abs(pt["virtual_speedup"] - 0.50) < 1e-9), curve[0])
        at_100 = next((pt for pt in curve if abs(pt["virtual_speedup"] - 1.00) < 1e-9), curve[-1])
        denom = at_pt["virtual_speedup"] * 100.0
        sensitivity_slope = (
            round(at_pt["makespan_reduction_pct"] / denom, 4)
            if makespan_ns > 0 and denom > 0
            else 0.0
        )
        subprocess_reports.append(
            {
                "root_tid": sub_tid,
                "parent_tid": parent_of.get(sub_tid),
                "cmdline": tid_cmdline[sub_tid],
                "subtree_tids": sorted(subtree_tids),
                "thread_count": len(subtree_tids),
                "span_count": sub_span_count,
                "wall_start_offset_ms": round((sub_start - t0) / 1e6, 4),
                "wall_end_offset_ms": round((sub_end - t0) / 1e6, 4),
                "wall_span_ms": round(sub_wall_ns / 1e6, 4),
                "max_recoverable_makespan_ms": at_100["makespan_reduction_ms"],
                "max_recoverable_makespan_pct": at_100["makespan_reduction_pct"],
                "coz_sensitivity_slope_at_50pct": sensitivity_slope,
                "virtual_speedup_curve": curve,
            }
        )

    subprocess_reports.sort(
        key=lambda s: (-s["max_recoverable_makespan_ms"], -s["wall_span_ms"], s["root_tid"])
    )

    category_reports = []
    for cat in sorted(cat_total_ns.keys()):
        curve = []
        for frac in speedup_grid:
            new_ms_ns = _simulate_virtual_speedup_precomputed(
                thread_models, cat, frac, t0, sync_dag=sync_dag
            )
            saved_ns = max(0, makespan_ns - new_ms_ns)
            pct = (saved_ns / makespan_ns * 100.0) if makespan_ns > 0 else 0.0
            curve.append(
                {
                    "virtual_speedup": frac,
                    "simulated_makespan_ms": round(new_ms_ns / 1e6, 4),
                    "makespan_reduction_ms": round(saved_ns / 1e6, 4),
                    "makespan_reduction_pct": round(pct, 3),
                }
            )
        at_pt = next((pt for pt in curve if abs(pt["virtual_speedup"] - 0.50) < 1e-9), curve[0])
        at_100 = next((pt for pt in curve if abs(pt["virtual_speedup"] - 1.00) < 1e-9), curve[-1])
        denom = at_pt["virtual_speedup"] * 100.0
        sensitivity_slope = (
            round(at_pt["makespan_reduction_pct"] / denom, 4)
            if makespan_ns > 0 and denom > 0
            else 0.0
        )
        category_reports.append(
            {
                "category": cat,
                "span_count": cat_counts[cat],
                "threads": sorted(cat_tids[cat]),
                "cumulative_span_ms": round(cat_total_ns[cat] / 1e6, 4),
                "exclusive_span_ms": round(cat_exclusive_ns[cat] / 1e6, 4),
                "max_recoverable_makespan_ms": at_100["makespan_reduction_ms"],
                "max_recoverable_makespan_pct": at_100["makespan_reduction_pct"],
                "coz_sensitivity_slope_at_50pct": sensitivity_slope,
                "virtual_speedup_curve": curve,
            }
        )

    category_reports.sort(
        key=lambda c: (-c["max_recoverable_makespan_ms"], -c["exclusive_span_ms"], c["category"])
    )

    concurrency_factor = (
        round(total_active_across_threads_ns / makespan_ns, 3) if makespan_ns > 0 else 0.0
    )

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "perfgate-critical-path",
        "version": __version__,
        "trace_format": trace_format,
        "parser_backend": parser_backend,
        "source": source,
        "skipped_malformed_lines": skipped_malformed_lines,
        "cross_thread_sync_edges": sync_dag.edge_count if sync_dag else 0,
        "modeling_caveats": list(MODELING_CAVEATS),
        "span_count": len(spans),
        "thread_count": len(spans_by_tid),
        "makespan_ns": makespan_ns,
        "makespan_ms": round(makespan_ns / 1e6, 4),
        "observed_concurrency_factor": concurrency_factor,
        "makespan_boundary_chain": makespan_boundary_chain,
        "subprocesses": subprocess_reports,
        "threads": thread_summaries,
        "categories": category_reports,
    }
    if epem_fallback_reason is not None:
        result["epem_fallback_reason"] = epem_fallback_reason
    return result


def analyze_trace_file(
    trace_path: str | Path,
    fmt: str = "auto",
    *,
    prefer_epem: bool = False,
) -> dict[str, Any]:
    detected_fmt, spans, skipped, parser_backend, epem_fallback_reason = _parse_trace_file_with_meta(
        trace_path, fmt=fmt, prefer_epem=prefer_epem
    )
    return analyze_spans(
        spans,
        trace_format=detected_fmt,
        source=str(Path(trace_path).resolve()),
        skipped_malformed_lines=skipped,
        parser_backend=parser_backend,
        epem_fallback_reason=epem_fallback_reason,
    )


def format_human(result: dict[str, Any]) -> str:
    lines = [
        f"perfgate critical-path ({result['trace_format']}): {result['span_count']} spans across "
        f"{result['thread_count']} thread(s), measured makespan = {result['makespan_ms']} ms"
    ]
    chain = result.get("makespan_boundary_chain") or []
    if chain:
        chain_str = " <- ".join(
            f"tid={c['tid']}" + (f" ({c['cmdline']})" if c.get("cmdline") else "")
            for c in chain
        )
        lines.append(f"  makespan_boundary_chain: {chain_str}")
    subprocs = result.get("subprocesses") or []
    if subprocs:
        lines.append("  top subprocess subtrees:")
        for sp in subprocs[:5]:
            lines.append(
                f"    tid={sp['root_tid']} ({sp['cmdline']}): tids={sp['thread_count']}, "
                f"wall={sp['wall_span_ms']} ms, max_makespan_reduction={sp['max_recoverable_makespan_ms']} ms "
                f"({sp['max_recoverable_makespan_pct']}%)"
            )
    for c in result["categories"][:10]:
        lines.append(
            f"  {c['category']}: spans={c['span_count']}, excl={c.get('exclusive_span_ms', c['cumulative_span_ms'])} ms, "
            f"max_makespan_reduction={c['max_recoverable_makespan_ms']} ms "
            f"({c['max_recoverable_makespan_pct']}%), coz_slope@50%={c['coz_sensitivity_slope_at_50pct']}"
        )
    return "\n".join(lines)
