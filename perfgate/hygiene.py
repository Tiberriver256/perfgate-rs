"""Sub-second, comment- and raw-string-aware Rust lexical hygiene & startup gate.

Detects:
  - PG001 (RUST-ASYNC-BLOCKING): Blocking `std::fs::*(...)`, `std::thread::sleep(...)`,
    synchronous `std::process::Command::new(...)`, or `std::net::TcpStream::connect(...)`
    (including file-level `use` aliases) inside `async fn` or `async [move] { ... }` blocks
    (outside `spawn_blocking`, `block_in_place`, `std::thread::spawn`/`scope`/`Builder::spawn`,
    and nested synchronous `fn` items).
  - PG002 (RUST-DISALLOWED-STARTUP-SPAWN): Configured disallowed subprocess spawns
    (from `perfgate.toml` / `--preset`) in production startup code.
  - PG003 (RUST-WINDOWS-UNIX-TOKIO): Unix-only Tokio/std APIs whose enclosing
    `#[cfg(...)]` / `#![cfg(...)]` guard stack is satisfiable under `windows`
    (proved via Z3 SMT when `z3-solver` is installed, with transparent pure-Python fallback).
  - PG004 (RUST-TROJAN-SOURCE-UNICODE): Bidirectional Unicode control characters
    (Trojan Source, CVE-2021-42574) anywhere in source, including comments and tests.
  - PG005 (RUST-DIFF-SECURITY-GUARD-REMOVED): Configured protected security guard symbols
    removed in a `--git-diff` hunk without re-addition.

Caveats:
  This gate is a fast lexical/syntactic scanner with symbolic `#[cfg(...)]`
  satisfiability solving, NOT a full Rust type-checker or macro expander. Pair it
  with `clippy::disallowed_methods` for compile-time enforcement.

Zero repository-specific hardcoding: all project-specific spawn rules and protected
symbols come from `PerfGateConfig`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import subprocess
from typing import Any

from perfgate import __version__
from perfgate.cfg_smt import (
    active_cfg_solver_name,
    check_production_reachable,
    check_windows_reachable,
)
from perfgate.config import PerfGateConfig, load_config
from perfgate.rust_lex import (
    find_fn_body_brace,
    find_matching_brace,
    find_matching_bracket,
    find_matching_paren,
    mask_rust_comments_and_strings,
    matches_any_glob,
    offset_to_line_col,
)

# Backwards-compatible alias for internal callers/tests
_matches_any_glob = matches_any_glob

SCHEMA_VERSION = "1.0"

RULE_ASYNC_BLOCKING = "RUST-ASYNC-BLOCKING"
RULE_DISALLOWED_SPAWN = "RUST-DISALLOWED-STARTUP-SPAWN"
RULE_WINDOWS_UNIX_TOKIO = "RUST-WINDOWS-UNIX-TOKIO"
RULE_TROJAN_SOURCE = "RUST-TROJAN-SOURCE-UNICODE"
RULE_DIFF_SECURITY_GUARD = "RUST-DIFF-SECURITY-GUARD-REMOVED"

LEXICAL_CAVEATS: tuple[str, ...] = (
    "Lexical/syntactic scanner with symbolic #[cfg(...)] checking; does not expand macros or resolve cross-crate re-exports.",
    "Pair with compile-time `clippy::disallowed_methods` for type-checked enforcement.",
)

RULES_METADATA: dict[str, dict[str, str]] = {
    RULE_ASYNC_BLOCKING: {
        "id": RULE_ASYNC_BLOCKING,
        "name": "BlockingCallInAsyncFn",
        "shortDescription": "Synchronous blocking I/O or sleep inside an async function or block",
        "fullDescription": (
            "Calling blocking std::fs functions, std::thread::sleep, or synchronous "
            "std::process::Command execution directly inside an async fn or async block stalls "
            "the async executor thread. Use tokio::fs / tokio::process or offload "
            "via tokio::task::spawn_blocking."
        ),
        "defaultLevel": "error",
    },
    RULE_DISALLOWED_SPAWN: {
        "id": RULE_DISALLOWED_SPAWN,
        "name": "DisallowedStartupSubprocessSpawn",
        "shortDescription": "Disallowed subprocess spawn configured in perfgate.toml",
        "fullDescription": (
            "Spawning a configured disallowed subprocess on the startup path adds "
            "process-creation and endpoint-security scanning overhead."
        ),
        "defaultLevel": "warning",
    },
    RULE_WINDOWS_UNIX_TOKIO: {
        "id": RULE_WINDOWS_UNIX_TOKIO,
        "name": "UnixTokioApiReachableOnWindows",
        "shortDescription": "Unix-only Tokio or std::os::unix API reachable under Windows cfg",
        "fullDescription": (
            "Referencing Unix-only APIs such as tokio::net::UnixStream, "
            "UnixListener, tokio::signal::unix, or std::os::unix under a #[cfg(...)] "
            "guard that is satisfiable on Windows targets fails to compile on Windows."
        ),
        "defaultLevel": "error",
    },
    RULE_TROJAN_SOURCE: {
        "id": RULE_TROJAN_SOURCE,
        "name": "TrojanSourceBidiUnicode",
        "shortDescription": "Bidirectional Unicode control character detected",
        "fullDescription": (
            "Bidirectional Unicode override/isolate control characters (CVE-2021-42574) "
            "can disguise code semantics during review."
        ),
        "defaultLevel": "error",
    },
    RULE_DIFF_SECURITY_GUARD: {
        "id": RULE_DIFF_SECURITY_GUARD,
        "name": "ProtectedSecurityGuardRemoved",
        "shortDescription": "Configured protected security guard removed in git diff",
        "fullDescription": (
            "A symbol listed in hygiene.protected_security_guards was removed in "
            "the git diff without being re-added in the same file."
        ),
        "defaultLevel": "error",
    },
}

BIDI_CODEPOINTS: frozenset[int] = frozenset(
    {
        0x061C,  # ARABIC LETTER MARK
        0x200E,  # LEFT-TO-RIGHT MARK
        0x200F,  # RIGHT-TO-LEFT MARK
        0x202A,  # LEFT-TO-RIGHT EMBEDDING
        0x202B,  # RIGHT-TO-LEFT EMBEDDING
        0x202C,  # POP DIRECTIONAL FORMATTING
        0x202D,  # LEFT-TO-RIGHT OVERRIDE
        0x202E,  # RIGHT-TO-LEFT OVERRIDE
        0x2066,  # LEFT-TO-RIGHT ISOLATE
        0x2067,  # RIGHT-TO-LEFT ISOLATE
        0x2068,  # FIRST STRONG ISOLATE
        0x2069,  # POP DIRECTIONAL ISOLATE
    }
)

_BLOCKING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("std::fs", re.compile(r"\bstd::fs::[a-z_][A-Za-z0-9_]*\s*\(")),
    ("std::fs::File", re.compile(r"\bstd::fs::File::(?:open|create|create_new|options)\s*\(")),
    ("std::fs::OpenOptions", re.compile(r"\bstd::fs::OpenOptions::new\s*\(")),
    ("std::thread::sleep", re.compile(r"\bstd::thread::sleep\s*\(")),
    ("std::process::Command", re.compile(r"\bstd::process::Command::new\s*\(")),
    ("std::net::TcpStream::connect", re.compile(r"\bstd::net::TcpStream::connect\s*\(")),
)

_UNIX_ONLY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tokio::net::UnixStream", re.compile(r"\btokio::net::UnixStream\b")),
    ("tokio::net::UnixListener", re.compile(r"\btokio::net::UnixListener\b")),
    ("tokio::net::UnixDatagram", re.compile(r"\btokio::net::UnixDatagram\b")),
    ("tokio::signal::unix", re.compile(r"\btokio::signal::unix\b")),
    ("std::os::unix", re.compile(r"\bstd::os::unix\b")),
)

_ASYNC_FN_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?async\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_SYNC_FN_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_ASYNC_BLOCK_RE = re.compile(r"\basync\s+(?:move\s+)?\{")
_OFF_EXECUTOR_DIRECT_RE = re.compile(
    r"\b(?:spawn_blocking|block_in_place|(?:std::)?thread::(?:spawn|scope))(?:::<[^>]*>)?\s*\("
)
_THREAD_BUILDER_RE = re.compile(r"\b(?:std::)?thread::Builder::new\s*\(")
_METHOD_IDENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)")
_TURBOFISH_RE = re.compile(r"::<[^>]*>")

_TEST_PATH_DIRS: frozenset[str] = frozenset({"tests", "benches", "examples"})

_USE_STD_FS_MOD_RE = re.compile(r"\buse\s+std::fs(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?\s*;")
_USE_STD_FS_ITEMS_RE = re.compile(
    r"\buse\s+std::fs::(\{[^}]+\}|[a-z_][A-Za-z0-9_]*(?:\s+as\s+[A-Za-z_][A-Za-z0-9_]*)?)\s*;"
)
_USE_STD_THREAD_SLEEP_RE = re.compile(
    r"\buse\s+std::thread::(?:sleep(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?|\{[^}]*\bsleep\b(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?[^}]*\})\s*;"
)


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str  # "error" | "warning" | "note"
    file: str
    line: int
    column: int
    message: str
    snippet: str = ""
    in_cfg_test: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_test_or_example_path(rel_path: str) -> bool:
    """Return True if `rel_path` matches Rust test/bench/example directory or filename conventions."""
    parts = Path(rel_path.replace("\\", "/")).parts
    if not parts:
        return False
    if any(part in _TEST_PATH_DIRS for part in parts[:-1]):
        return True
    name = parts[-1]
    return name == "tests.rs" or name.endswith("_tests.rs") or name.endswith("_test.rs")


def _collect_off_executor_spans(masked: str) -> list[tuple[int, int]]:
    """Collect call spans for closures executed off the async executor thread.

    Covers:
      - `spawn_blocking(...)` / `tokio::task::spawn_blocking(...)`
      - `block_in_place(...)` / `tokio::task::block_in_place(...)`
      - `std::thread::spawn(...)` / `thread::spawn(...)`
      - `std::thread::scope(...)` / `thread::scope(...)`
      - `std::thread::Builder::new()...spawn(...)` / `thread::Builder::new()...spawn(...)`
    """
    spans: list[tuple[int, int]] = []
    n = len(masked)

    for m in _OFF_EXECUTOR_DIRECT_RE.finditer(masked):
        open_paren = m.end() - 1
        close_paren = find_matching_paren(masked, open_paren)
        spans.append((m.start(), close_paren + 1))

    for m in _THREAD_BUILDER_RE.finditer(masked):
        pos = find_matching_paren(masked, m.end() - 1) + 1
        while pos < n:
            while pos < n and masked[pos] in " \t\r\n":
                pos += 1
            if pos >= n or masked[pos] != ".":
                break
            pos += 1
            while pos < n and masked[pos] in " \t\r\n":
                pos += 1
            mm = _METHOD_IDENT_RE.match(masked, pos)
            if not mm:
                break
            method = mm.group(1)
            pos = mm.end()
            while pos < n and masked[pos] in " \t\r\n":
                pos += 1
            tm = _TURBOFISH_RE.match(masked, pos)
            if tm:
                pos = tm.end()
                while pos < n and masked[pos] in " \t\r\n":
                    pos += 1
            if pos >= n or masked[pos] != "(":
                break
            close_paren = find_matching_paren(masked, pos)
            if method in ("spawn", "spawn_scoped"):
                spans.append((m.start(), close_paren + 1))
                break
            pos = close_paren + 1

    return spans


def _item_span_after_attr(masked: str, attr_start: int, attr_end: int) -> tuple[int, int] | None:
    """Advance from the end of an outer attribute past stacked attributes to the attached item's `{...}` or `;`."""
    n = len(masked)
    pos = attr_end
    while pos < n:
        ch = masked[pos]
        if ch == "#" and pos + 1 < n and masked[pos + 1] == "[":
            pos = find_matching_bracket(masked, pos + 1) + 1
            continue
        if ch == "{":
            end = find_matching_brace(masked, pos)
            return (attr_start, end + 1)
        if ch == ";":
            return (attr_start, pos + 1)
        pos += 1
    return None


def _collect_attribute_scopes(
    source: str,
    masked: str,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, str]]]:
    """Scan outer (`#[...]`) and inner (`#![...]`) attributes to collect test and `cfg(...)` spans."""
    explicit_test_spans: list[tuple[int, int]] = []
    cfg_spans: list[tuple[int, int, str]] = []
    n = len(masked)
    brace_stack: list[tuple[int, int]] = []
    i = 0
    while i < n:
        ch = masked[i]
        if ch == "{":
            close_brace = find_matching_brace(masked, i)
            brace_stack.append((i, close_brace + 1))
            i += 1
            continue
        if ch == "}":
            if brace_stack:
                brace_stack.pop()
            i += 1
            continue
        if ch == "#":
            j = i + 1
            while j < n and masked[j] in " \t\r\n":
                j += 1
            is_inner = False
            if j < n and masked[j] == "!":
                is_inner = True
                j += 1
                while j < n and masked[j] in " \t\r\n":
                    j += 1
            if j < n and masked[j] == "[":
                close_b = find_matching_bracket(masked, j)
                raw_attr = source[j + 1 : close_b].strip()
                if is_inner:
                    span: tuple[int, int] | None = brace_stack[-1] if brace_stack else (0, n)
                else:
                    span = _item_span_after_attr(masked, i, close_b + 1)
                if re.match(r"^(?:[A-Za-z_][A-Za-z0-9_]*::)*test(?:\s*\(.*\))?$", raw_attr, flags=re.DOTALL):
                    if span:
                        explicit_test_spans.append(span)
                else:
                    cfg_m = re.match(r"^cfg\s*\((.*)\)\s*$", raw_attr, flags=re.DOTALL)
                    if cfg_m:
                        if span:
                            cfg_spans.append((span[0], span[1], cfg_m.group(1).strip()))
                i = close_b + 1
                continue
        i += 1
    return explicit_test_spans, cfg_spans


def _in_any_span(offset: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= offset < end for start, end in spans)


def _enclosing_cfg_stack(offset: int, cfg_spans: list[tuple[int, int, str]]) -> tuple[str, ...]:
    return tuple(expr for start, end, expr in cfg_spans if start <= offset < end)


def _collect_imported_blocking_patterns(masked: str) -> list[tuple[str, re.Pattern[str]]]:
    """Track file-level `use std::fs` and `use std::thread::sleep` imports."""
    extra: list[tuple[str, re.Pattern[str]]] = []
    seen_labels: set[str] = set()

    for m in _USE_STD_FS_MOD_RE.finditer(masked):
        alias = m.group(1) or "fs"
        key = f"use:{alias}::"
        if key not in seen_labels:
            seen_labels.add(key)
            extra.append(
                (
                    f"std::fs (via `{alias}`)",
                    re.compile(rf"(?<!::)\b{re.escape(alias)}::[a-z_][A-Za-z0-9_]*\s*\("),
                )
            )
            extra.append(
                (
                    f"std::fs::File (via `{alias}`)",
                    re.compile(rf"(?<!::)\b{re.escape(alias)}::File::(?:open|create|create_new|options)\s*\("),
                )
            )

    for m in _USE_STD_FS_ITEMS_RE.finditer(masked):
        raw_items = m.group(1).strip()
        if raw_items.startswith("{") and raw_items.endswith("}"):
            parts = [p.strip() for p in raw_items[1:-1].split(",") if p.strip()]
        else:
            parts = [raw_items]
        for part in parts:
            as_m = re.match(r"^([a-z_][A-Za-z0-9_]*)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?$", part)
            if not as_m:
                continue
            orig, alias = as_m.group(1), as_m.group(2) or as_m.group(1)
            if orig == "self":
                continue
            key = f"use_fn:{alias}"
            if key not in seen_labels:
                seen_labels.add(key)
                extra.append(
                    (
                        f"std::fs::{orig} (via `use`)",
                        re.compile(rf"(?<!::)(?<!\.)\b{re.escape(alias)}\s*\("),
                    )
                )

    for m in _USE_STD_THREAD_SLEEP_RE.finditer(masked):
        alias = m.group(1) or m.group(2) or "sleep"
        key = f"use_sleep:{alias}"
        if key not in seen_labels:
            seen_labels.add(key)
            extra.append(
                (
                    "std::thread::sleep (via `use`)",
                    re.compile(rf"(?<!::)(?<!\.)\b{re.escape(alias)}\s*\("),
                )
            )

    return extra


def _collect_nested_sync_fn_spans(masked: str, body_start: int, body_end: int) -> list[tuple[int, int]]:
    """Find synchronous `fn` bodies defined inside an async scope so they are not treated as async."""
    spans: list[tuple[int, int]] = []
    sub = masked[body_start : body_end + 1]
    for m in _SYNC_FN_RE.finditer(sub):
        prefix = sub[max(0, m.start() - 16) : m.start()]
        if re.search(r"\basync\s+$", prefix):
            continue
        abs_end = body_start + m.end()
        brace = find_fn_body_brace(masked, abs_end, body_end + 1)
        if brace != -1:
            end = find_matching_brace(masked, brace)
            spans.append((brace, end + 1))
    return spans


def scan_rust_source(
    source: str,
    rel_path: str,
    config: PerfGateConfig,
    *,
    force_heuristic_cfg: bool = False,
) -> list[Finding]:
    """Run all lexical + symbolic-cfg hygiene checks on a single Rust source string."""
    findings: list[Finding] = []
    lines = source.splitlines()

    def _snippet(line_no: int) -> str:
        if 1 <= line_no <= len(lines):
            return lines[line_no - 1].strip()
        return ""

    # 1. Trojan Source bidi check on RAW source (including comments and tests).
    for idx, ch in enumerate(source):
        cp = ord(ch)
        if cp in BIDI_CODEPOINTS:
            line, col = offset_to_line_col(source, idx)
            findings.append(
                Finding(
                    rule_id=RULE_TROJAN_SOURCE,
                    severity="error",
                    file=rel_path,
                    line=line,
                    column=col,
                    message=f"Bidirectional Unicode control character U+{cp:04X} detected",
                    snippet=_snippet(line),
                    in_cfg_test=False,
                )
            )

    masked = mask_rust_comments_and_strings(source)
    explicit_test_spans, cfg_spans = _collect_attribute_scopes(source, masked)

    prod_cache: dict[tuple[str, ...], bool] = {}
    win_cache: dict[tuple[str, ...], Any] = {}

    def _is_strictly_test_only(offset: int) -> bool:
        if _in_any_span(offset, explicit_test_spans):
            return True
        stack = _enclosing_cfg_stack(offset, cfg_spans)
        if not stack:
            return False
        if stack not in prod_cache:
            res = check_production_reachable(stack, force_heuristic=force_heuristic_cfg)
            prod_cache[stack] = res.satisfiable
        # Strictly test-only iff `And(*stack, Not(test))` is UNSAT
        return not prod_cache[stack]

    # Collect off-executor closure spans (spawn_blocking, block_in_place, std::thread::spawn/scope/Builder::spawn).
    off_executor_spans = _collect_off_executor_spans(masked)

    all_blocking_patterns = list(_BLOCKING_PATTERNS) + _collect_imported_blocking_patterns(masked)

    # 2. Blocking calls inside `async fn` and `async [move] { ... }` blocks
    async_scopes: list[tuple[str, int, int, int]] = []
    for m in _ASYNC_FN_RE.finditer(masked):
        fn_name = m.group(1)
        brace_pos = find_fn_body_brace(masked, m.end())
        if brace_pos == -1:
            continue
        body_end = find_matching_brace(masked, brace_pos)
        async_scopes.append((f"async fn {fn_name}", m.start(), brace_pos, body_end))

    for m in _ASYNC_BLOCK_RE.finditer(masked):
        brace_pos = m.end() - 1
        body_end = find_matching_brace(masked, brace_pos)
        async_scopes.append(("async block", m.start(), brace_pos, body_end))

    seen_blocking_offsets: set[tuple[int, str]] = set()
    for scope_label, decl_start, brace_pos, body_end in async_scopes:
        fn_in_test = _is_strictly_test_only(decl_start)
        if fn_in_test and config.hygiene.allow_in_cfg_test:
            continue
        nested_sync_spans = _collect_nested_sync_fn_spans(masked, brace_pos + 1, body_end)
        body = masked[brace_pos : body_end + 1]
        for label, pat in all_blocking_patterns:
            for bm in pat.finditer(body):
                abs_off = brace_pos + bm.start()
                if (abs_off, label) in seen_blocking_offsets:
                    continue
                if _in_any_span(abs_off, off_executor_spans):
                    continue
                if _in_any_span(abs_off, nested_sync_spans):
                    continue
                if _is_strictly_test_only(abs_off) and config.hygiene.allow_in_cfg_test:
                    continue
                seen_blocking_offsets.add((abs_off, label))
                line, col = offset_to_line_col(source, abs_off)
                findings.append(
                    Finding(
                        rule_id=RULE_ASYNC_BLOCKING,
                        severity="error",
                        file=rel_path,
                        line=line,
                        column=col,
                        message=(
                            f"Blocking call `{label}` inside `{scope_label}` "
                            "(offload via spawn_blocking or use async equivalent)"
                        ),
                        snippet=_snippet(line),
                        in_cfg_test=fn_in_test,
                    )
                )

    # 3. Unix-only Tokio/std APIs under enclosing #[cfg(...)] / #![cfg(...)] stacks satisfiable on Windows
    seen_unix_offsets: set[tuple[int, str]] = set()
    for label, pat in _UNIX_ONLY_PATTERNS:
        for um in pat.finditer(masked):
            abs_off = um.start()
            if (abs_off, label) in seen_unix_offsets:
                continue
            stack = _enclosing_cfg_stack(abs_off, cfg_spans)
            if not stack:
                continue
            in_test = _is_strictly_test_only(abs_off)
            if in_test and config.hygiene.allow_in_cfg_test:
                continue
            if stack not in win_cache:
                win_cache[stack] = check_windows_reachable(stack, force_heuristic=force_heuristic_cfg)
            win_res = win_cache[stack]
            if not win_res.satisfiable:
                continue
            seen_unix_offsets.add((abs_off, label))
            line, col = offset_to_line_col(source, abs_off)
            witness_str = ""
            if win_res.witness:
                w_os = win_res.witness.get("target_os", "windows")
                witness_str = f" ({win_res.solver} witness: target_os={w_os!r})"
            findings.append(
                Finding(
                    rule_id=RULE_WINDOWS_UNIX_TOKIO,
                    severity="error",
                    file=rel_path,
                    line=line,
                    column=col,
                    message=(
                        f"Unix-only API `{label}` is reachable on Windows under "
                        f"`#[cfg({', '.join(stack)})]`{witness_str}"
                    ),
                    snippet=_snippet(line),
                    in_cfg_test=in_test,
                )
            )

    # 4. Configured disallowed startup spawns (from perfgate.toml / --preset)
    disallowed = config.hygiene.disallowed_startup_spawns
    startup_globs = config.hygiene.startup_path_globs
    in_startup_scope = (not startup_globs) or matches_any_glob(rel_path, startup_globs)
    if disallowed and in_startup_scope:
        escaped = "|".join(re.escape(cmd) for cmd in disallowed)
        spawn_re = re.compile(rf'\bCommand::new\s*\(\s*"({escaped})"\s*\)')
        for sm in spawn_re.finditer(source):
            if sm.start() >= len(masked) or masked[sm.start()] != "C":
                continue
            in_test = _is_strictly_test_only(sm.start())
            if in_test and config.hygiene.allow_in_cfg_test:
                continue
            cmd_name = sm.group(1)
            line, col = offset_to_line_col(source, sm.start())
            findings.append(
                Finding(
                    rule_id=RULE_DISALLOWED_SPAWN,
                    severity="warning",
                    file=rel_path,
                    line=line,
                    column=col,
                    message=(
                        f"Configured disallowed startup subprocess spawn "
                        f'`Command::new("{cmd_name}")`'
                    ),
                    snippet=_snippet(line),
                    in_cfg_test=in_test,
                )
            )

    findings.sort(key=lambda f: (f.line, f.column, f.rule_id))
    return findings


def _resolve_git_toplevel(repo_dir: Path) -> Path:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"Unable to locate git repository root from `{repo_dir}`: {proc.stderr.strip()}"
        )
    return Path(proc.stdout.strip()).resolve()


def _parse_git_diff(
    git_top: Path,
    git_ref: str | None,
) -> tuple[dict[str, set[int]], dict[str, list[tuple[int, str]]], dict[str, list[str]]]:
    """Run `git diff --unified=0` (with `--merge-base` when `git_ref` is given)."""
    if git_ref:
        cmd = ["git", "-C", str(git_top), "diff", "--unified=0", "--no-color", "--merge-base", git_ref]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            fallback_cmd = ["git", "-C", str(git_top), "diff", "--unified=0", "--no-color", git_ref]
            fb_proc = subprocess.run(fallback_cmd, capture_output=True, text=True, check=False)
            if fb_proc.returncode != 0:
                raise RuntimeError(
                    f"git diff --merge-base {git_ref} failed ({proc.stderr.strip()}). "
                    f"In GitHub Actions, ensure `actions/checkout` uses `fetch-depth: 0`."
                )
            proc = fb_proc
    else:
        cmd = ["git", "-C", str(git_top), "diff", "--unified=0", "--no-color"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"git diff failed: {proc.stderr.strip()}")

    added_lines: dict[str, set[int]] = {}
    removed_text: dict[str, list[tuple[int, str]]] = {}
    added_text: dict[str, list[str]] = {}

    cur_file: str | None = None
    cur_new_line = 0
    cur_old_line = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    for raw_line in proc.stdout.splitlines():
        if raw_line.startswith("+++ b/"):
            cur_file = raw_line[6:]
            added_lines.setdefault(cur_file, set())
            removed_text.setdefault(cur_file, [])
            added_text.setdefault(cur_file, [])
            continue
        if raw_line.startswith("+++ /dev/null"):
            cur_file = None
            continue
        hm = hunk_re.match(raw_line)
        if hm and cur_file is not None:
            cur_old_line = int(hm.group(1))
            cur_new_line = int(hm.group(2))
            continue
        if cur_file is None:
            continue
        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            added_lines[cur_file].add(cur_new_line)
            added_text[cur_file].append(raw_line[1:])
            cur_new_line += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            removed_text[cur_file].append((cur_old_line, raw_line[1:]))
            cur_old_line += 1

    return added_lines, removed_text, added_text


def run_hygiene(
    target: str | Path,
    config: PerfGateConfig | None = None,
    git_diff: bool = False,
    git_ref: str | None = None,
    *,
    force_heuristic_cfg: bool = False,
    include_tests: bool = False,
) -> dict[str, Any]:
    """Scan a Rust file or repository and return structured results."""
    target_path = Path(target).resolve()
    if not target_path.exists():
        raise FileNotFoundError(f"Target path not found: {target}")
    repo_root = target_path if target_path.is_dir() else target_path.parent
    cfg = config if config is not None else load_config(repo_root=repo_root)

    findings: list[Finding] = []
    scanned_files = 0

    if git_diff:
        git_top = _resolve_git_toplevel(repo_root)
        added_lines, removed_text, added_text = _parse_git_diff(git_top, git_ref)
        for rel_file, changed_line_set in sorted(added_lines.items()):
            if not rel_file.endswith(".rs"):
                continue
            full_path = (git_top / rel_file).resolve()
            if not full_path.is_file():
                continue
            if target_path.is_dir():
                try:
                    display_rel = str(full_path.relative_to(target_path)).replace("\\", "/")
                except ValueError:
                    continue
                if not include_tests and _is_test_or_example_path(display_rel):
                    continue
            else:
                if full_path != target_path:
                    continue
                display_rel = target_path.name

            if matches_any_glob(display_rel, cfg.hygiene.ignore_globs) or matches_any_glob(
                rel_file, cfg.hygiene.ignore_globs
            ):
                continue

            scanned_files += 1
            src = full_path.read_text(encoding="utf-8", errors="replace")
            file_findings = scan_rust_source(
                src, display_rel, cfg, force_heuristic_cfg=force_heuristic_cfg
            )
            for f in file_findings:
                if f.line in changed_line_set or f.rule_id == RULE_TROJAN_SOURCE:
                    findings.append(f)

            if cfg.hygiene.protected_security_guards:
                joined_added = "\n".join(added_text.get(rel_file, []))
                for guard in cfg.hygiene.protected_security_guards:
                    for old_line, rem in removed_text.get(rel_file, []):
                        if guard in rem and guard not in joined_added:
                            findings.append(
                                Finding(
                                    rule_id=RULE_DIFF_SECURITY_GUARD,
                                    severity="error",
                                    file=display_rel,
                                    line=old_line,
                                    column=1,
                                    message=(
                                        f"Protected security guard `{guard}` removed in diff "
                                        "without re-addition"
                                    ),
                                    snippet=rem.strip(),
                                    in_cfg_test=False,
                                )
                            )
                            break
    else:
        rs_files: list[Path]
        if target_path.is_file():
            rs_files = [target_path]
        else:
            rs_files = sorted(target_path.rglob("*.rs"))
        for fp in rs_files:
            rel = str(fp.relative_to(repo_root)).replace("\\", "/")
            if target_path.is_dir() and not include_tests and _is_test_or_example_path(rel):
                continue
            if matches_any_glob(rel, cfg.hygiene.ignore_globs):
                continue
            scanned_files += 1
            src = fp.read_text(encoding="utf-8", errors="replace")
            findings.extend(
                scan_rust_source(src, rel, cfg, force_heuristic_cfg=force_heuristic_cfg)
            )

    error_count = sum(1 for f in findings if f.severity == "error")
    warning_count = sum(1 for f in findings if f.severity == "warning")

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "perfgate-hygiene",
        "version": __version__,
        "analysis_kind": "lexical_hygiene_gate",
        "cfg_solver": active_cfg_solver_name(force_heuristic=force_heuristic_cfg),
        "caveats": list(LEXICAL_CAVEATS),
        "target": str(target_path),
        "config_source": cfg.source_path,
        "git_diff": git_diff,
        "include_tests": include_tests,
        "scanned_files": scanned_files,
        "summary": {
            "total": len(findings),
            "errors": error_count,
            "warnings": warning_count,
        },
        "findings": [f.to_dict() for f in findings],
    }


def to_sarif(result: dict[str, Any]) -> dict[str, Any]:
    """Convert hygiene scan results to a valid SARIF 2.1.0 document."""
    rules = []
    for meta in RULES_METADATA.values():
        rules.append(
            {
                "id": meta["id"],
                "name": meta["name"],
                "shortDescription": {"text": meta["shortDescription"]},
                "fullDescription": {"text": meta["fullDescription"]},
                "defaultConfiguration": {"level": meta["defaultLevel"]},
            }
        )

    sarif_results = []
    for f in result.get("findings", []):
        level = f.get("severity", "warning")
        if level not in ("error", "warning", "note"):
            level = "warning"
        sarif_results.append(
            {
                "ruleId": f["rule_id"],
                "level": level,
                "message": {"text": f["message"]},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f["file"]},
                            "region": {
                                "startLine": max(1, int(f["line"])),
                                "startColumn": max(1, int(f["column"])),
                            },
                        }
                    }
                ],
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "perfgate",
                        "version": __version__,
                        "informationUri": "https://github.com/Tiberriver256/perfgate-rs",
                        "rules": rules,
                    }
                },
                "results": sarif_results,
            }
        ],
    }


def format_human(result: dict[str, Any]) -> str:
    lines = [
        f"perfgate hygiene (cfg_solver={result.get('cfg_solver', 'heuristic')}): "
        f"scanned {result['scanned_files']} Rust file(s) "
        f"-> {result['summary']['errors']} error(s), {result['summary']['warnings']} warning(s)"
    ]
    for f in result["findings"]:
        lines.append(
            f"  [{f['severity'].upper()}] {f['rule_id']} {f['file']}:{f['line']}:{f['column']} — {f['message']}"
        )
    return "\n".join(lines)
