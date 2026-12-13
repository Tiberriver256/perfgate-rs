"""Sub-second, comment- and raw-string-aware Rust lexical hygiene & startup gate.

Detects:
  - PG001 (RUST-ASYNC-BLOCKING): Blocking `std::fs::*(...)`, `std::thread::sleep(...)`,
    synchronous `std::process::Command::new(...)`, `std::net::TcpStream::connect(...)`,
    blocking `Path` methods (`.canonicalize()`, `.exists()`, `.try_exists()`, `.symlink_metadata()`),
    and blocking crate calls (`tempfile`, `fs_err`, `walkdir`, `ignore`, `reqwest::blocking`,
    `rusqlite::Connection::open*`), including file-level `use` aliases, inside `async fn`
    or `async [move] { ... }` blocks (outside `spawn_blocking`, `block_in_place`,
    `std::thread::spawn`/`scope`/`Builder::spawn`, same-file off-executor wrappers, and
    nested synchronous `fn` items).
  - PG002 (RUST-DISALLOWED-STARTUP-SPAWN): Configured disallowed subprocess spawns
    (from `perfgate.toml` / `--preset`) in production startup code.
  - PG003 (RUST-WINDOWS-UNIX-TOKIO): Unix-only Tokio/std APIs whose enclosing
    `#[cfg(...)]` / `#![cfg(...)]` guard stack is satisfiable under `windows`
    (proved via Z3 SMT when `z3-solver` is installed, with transparent pure-Python fallback).
  - PG004 (RUST-TROJAN-SOURCE-UNICODE): Bidirectional Unicode control characters
    (Trojan Source, CVE-2021-42574) anywhere in source, including comments and tests.
  - PG005 (RUST-DIFF-SECURITY-GUARD-REMOVED): Configured protected security guard symbols
    removed in a `--git-diff` hunk without re-addition.
  - PG006 (RUST-STAT-OPEN-DOUBLE-SCAN): Intra-function TOCTOU stat-then-open double-scan
    (`Path::exists()`/`is_file()`/`is_dir()`, `fs::try_exists()`/`fs::exists()`, or unguarded
    `fs::metadata()`/`fs::symlink_metadata()` followed within 15 lines by open/read on the
    same path, as well as redundant `get_metadata()`/`fs::metadata()` double-stats within
    25 lines on the same path stem), which triggers redundant AV/kernel scans.
  - PG007 (RUST-SPECULATIVE-BUFFERED-FIRST-MATCH): Speculative `.buffered(N)` /
    `.buffer_unordered(N)` stream over I/O/probes (or large/constant concurrency) immediately
    followed by a short-circuiting first-match consumer loop (`while let Some(...) = ...next().await`
    with conditional `return`/`break`), which spawns unneeded speculative I/O work.

Caveats:
  This gate is a fast lexical/syntactic scanner with symbolic `#[cfg(...)]`
  satisfiability solving, NOT a full Rust type-checker or macro expander. Pair it
  with `clippy::disallowed_methods` for compile-time enforcement.

Zero repository-specific hardcoding: all project-specific spawn rules and protected
symbols come from `PerfGateConfig`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from perfgate import __version__
from perfgate.cfg_smt import (
    active_cfg_solver_name,
    check_joint_satisfiable,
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
RULE_STAT_OPEN_DOUBLE_SCAN = "RUST-STAT-OPEN-DOUBLE-SCAN"
RULE_SPECULATIVE_BUFFERED_FIRST_MATCH = "RUST-SPECULATIVE-BUFFERED-FIRST-MATCH"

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
            "Calling blocking std::fs functions, std::thread::sleep, blocking Path methods, "
            "or synchronous subprocess/blocking-crate calls directly inside an async fn or "
            "async block stalls the async executor thread. Offload via spawn_blocking / "
            "smol::unblock or use an async equivalent."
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
    RULE_STAT_OPEN_DOUBLE_SCAN: {
        "id": RULE_STAT_OPEN_DOUBLE_SCAN,
        "name": "StatOpenDoubleScan",
        "shortDescription": "TOCTOU stat probe immediately followed by open/read or duplicate stat on the same path",
        "fullDescription": (
            "Checking Path::exists()/is_file()/is_dir(), fs::try_exists(), or unguarded "
            "fs::metadata() and then opening/reading or re-statting the same path within a "
            "few lines performs a redundant stat() and triggers double endpoint-security scans. "
            "Open or read directly and handle io::ErrorKind::NotFound, or reuse the first metadata."
        ),
        "defaultLevel": "warning",
    },
    RULE_SPECULATIVE_BUFFERED_FIRST_MATCH: {
        "id": RULE_SPECULATIVE_BUFFERED_FIRST_MATCH,
        "name": "SpeculativeBufferedFirstMatch",
        "shortDescription": "Speculative .buffered()/.buffer_unordered() stream consumed by a short-circuiting first-match loop",
        "fullDescription": (
            "Buffering a large or I/O-heavy stream with .buffered(N) or .buffer_unordered(N) "
            "and then returning/breaking on the first match in a `while let Some(...) = ...next().await` "
            "loop launches up to N speculative I/O probes whose results are discarded. Use small "
            "adaptive waves or sequential probing on local filesystems."
        ),
        "defaultLevel": "warning",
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
_BIDI_RE = re.compile("[" + "".join(chr(cp) for cp in sorted(BIDI_CODEPOINTS)) + "]")

_BLOCKING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("std::fs", re.compile(r"\bstd::fs::[a-z_][A-Za-z0-9_]*\s*\(")),
    ("std::fs::File", re.compile(r"\bstd::fs::File::(?:open|create|create_new|options)\s*\(")),
    ("std::fs::OpenOptions", re.compile(r"\bstd::fs::OpenOptions::new\s*\(")),
    ("std::thread::sleep", re.compile(r"\bstd::thread::sleep\s*\(")),
    ("std::process::Command", re.compile(r"\bstd::process::Command::new\s*\(")),
    ("std::net::TcpStream::connect", re.compile(r"\bstd::net::TcpStream::connect\s*\(")),
    # High-precision blocking Path syscall methods (post-match guard rejects `.await`)
    ("Path::canonicalize", re.compile(r"\.canonicalize\s*\(\s*\)")),
    ("dunce::canonicalize", re.compile(r"\bdunce::canonicalize\s*\(")),
    ("Path::exists", re.compile(r"\.exists\s*\(\s*\)")),
    ("Path::try_exists", re.compile(r"\.\s*try_exists\s*\(\s*\)")),
    ("Path::is_file", re.compile(r"\.is_file\s*\(\s*\)")),
    ("Path::is_dir", re.compile(r"\.is_dir\s*\(\s*\)")),
    ("Path::symlink_metadata", re.compile(r"\.symlink_metadata\s*\(\s*\)")),
    ("AllowStdIo::new", re.compile(r"\b(?:(?:futures|futures_util)::io::)?AllowStdIo::new\s*\(")),
    # Globally unambiguous blocking crate calls
    ("tempfile::NamedTempFile", re.compile(r"\btempfile::NamedTempFile::new(?:_in)?\s*\(")),
    ("tempfile::TempDir", re.compile(r"\btempfile::TempDir::new(?:_in)?\s*\(")),
    ("tempfile::tempfile", re.compile(r"\btempfile::tempfile(?:_in)?\s*\(")),
    ("tempfile::Builder", re.compile(r"\btempfile::Builder::new\s*\(")),
    ("fs_err", re.compile(r"\bfs_err::[a-z_][A-Za-z0-9_]*\s*\(")),
    ("fs_err::File", re.compile(r"\bfs_err::File::(?:open|create|create_new|options)\s*\(")),
    ("fs_err::OpenOptions", re.compile(r"\bfs_err::OpenOptions::new\s*\(")),
    ("walkdir::WalkDir", re.compile(r"\bwalkdir::WalkDir::new\s*\(")),
    ("ignore::WalkBuilder", re.compile(r"\bignore::WalkBuilder::new\s*\(")),
    ("reqwest::blocking", re.compile(r"\breqwest::blocking::[A-Za-z_][A-Za-z0-9_:]*\s*\(")),
    ("rusqlite::Connection::open", re.compile(r"\brusqlite::Connection::open[A-Za-z0-9_]*\s*\(")),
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
_ANY_FN_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?(?:async\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_ASYNC_BLOCK_RE = re.compile(r"\basync\s+(?:move\s+)?\{")
_OFF_EXECUTOR_DIRECT_RE = re.compile(
    r"(?:\b(?:spawn_blocking|block_in_place|(?:std::)?thread::(?:spawn|scope)|"
    r"(?:smol::|blocking::)?unblock|async_std::task::spawn_blocking|"
    r"rayon::(?:spawn|join))|\.pool\.run)(?:::<[^>]*>)?\s*\("
)
_GPUI_BG_EXEC_RE = re.compile(
    r"(?:\bbackground_spawn\s*\(|\bbackground_executor\s*\(\s*\)\s*\.\s*spawn\s*\()"
)
_TEST_SUPPORT_CFG_RE = re.compile(
    r'(?<!not\()\bfeature\s*=\s*"(?:test-support|test_support|test_util|test-util|test-utils|test_utils)"'
)
_THREAD_BUILDER_RE = re.compile(r"\b(?:std::)?thread::Builder::new\s*\(")
_METHOD_IDENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)")
_TURBOFISH_RE = re.compile(r"::<[^>]*>")
_MOD_DECL_RE = re.compile(r"\b(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")

_ATTR_OR_BRACE_RE = re.compile(r"[{}#]")
_ATTR_TEST_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*::)*test(?:\s*\(.*\))?$", flags=re.DOTALL)
_ATTR_CFG_RE = re.compile(r"^cfg\s*\((.*)\)\s*$", flags=re.DOTALL)

_TEST_PATH_DIRS: frozenset[str] = frozenset(
    {"tests", "benches", "examples", "testing", "fixtures", "evals", "rustc_fixtures", "testutils"}
)
_TEST_SUPPORT_NAMES: frozenset[str] = frozenset(
    {"tests.rs", "test_support.rs", "test_fixtures.rs", "test_backend.rs"}
)

_USE_STD_FS_MOD_RE = re.compile(r"\buse\s+std::fs(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?\s*;")
_USE_STD_GROUP_RE = re.compile(r"\buse\s+std::\{([^}]+)\}\s*;")
_USE_STD_FS_ITEMS_RE = re.compile(
    r"\buse\s+std::fs::(\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*(?:\s+as\s+[A-Za-z_][A-Za-z0-9_]*)?)\s*;"
)
_USE_STD_THREAD_MOD_RE = re.compile(r"\buse\s+std::thread(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?\s*;")
_USE_STD_THREAD_SLEEP_RE = re.compile(
    r"\buse\s+std::thread::(?:sleep(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?|\{[^}]*\bsleep\b(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?[^}]*\})\s*;"
)
_USE_STD_PROCESS_CMD_RE = re.compile(
    r"\buse\s+std::process::(?:Command(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?|\{[^}]*\bCommand\b(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?[^}]*\})\s*;"
)
_USE_STD_NET_TCP_RE = re.compile(
    r"\buse\s+std::net::(?:TcpStream(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?|\{[^}]*\bTcpStream\b(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?[^}]*\})\s*;"
)

_TOKIO_FILE_IMPORT_RE = re.compile(r"\buse\s+tokio::fs::(?:File\b|\{[^}]*\bFile\b[^}]*\})")
_TOKIO_OPEN_OPTIONS_IMPORT_RE = re.compile(
    r"\buse\s+tokio::fs::(?:OpenOptions\b|\{[^}]*\bOpenOptions\b[^}]*\})"
)
_TOKIO_CMD_IMPORT_RE = re.compile(r"\buse\s+tokio::process::(?:Command\b|\{[^}]*\bCommand\b[^}]*\})")
_TOKIO_TCP_IMPORT_RE = re.compile(r"\buse\s+tokio::net::(?:TcpStream\b|\{[^}]*\bTcpStream\b[^}]*\})")

_DEV_NULL_OPEN_RE = re.compile(r'\s*"(?:/dev/null|NUL)"\s*\)')
_AWAIT_SUFFIX_RE = re.compile(r"\s*(?:\?\s*)?\.await\b")

# PG006 (RUST-STAT-OPEN-DOUBLE-SCAN) patterns and guards
_PG006_METHOD_PROBE_RE = re.compile(
    r"(?P<recv>[A-Za-z_][A-Za-z0-9_.]*(?:\.(?:as_path|as_ref|to_path_buf|clone)\(\s*\))*)\s*\.\s*(?P<method>exists|is_file|is_dir)\s*\(\s*\)"
)
_PG006_FN_PROBE_OPEN_RE = re.compile(
    r"\b(?:(?:(?:std|tokio)::)?fs::|fs_err::(?:tokio::)?)(?P<method>try_exists|exists)\s*\("
)
_PG006_FS_METADATA_OPEN_RE = re.compile(
    r"\b(?:(?:(?:std|tokio)::)?fs::|fs_err::(?:tokio::)?)(?P<method>metadata|symlink_metadata)\s*\("
)
_PG006_GET_METADATA_OPEN_RE = re.compile(r"(?:\.\s*|\b)get_metadata\s*\(")
_PG006_OPEN_CALL_RE = re.compile(
    r"\b(?:(?:(?:(?:std|tokio)::)?fs::|fs_err::(?:tokio::)?)(?P<fs_fn>read_to_string|read_dir|read|metadata|symlink_metadata)"
    r"|(?:(?:(?:std|tokio)::)?fs::|fs_err::(?:tokio::)?)?File::(?P<file_fn>open))\s*\("
)
_PG006_METADATA_RECEIVERS: frozenset[str] = frozenset(
    {"meta", "metadata", "md", "file_type", "ft", "entry", "stat"}
)
_PG006_FS_RECEIVERS: frozenset[str] = frozenset(
    {"fs", "file_system", "filesystem", "executor", "vfs", "os_fs", "local_fs", "real_fs", "disk", "io", "fs_ops"}
)
_PG006_PATH_ARG_WORDS: frozenset[str] = frozenset(
    {"path", "file", "dir", "uri", "root", "target", "entry", "src", "dst", "dest", "filepath", "file_path", "dir_path", "abs_path", "full_path"}
)
_PG006_MUTATION_RE = re.compile(
    r"\b(?:write|write_all|create|create_dir|create_dir_all|create_new|rename|remove_file|remove_dir|remove_dir_all|"
    r"copy|symlink|hard_link|persist|set_permissions|sync_all|sync_data|set_len|truncate|Command::new)\s*\("
    r"|\.\s*(?:output|status|spawn)\s*\("
)
_PG006_IS_SYMLINK_RE = re.compile(r"\.\s*is_symlink\s*\(\s*\)")
_PG006_MODIFIED_RE = re.compile(r"\.\s*modified\s*\(\s*\)")
_PG006_ASSERT_PREFIX_RE = re.compile(r"\b(?:debug_)?assert(?:_eq|_ne)?!\s*\(")
_PG006_EARLY_EXIT_RE = re.compile(r"\b(?:return|continue|break|bail!)\b")
_PG006_METADATA_CHAIN_RE = re.compile(
    r"(?:\.(?:symlink_)?metadata\s*\(|\.(?:file_type)\s*\(|\.is_ok_and\s*\(\s*\|)"
)
_PG006_SIZE_OR_SYMLINK_GUARD_RE = re.compile(r"\.\s*(?:len|is_symlink)\s*\(\s*\)")
_PG006_IS_DIR_CHECK_RE = re.compile(r"\.\s*is_dir\s*\(\s*\)")
_PG006_IS_FILE_CHECK_RE = re.compile(r"\.\s*is_file\s*\(\s*\)")
_PG006_NORM_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")

# PG007 (RUST-SPECULATIVE-BUFFERED-FIRST-MATCH) patterns and guards
_PG007_BUFFERED_RE = re.compile(r"\.\s*(?P<op>buffered|buffer_unordered)\s*\(")
_PG007_DRAIN_CHAIN_RE = re.compile(
    r"\s*\.\s*(?:collect|try_collect|for_each|try_for_each|fold|try_fold)\b"
)
_PG007_CONST_ARG_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*::)*[A-Z][A-Z0-9_]+$")
_PG007_INT_ARG_RE = re.compile(r"^([0-9][0-9_]*)(?:usize|u32|u64|isize|i32|i64)?$")
_PG007_IO_STREAM_RE = re.compile(
    r"\b(?:get_metadata|symlink_metadata|metadata|open|read|read_to_string|read_dir|stat|Command|fetch|request|probe|probes)\b",
    re.IGNORECASE,
)
_PG007_WHILE_SOME_RE = re.compile(r"\bwhile\s+let\s+Some\s*\(")
_PG007_NEXT_AWAIT_BRACE_RE = re.compile(
    r"\s*=\s*(?P<rhs>[^;{]*?)\.(?:try_)?next\s*\(\s*\)\s*\.await\s*\{",
    re.DOTALL,
)
_PG007_IF_RE = re.compile(r"\bif\b")
_PG007_IF_LET_ERR_RE = re.compile(r"\s*let\s+Err\s*\(")
_PG007_SHORT_CIRCUIT_RE = re.compile(r"\b(?:return|break)\b")
_PG007_LET_BINDING_RE = re.compile(
    r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*"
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
    """Return True if `rel_path` matches Rust test/bench/example/test-support path conventions."""
    parts = Path(rel_path.replace("\\", "/")).parts
    if not parts:
        return False
    parent_parts = parts[:-1]
    name = parts[-1]
    if any(
        part in _TEST_PATH_DIRS
        or part == "uv-test"
        or part.endswith(("-test-support", "-test-macro", "-test"))
        for part in parent_parts
    ):
        return True
    if "bin" in parent_parts and name.startswith("test_"):
        return True
    return (
        name in _TEST_SUPPORT_NAMES
        or name.endswith("_tests.rs")
        or name.endswith("_test.rs")
        or name.endswith("_test_support.rs")
    )


def _split_top_level_commas(text: str) -> list[tuple[int, int, str]]:
    """Split `text` on depth-0 commas, returning `(start, end, slice)` spans relative to `text`."""
    out: list[tuple[int, int, str]] = []
    paren = 0
    bracket = 0
    brace = 0
    angle = 0
    start = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "<" and (i + 1 >= n or text[i + 1] not in ("=", "<")):
            angle += 1
        elif ch == ">" and (i == 0 or text[i - 1] not in ("-", "=", ">", "<")) and angle > 0:
            angle -= 1
        elif ch == "," and paren == 0 and bracket == 0 and brace == 0 and angle == 0:
            out.append((start, i, text[start:i]))
            start = i + 1
        i += 1
    if start < n or out:
        tail = text[start:n]
        if tail.strip():
            out.append((start, n, tail))
    return out


def _collect_same_file_off_executor_wrappers(
    masked: str,
    direct_spans: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Propagate off-executor closure exemptions across single-hop same-file helper functions.

    If a function `fn helper(..., f: impl FnOnce(...))` or `fn helper<F: FnOnce(...)>(..., f: F)`
    only references `f` inside already-collected off-executor spans (e.g. `spawn_blocking(f)` or
    `spawn_blocking(move || { ... f(...) ... })`), exempt the `f` argument span at call sites
    in the same file.
    """
    if not direct_spans or "Fn" not in masked:
        return []

    n = len(masked)
    wrappers: list[tuple[str, int, bool]] = []  # (fn_name, arg_index_excl_self, is_method)

    for m in _ANY_FN_RE.finditer(masked):
        fn_name = m.group(1)
        pos = m.end()
        while pos < n and masked[pos] in " \t\r\n":
            pos += 1
        generic_text = ""
        if pos < n and masked[pos] == "<":
            g_start = pos + 1
            depth = 1
            pos += 1
            while pos < n and depth > 0:
                if masked[pos] == "<":
                    depth += 1
                elif masked[pos] == ">":
                    depth -= 1
                pos += 1
            generic_text = masked[g_start : pos - 1]
            while pos < n and masked[pos] in " \t\r\n":
                pos += 1
        if pos >= n or masked[pos] != "(":
            continue
        params_close = find_matching_paren(masked, pos)
        params_text = masked[pos + 1 : params_close]
        body_brace = find_fn_body_brace(masked, params_close + 1)
        if body_brace == -1:
            continue
        sig_tail = masked[params_close + 1 : body_brace]
        body_end = find_matching_brace(masked, body_brace)

        # Find generic type params bounded by Fn/FnOnce/FnMut
        fn_generics: set[str] = set()
        for gm in re.finditer(r"\b([A-Z][A-Za-z0-9_]*)\s*:\s*[^,>]*\bFn(?:Once|Mut)?\b", generic_text):
            fn_generics.add(gm.group(1))
        for wm in re.finditer(r"\b([A-Z][A-Za-z0-9_]*)\s*:\s*[^,{]*\bFn(?:Once|Mut)?\b", sig_tail):
            fn_generics.add(wm.group(1))

        raw_params = _split_top_level_commas(params_text)
        is_method = False
        arg_idx = 0
        closure_params: list[tuple[int, str]] = []
        for idx, (_, _, raw_p) in enumerate(raw_params):
            p = raw_p.strip()
            if not p:
                continue
            if idx == 0 and re.match(r"^(?:&(?:'[A-Za-z_][A-Za-z0-9_]*\s+)?(?:mut\s+)?)?(?:mut\s+)?self\b", p):
                is_method = True
                continue
            if ":" in p:
                lhs, rhs = p.split(":", 1)
                pm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", lhs.strip())
                if pm:
                    pname = pm.group(1)
                    rhs_s = rhs.strip()
                    is_closure_type = bool(
                        re.search(r"\b(?:impl|dyn)\b[^,)]*\bFn(?:Once|Mut)?\b", rhs_s)
                    ) or any(re.search(rf"\b{re.escape(g)}\b", rhs_s) for g in fn_generics)
                    if is_closure_type:
                        closure_params.append((arg_idx, pname))
            arg_idx += 1

        if not closure_params:
            continue

        body_slice = masked[body_brace + 1 : body_end]
        for c_arg_idx, pname in closure_params:
            use_pat = re.compile(rf"(?<!\.)(?<!::)\b{re.escape(pname)}\b(?!\s*:)")
            uses = [body_brace + 1 + um.start() for um in use_pat.finditer(body_slice)]
            if uses and all(_in_any_span(u, direct_spans) for u in uses):
                wrappers.append((fn_name, c_arg_idx, is_method))

    if not wrappers:
        return []

    extra_spans: list[tuple[int, int]] = []
    for fn_name, c_arg_idx, is_method in wrappers:
        if is_method:
            call_re = re.compile(rf"\.\s*{re.escape(fn_name)}(?:::<[^>]*>)?\s*\(")
        else:
            call_re = re.compile(rf"(?<!\.)\b{re.escape(fn_name)}(?:::<[^>]*>)?\s*\(")
        for cm in call_re.finditer(masked):
            if not is_method:
                prefix = masked[max(0, cm.start() - 12) : cm.start()]
                if re.search(r"\bfn\s+$", prefix):
                    continue
            open_p = cm.end() - 1
            close_p = find_matching_paren(masked, open_p)
            args_text = masked[open_p + 1 : close_p]
            args = _split_top_level_commas(args_text)
            if c_arg_idx < len(args):
                a_start, a_end, _ = args[c_arg_idx]
                extra_spans.append((open_p + 1 + a_start, open_p + 1 + a_end))

    return extra_spans


def _collect_off_executor_spans(masked: str) -> list[tuple[int, int]]:
    """Collect call spans for closures executed off the async executor thread.

    Covers:
      - `spawn_blocking(...)` / `tokio::task::spawn_blocking(...)`
      - `block_in_place(...)` / `tokio::task::block_in_place(...)`
      - `std::thread::spawn(...)` / `thread::spawn(...)`
      - `std::thread::scope(...)` / `thread::scope(...)`
      - `std::thread::Builder::new()...spawn(...)` / `thread::Builder::new()...spawn(...)`
      - Single-hop same-file wrapper helpers whose closure parameter is only used off-executor
    """
    spans: list[tuple[int, int]] = []
    n = len(masked)

    for m in _OFF_EXECUTOR_DIRECT_RE.finditer(masked):
        open_paren = m.end() - 1
        close_paren = find_matching_paren(masked, open_paren)
        spans.append((m.start(), close_paren + 1))

    if "Builder::new" in masked:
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

    if spans:
        spans.extend(_collect_same_file_off_executor_wrappers(masked, spans))
    return spans


def _item_span_after_attr(
    masked: str,
    attr_start: int,
    attr_end: int,
    *,
    in_brace_block: bool = False,
) -> tuple[int, int] | None:
    """Advance from the end of an outer attribute past stacked attributes to the attached item's span.

    Tracks `(`, `[`, `<` depths so `;` inside array types (`[u8; 4]`) or `,` inside
    parameter/generic lists do not terminate early. When `in_brace_block` is True
    (inside a struct/enum/match/mod `{ ... }`), a depth-0 `,` (outside `where` clauses)
    or `}` terminates the item cleanly without leaking onto subsequent items.
    """
    n = len(masked)
    pos = attr_end
    paren_depth = 0
    bracket_depth = 0
    angle_depth = 0
    saw_where = False

    while pos < n:
        ch = masked[pos]
        if paren_depth == 0 and bracket_depth == 0 and angle_depth == 0:
            if ch == "#":
                j = pos + 1
                while j < n and masked[j] in " \t\r\n":
                    j += 1
                if j < n and masked[j] == "[":
                    pos = find_matching_bracket(masked, j) + 1
                    continue
            if ch == "w" and masked[pos : pos + 5] == "where":
                prev_ok = pos == 0 or not (masked[pos - 1].isalnum() or masked[pos - 1] == "_")
                next_ok = pos + 5 >= n or not (masked[pos + 5].isalnum() or masked[pos + 5] == "_")
                if prev_ok and next_ok:
                    saw_where = True
                    pos += 5
                    continue
            if ch == "{":
                end = find_matching_brace(masked, pos)
                return (attr_start, end + 1)
            if ch == ";":
                return (attr_start, pos + 1)
            if in_brace_block:
                if ch == "," and not saw_where:
                    return (attr_start, pos + 1)
                if ch == "}":
                    return (attr_start, pos)

        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "<" and (pos + 1 >= n or masked[pos + 1] not in ("=", "<")):
            angle_depth += 1
        elif ch == ">" and (pos == 0 or masked[pos - 1] not in ("-", "=", ">", "<")) and angle_depth > 0:
            angle_depth -= 1
        pos += 1
    return None


def _collect_attribute_scopes(
    source: str,
    masked: str,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, str]]]:
    """Scan outer (`#[...]`) and inner (`#![...]`) attributes to collect test and `cfg(...)` spans.

    Uses a C-level `{`/`}`/`#` scan with an $O(N)$ brace stack and checks `raw_attr` against
    `test` / `cfg(...)` before computing item spans or matching closing braces.
    """
    if "#" not in masked:
        return [], []
    explicit_test_spans: list[tuple[int, int]] = []
    cfg_spans: list[tuple[int, int, str]] = []
    n = len(masked)
    track_inner_stack = "#!" in masked
    open_braces: list[int] = []
    brace_depth = 0
    brace_close_cache: dict[int, int] = {}
    skip_until = 0

    for m in _ATTR_OR_BRACE_RE.finditer(masked):
        i = m.start()
        if i < skip_until:
            continue
        ch = masked[i]
        if ch == "{":
            brace_depth += 1
            if track_inner_stack:
                open_braces.append(i)
            continue
        if ch == "}":
            if brace_depth > 0:
                brace_depth -= 1
            if track_inner_stack and open_braces:
                open_braces.pop()
            continue

        # ch == "#"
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
            skip_until = close_b + 1
            raw_attr = source[j + 1 : close_b].strip()
            is_test_attr = bool(_ATTR_TEST_RE.match(raw_attr))
            cfg_m = None if is_test_attr else _ATTR_CFG_RE.match(raw_attr)
            if not is_test_attr and not cfg_m:
                continue

            if is_inner:
                if track_inner_stack and open_braces:
                    open_pos = open_braces[-1]
                    close_pos = brace_close_cache.get(open_pos)
                    if close_pos is None:
                        close_pos = find_matching_brace(masked, open_pos)
                        brace_close_cache[open_pos] = close_pos
                    span: tuple[int, int] | None = (open_pos, close_pos + 1)
                elif brace_depth > 0:
                    # Fallback for rare whitespace `# ! [` inner attribute
                    span = (0, n)
                else:
                    span = (0, n)
            else:
                span = _item_span_after_attr(
                    masked, i, close_b + 1, in_brace_block=(brace_depth > 0)
                )

            if span:
                if is_test_attr:
                    explicit_test_spans.append(span)
                elif cfg_m:
                    cfg_spans.append((span[0], span[1], cfg_m.group(1).strip()))

    return explicit_test_spans, cfg_spans


def _in_any_span(offset: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= offset < end for start, end in spans)


def _enclosing_cfg_stack(offset: int, cfg_spans: list[tuple[int, int, str]]) -> tuple[str, ...]:
    return tuple(expr for start, end, expr in cfg_spans if start <= offset < end)


def _collect_imported_blocking_patterns(masked: str) -> list[tuple[str, re.Pattern[str]]]:
    """Track file-level `use std::{fs, thread}`, `use std::fs::{File, OpenOptions, ...}`,
    `use std::process::Command`, `use std::net::TcpStream`, and `use std::thread::sleep` imports.
    """
    extra: list[tuple[str, re.Pattern[str]]] = []
    seen_labels: set[str] = set()

    has_tokio_file = bool(_TOKIO_FILE_IMPORT_RE.search(masked))
    has_tokio_open_options = bool(_TOKIO_OPEN_OPTIONS_IMPORT_RE.search(masked))
    has_tokio_cmd = bool(_TOKIO_CMD_IMPORT_RE.search(masked))
    has_tokio_tcp = bool(_TOKIO_TCP_IMPORT_RE.search(masked))

    def _add_fs_mod_alias(alias: str) -> None:
        key = f"use:{alias}::"
        if key in seen_labels:
            return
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
        extra.append(
            (
                f"std::fs::OpenOptions (via `{alias}`)",
                re.compile(rf"(?<!::)\b{re.escape(alias)}::OpenOptions::new\s*\("),
            )
        )

    def _add_thread_mod_alias(alias: str) -> None:
        key = f"use_thread:{alias}::"
        if key in seen_labels:
            return
        seen_labels.add(key)
        extra.append(
            (
                f"std::thread::sleep (via `{alias}`)",
                re.compile(rf"(?<!::)\b{re.escape(alias)}::sleep\s*\("),
            )
        )

    for m in _USE_STD_FS_MOD_RE.finditer(masked):
        _add_fs_mod_alias(m.group(1) or "fs")

    for m in _USE_STD_THREAD_MOD_RE.finditer(masked):
        _add_thread_mod_alias(m.group(1) or "thread")

    for m in _USE_STD_GROUP_RE.finditer(masked):
        for raw_part in m.group(1).split(","):
            part = raw_part.strip()
            as_m = re.match(r"^(fs|thread)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?$", part)
            if not as_m:
                continue
            orig, alias = as_m.group(1), as_m.group(2) or as_m.group(1)
            if orig == "fs":
                _add_fs_mod_alias(alias)
            elif orig == "thread":
                _add_thread_mod_alias(alias)

    for m in _USE_STD_FS_ITEMS_RE.finditer(masked):
        raw_items = m.group(1).strip()
        if raw_items.startswith("{") and raw_items.endswith("}"):
            parts = [p.strip() for p in raw_items[1:-1].split(",") if p.strip()]
        else:
            parts = [raw_items]
        for part in parts:
            as_m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?$", part)
            if not as_m:
                continue
            orig, alias = as_m.group(1), as_m.group(2) or as_m.group(1)
            if orig == "self":
                _add_fs_mod_alias(alias if alias != "self" else "fs")
                continue
            if orig == "File":
                if alias == "File" and has_tokio_file:
                    continue
                key = f"use_file:{alias}"
                if key not in seen_labels:
                    seen_labels.add(key)
                    extra.append(
                        (
                            f"std::fs::File (via `{alias}`)",
                            re.compile(rf"(?<!::)\b{re.escape(alias)}::(?:open|create|create_new|options)\s*\("),
                        )
                    )
                continue
            if orig == "OpenOptions":
                if alias == "OpenOptions" and has_tokio_open_options:
                    continue
                key = f"use_open_options:{alias}"
                if key not in seen_labels:
                    seen_labels.add(key)
                    extra.append(
                        (
                            f"std::fs::OpenOptions (via `{alias}`)",
                            re.compile(rf"(?<!::)\b{re.escape(alias)}::new\s*\("),
                        )
                    )
                continue
            if orig[0].islower():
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

    for m in _USE_STD_PROCESS_CMD_RE.finditer(masked):
        alias = m.group(1) or m.group(2) or "Command"
        if alias == "Command" and has_tokio_cmd:
            continue
        key = f"use_cmd:{alias}"
        if key not in seen_labels:
            seen_labels.add(key)
            extra.append(
                (
                    f"std::process::Command (via `{alias}`)",
                    re.compile(rf"(?<!::)\b{re.escape(alias)}::new\s*\("),
                )
            )

    for m in _USE_STD_NET_TCP_RE.finditer(masked):
        alias = m.group(1) or m.group(2) or "TcpStream"
        if alias == "TcpStream" and has_tokio_tcp:
            continue
        key = f"use_tcp:{alias}"
        if key not in seen_labels:
            seen_labels.add(key)
            extra.append(
                (
                    f"std::net::TcpStream::connect (via `{alias}`)",
                    re.compile(rf"(?<!::)\b{re.escape(alias)}::connect\s*\("),
                )
            )

    return extra


def _collect_nested_sync_fn_spans(masked: str, body_start: int, body_end: int) -> list[tuple[int, int]]:
    """Find synchronous `fn` bodies defined inside an async scope so they are not treated as async."""
    sub = masked[body_start : body_end + 1]
    if "fn " not in sub:
        return []
    spans: list[tuple[int, int]] = []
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


def _is_tokio_converted_open_options(masked: str, match_start: int, scope_end: int) -> bool:
    """Return True if an `OpenOptions::new()` is converted to `tokio::fs::OpenOptions`."""
    prefix = masked[max(0, match_start - 48) : match_start]
    if re.search(r"(?:tokio::fs::)?OpenOptions::(?:from|from_std)\s*\(\s*$", prefix):
        return True
    # Check `let [mut] <var> = ...OpenOptions::new()` followed by `tokio::fs::OpenOptions::from(<var>)`
    let_m = re.search(r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*$", prefix)
    if let_m:
        var = let_m.group(1)
        rest = masked[match_start : scope_end + 1]
        if re.search(
            rf"\b(?:tokio::fs::)?OpenOptions::(?:from|from_std)\s*\(\s*{re.escape(var)}\s*\)",
            rest,
        ):
            return True
    return False


def _is_dev_null_file_open(source: str, match_text: str, open_paren_offset: int) -> bool:
    """Return True for `File::open("/dev/null")` or `File::open("NUL")`."""
    if not match_text.rstrip("(").rstrip().endswith("::open"):
        return False
    return bool(_DEV_NULL_OPEN_RE.match(source, open_paren_offset + 1))


def _collect_gpui_background_spans(masked: str) -> list[tuple[int, int]]:
    """Collect call spans for GPUI `background_spawn(async ...)` / `background_executor().spawn(async ...)`."""
    if "background_" not in masked:
        return []
    spans: list[tuple[int, int]] = []
    for m in _GPUI_BG_EXEC_RE.finditer(masked):
        open_p = m.end() - 1
        close_p = find_matching_paren(masked, open_p)
        if close_p > open_p and "async" in masked[open_p + 1 : close_p]:
            spans.append((m.start(), close_p + 1))
    return spans


def _is_nonblocking_command_spawn(
    masked: str,
    abs_off: int,
    abs_end: int,
    body_end: int,
) -> bool:
    """Return True if `Command::new(...)` only invokes non-blocking `.spawn()` (not `.output()`/`.status()`)."""
    open_p = abs_end - 1
    close_p = find_matching_paren(masked, open_p)
    if close_p <= open_p:
        return False

    # Case 1: direct method chain up to next depth-0 semicolon
    pos = close_p + 1
    n = min(len(masked), body_end + 1)
    p_depth = 0
    b_depth = 0
    while pos < n:
        ch = masked[pos]
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "{":
            b_depth += 1
        elif ch == "}":
            if b_depth == 0:
                break
            b_depth -= 1
        elif ch == ";" and p_depth == 0 and b_depth == 0:
            break
        pos += 1
    chain = masked[close_p + 1 : pos]
    if re.search(r"\.\s*spawn\s*\(", chain) and not re.search(
        r"\.\s*(?:output|status)\s*\(", chain
    ):
        return True

    # Case 2: bound variable (`let mut cmd = Command::new(...); ... cmd.spawn()`)
    prefix = masked[max(0, abs_off - 48) : abs_off]
    let_m = re.search(r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*$", prefix)
    if let_m:
        var = let_m.group(1)
        rest = masked[close_p + 1 : body_end + 1]
        has_spawn = bool(re.search(rf"\b{re.escape(var)}\b[^;]*\.\s*spawn\s*\(", rest))
        has_blocking_wait = bool(
            re.search(rf"\b{re.escape(var)}\b[^;]*\.\s*(?:output|status)\s*\(", rest)
        )
        if has_spawn and not has_blocking_wait:
            return True
    return False


def _is_metadata_or_filetype_receiver(
    masked: str,
    lines: list[str],
    abs_off: int,
    line_no: int,
) -> bool:
    """Return True if `.is_file()` / `.is_dir()` at `abs_off` is called on Metadata/FileType rather than Path."""
    prefix = masked[max(0, abs_off - 96) : abs_off].rstrip()
    m = re.search(
        r"([A-Za-z_][A-Za-z0-9_.]*(?:\.(?:as_path|as_ref|to_path_buf|clone)\(\s*\))*)$",
        prefix,
    )
    if m:
        norm = _normalize_pg006_path(m.group(1))
        if norm:
            last_seg = norm.rsplit(".", 1)[-1].lower()
            if (
                last_seg in _PG006_METADATA_RECEIVERS
                or "metadata" in last_seg
                or "file_type" in last_seg
            ):
                return True
    if 1 <= line_no <= len(lines) and _PG006_METADATA_CHAIN_RE.search(lines[line_no - 1]):
        return True
    return False


def _normalize_pg006_path(expr: str) -> str | None:
    """Normalize a Rust path expression for PG006 equality matching."""
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    s = re.sub(r"^&(?:mut\s+)?", "", s).strip()
    while True:
        new_s = re.sub(r"\.(?:uri|as_path|as_ref|to_path_buf|clone)\s*\(\s*\)\s*$", "", s).strip()
        if new_s == s:
            break
        s = new_s
    if not _PG006_NORM_PATH_RE.match(s):
        return None
    return s


def _normalize_pg006_stem(expr: str) -> str | None:
    """Normalize a path expression down to a shared stem for redundant metadata double-stat detection."""
    norm = _normalize_pg006_path(expr)
    if not norm:
        return None
    stem = norm
    if stem.endswith("_uri") and len(stem) > 4:
        stem = stem[:-4]
    elif stem.endswith("_path") and len(stem) > 5:
        stem = stem[:-5]
    return stem


def _extract_first_call_arg(masked: str, open_paren: int) -> tuple[str, int] | None:
    """Return `(first_arg_text, close_paren)` for a call starting at `open_paren`."""
    close_p = find_matching_paren(masked, open_paren)
    if close_p <= open_paren:
        return None
    inner = masked[open_paren + 1 : close_p]
    parts = _split_top_level_commas(inner)
    if not parts:
        return None
    return parts[0][2], close_p


def _positive_exists_early_exit_end(
    masked: str,
    probe_start: int,
    probe_end: int,
    scope_end: int,
) -> int | None:
    """Guard (a): return the closing brace offset of `if path.exists() { ... return|continue|break|bail! ... }`
    so opens *after* that early-exit block are skipped while opens *inside* the `if` body still trigger.
    """
    prefix = masked[max(0, probe_start - 32) : probe_start]
    if not re.search(r"\bif\s+$", prefix):
        return None
    if re.search(r"!\s*$", prefix):
        return None
    pos = probe_end
    n = min(len(masked), scope_end + 1)
    while pos < n and masked[pos] not in "{;":
        pos += 1
    if pos >= n or masked[pos] != "{":
        return None
    close_b = find_matching_brace(masked, pos)
    if_body = masked[pos + 1 : close_b]
    if _PG006_EARLY_EXIT_RE.search(if_body):
        return close_b
    return None


def _pg006_remediation_hint(probe_label: str, between: str = "") -> str:
    """Return tailored remediation guidance for PG006 findings."""
    if probe_label == ".is_dir()" or (
        probe_label.startswith("fs::") and _PG006_IS_DIR_CHECK_RE.search(between)
    ):
        return "open/read directly and handle ErrorKind::NotFound | ErrorKind::NotADirectory"
    if probe_label == ".is_file()" or (
        probe_label.startswith("fs::") and _PG006_IS_FILE_CHECK_RE.search(between)
    ):
        return "open/read directly and handle ErrorKind::NotFound | ErrorKind::IsADirectory"
    return "open/read directly and handle ErrorKind::NotFound"


def _in_assert_macro(masked: str, pos: int) -> bool:
    """Return True if `pos` sits inside an `assert!(...)` or `debug_assert!(...)` macro call."""
    prefix = masked[max(0, pos - 64) : pos]
    for m in _PG006_ASSERT_PREFIX_RE.finditer(prefix):
        tail = prefix[m.end() :]
        if tail.count("(") >= tail.count(")"):
            return True
    return False


def _extract_get_metadata_receiver(masked: str, abs_start: int) -> str:
    """Extract normalized receiver expression before `.get_metadata(` (empty if free call)."""
    prefix = masked[max(0, abs_start - 96) : abs_start].rstrip()
    m = re.search(r"([A-Za-z_][A-Za-z0-9_.]*)$", prefix)
    return m.group(1) if m else ""


def _is_fs_get_metadata(recv: str, norm_arg: str) -> bool:
    """Return True if `<recv>.get_metadata(<norm_arg>)` looks like a filesystem stat rather than a domain lookup."""
    if recv:
        r_last = recv.rsplit(".", 1)[-1].lower()
        if (
            r_last in _PG006_FS_RECEIVERS
            or r_last.endswith(("_fs", "filesystem", "file_system", "executor"))
        ):
            return True
    a_last = norm_arg.rsplit(".", 1)[-1].lower()
    if (
        a_last in _PG006_PATH_ARG_WORDS
        or a_last.endswith(("_path", "_file", "_dir", "_uri", "_root"))
        or a_last.startswith(("path_", "file_", "dir_"))
    ):
        return True
    return False


def _has_var_rebind(between: str, norm_path: str) -> bool:
    """Return True if the root variable of `norm_path` is shadowed (`let x =`) or reassigned (`x =`) in `between`."""
    root_var = norm_path.split(".", 1)[0]
    if not root_var or root_var == "self":
        return False
    if re.search(rf"\blet\s+(?:mut\s+)?{re.escape(root_var)}\b", between):
        return True
    if re.search(rf"(?<!\.)\b{re.escape(root_var)}\s*=(?!=)", between):
        return True
    return False


def _if_branch_else_span(
    masked: str,
    probe_start: int,
    probe_end: int,
    scope_end: int,
) -> tuple[int, int] | None:
    """Return `(else_start, else_end)` if a non-negated probe guards an `if { ... } else ... { ... }`."""
    prefix = masked[max(0, probe_start - 48) : probe_start]
    if not re.search(r"\bif\s+(?:[^;{}!]*)$", prefix):
        return None
    if re.search(r"!\s*$", prefix):
        return None
    n = min(len(masked), scope_end + 1)
    pos = probe_end
    while pos < n and masked[pos] not in "{;":
        pos += 1
    if pos >= n or masked[pos] != "{":
        return None
    if_close = find_matching_brace(masked, pos)
    cur = if_close + 1
    while cur < n and masked[cur] in " \t\r\n":
        cur += 1
    if masked[cur : cur + 4] != "else" or (cur + 4 < n and (masked[cur + 4].isalnum() or masked[cur + 4] == "_")):
        return None
    else_start = cur
    # Walk chained `else if ... { ... } else { ... }`
    end_pos = cur
    while cur < n:
        if masked[cur : cur + 4] == "else" and (
            cur + 4 >= n or not (masked[cur + 4].isalnum() or masked[cur + 4] == "_")
        ):
            cur += 4
            while cur < n and masked[cur] not in "{;":
                cur += 1
            if cur >= n or masked[cur] != "{":
                break
            blk_close = find_matching_brace(masked, cur)
            end_pos = blk_close + 1
            cur = end_pos
            while cur < n and masked[cur] in " \t\r\n":
                cur += 1
        else:
            break
    if end_pos > else_start:
        return (else_start, end_pos)
    return None


def _scan_pg006_double_scans(
    source: str,
    masked: str,
    rel_path: str,
    lines: list[str],
    is_strictly_test_only: Any,
    allow_in_cfg_test: bool,
    cfg_spans: list[tuple[int, int, str]],
    force_heuristic_cfg: bool = False,
) -> list[Finding]:
    """PG006: detect intra-function stat-then-open double-scans and redundant metadata double-stats."""
    has_stat_token = (
        "exists" in masked
        or "is_file" in masked
        or "is_dir" in masked
        or "metadata" in masked
    )
    if not has_stat_token:
        return []
    has_followup_token = (
        "read" in masked
        or "open" in masked
        or "metadata" in masked
    )
    if not has_followup_token:
        return []

    out: list[Finding] = []
    seen: set[tuple[int, str]] = set()
    joint_cfg_cache: dict[tuple[str, ...], bool] = {}

    def _cfg_pair_satisfiable(off1: int, off2: int) -> bool:
        if not cfg_spans:
            return True
        s1 = _enclosing_cfg_stack(off1, cfg_spans)
        s2 = _enclosing_cfg_stack(off2, cfg_spans)
        if not s1 and not s2:
            return True
        if s1 == s2:
            return True
        key = s1 + s2
        if key not in joint_cfg_cache:
            joint_cfg_cache[key] = check_joint_satisfiable(
                key, force_heuristic=force_heuristic_cfg
            ).satisfiable
        return joint_cfg_cache[key]

    def _snippet(line_no: int) -> str:
        if 1 <= line_no <= len(lines):
            return lines[line_no - 1].strip()
        return ""

    for fn_m in _ANY_FN_RE.finditer(masked):
        if allow_in_cfg_test and is_strictly_test_only(fn_m.start()):
            continue
        brace_pos = find_fn_body_brace(masked, fn_m.end())
        if brace_pos == -1:
            continue
        body_end = find_matching_brace(masked, brace_pos)
        body = masked[brace_pos : body_end + 1]

        if (
            "exists" not in body
            and "is_file" not in body
            and "is_dir" not in body
            and "metadata" not in body
        ):
            continue
        if "read" not in body and "open" not in body and "metadata" not in body:
            continue

        # 1) Collect classic existence/type probes:
        #    (abs_start, abs_end, line_no, norm_path, probe_label, early_exit_end, else_span)
        probes: list[tuple[int, int, int, str, str, int | None, tuple[int, int] | None]] = []
        if "exists" in body or "is_file" in body or "is_dir" in body:
            for pm in _PG006_METHOD_PROBE_RE.finditer(body):
                abs_start = brace_pos + pm.start()
                abs_end = brace_pos + pm.end()
                if allow_in_cfg_test and is_strictly_test_only(abs_start):
                    continue
                if _in_assert_macro(masked, abs_start):
                    continue
                recv = pm.group("recv")
                method = pm.group("method")
                norm = _normalize_pg006_path(recv)
                if not norm:
                    continue
                # Guard (c): Metadata / FileType receiver guard
                last_seg = norm.rsplit(".", 1)[-1].lower()
                if (
                    last_seg in _PG006_METADATA_RECEIVERS
                    or "metadata" in last_seg
                    or "file_type" in last_seg
                ):
                    continue
                line_no, _ = offset_to_line_col(source, abs_start)
                line_txt = _snippet(line_no)
                if _PG006_METADATA_CHAIN_RE.search(line_txt):
                    continue
                early_exit_end = _positive_exists_early_exit_end(masked, abs_start, abs_end, body_end)
                else_span = (
                    _if_branch_else_span(masked, abs_start, abs_end, body_end)
                    if method in ("is_file", "is_dir")
                    else None
                )
                probes.append((abs_start, abs_end, line_no, norm, f".{method}()", early_exit_end, else_span))

            for pm in _PG006_FN_PROBE_OPEN_RE.finditer(body):
                abs_start = brace_pos + pm.start()
                if allow_in_cfg_test and is_strictly_test_only(abs_start):
                    continue
                if _in_assert_macro(masked, abs_start):
                    continue
                extracted = _extract_first_call_arg(masked, brace_pos + pm.end() - 1)
                if not extracted:
                    continue
                arg_text, close_p = extracted
                norm = _normalize_pg006_path(arg_text)
                if not norm:
                    continue
                abs_end = close_p + 1
                early_exit_end = _positive_exists_early_exit_end(masked, abs_start, abs_end, body_end)
                line_no, _ = offset_to_line_col(source, abs_start)
                probes.append(
                    (abs_start, abs_end, line_no, norm, f"fs::{pm.group('method')}()", early_exit_end, None)
                )

        # 2) Collect fs::metadata / fs::symlink_metadata and FS-like get_metadata calls:
        #    (abs_start, abs_end, line_no, norm_path, stem, label, is_fs_meta, recv)
        meta_calls: list[tuple[int, int, int, str, str, str, bool, str]] = []
        if "metadata" in body:
            for mm in _PG006_FS_METADATA_OPEN_RE.finditer(body):
                abs_start = brace_pos + mm.start()
                if allow_in_cfg_test and is_strictly_test_only(abs_start):
                    continue
                if _in_assert_macro(masked, abs_start):
                    continue
                extracted = _extract_first_call_arg(masked, brace_pos + mm.end() - 1)
                if not extracted:
                    continue
                arg_text, close_p = extracted
                norm = _normalize_pg006_path(arg_text)
                stem = _normalize_pg006_stem(arg_text)
                if not norm or not stem:
                    continue
                line_no, _ = offset_to_line_col(source, abs_start)
                meta_calls.append(
                    (abs_start, close_p + 1, line_no, norm, stem, f"fs::{mm.group('method')}()", True, "")
                )

            for gm in _PG006_GET_METADATA_OPEN_RE.finditer(body):
                abs_start = brace_pos + gm.start()
                if allow_in_cfg_test and is_strictly_test_only(abs_start):
                    continue
                if _in_assert_macro(masked, abs_start):
                    continue
                extracted = _extract_first_call_arg(masked, brace_pos + gm.end() - 1)
                if not extracted:
                    continue
                arg_text, close_p = extracted
                norm = _normalize_pg006_path(arg_text)
                stem = _normalize_pg006_stem(arg_text)
                if not norm or not stem:
                    continue
                recv = _extract_get_metadata_receiver(masked, abs_start)
                if not _is_fs_get_metadata(recv, norm):
                    continue
                line_no, _ = offset_to_line_col(source, abs_start)
                meta_calls.append(
                    (abs_start, close_p + 1, line_no, norm, stem, "get_metadata()", False, recv)
                )

        # 3) Collect candidate opens/reads: (abs_start, line_no, norm_path, open_label)
        opens: list[tuple[int, int, str, str]] = []
        if "read" in body or "open" in body or "metadata" in body:
            for om in _PG006_OPEN_CALL_RE.finditer(body):
                abs_start = brace_pos + om.start()
                extracted = _extract_first_call_arg(masked, brace_pos + om.end() - 1)
                if not extracted:
                    continue
                arg_text, _ = extracted
                norm = _normalize_pg006_path(arg_text)
                if not norm:
                    continue
                line_no, _ = offset_to_line_col(source, abs_start)
                op_name = om.group("fs_fn") or f"File::{om.group('file_fn')}"
                opens.append((abs_start, line_no, norm, op_name))

        # Pattern A: exists/is_file/is_dir/try_exists -> open/read/metadata (<= 15 lines)
        if probes and opens:
            for p_start, p_end, p_line, p_path, p_label, early_exit_end, else_span in probes:
                if (p_line, p_path) in seen:
                    continue
                for o_start, o_line, o_path, o_label in opens:
                    if o_start <= p_end:
                        continue
                    if o_path != p_path:
                        continue
                    if o_line - p_line > 15:
                        continue
                    if early_exit_end is not None and o_start > early_exit_end:
                        continue
                    if else_span is not None and else_span[0] <= o_start < else_span[1]:
                        continue
                    if not _cfg_pair_satisfiable(p_start, o_start):
                        continue
                    between = masked[p_end:o_start]
                    if _PG006_MUTATION_RE.search(between) or _has_var_rebind(between, p_path):
                        break
                    seen.add((p_line, p_path))
                    _, p_col = offset_to_line_col(source, p_start)
                    hint = _pg006_remediation_hint(p_label, between)
                    out.append(
                        Finding(
                            rule_id=RULE_STAT_OPEN_DOUBLE_SCAN,
                            severity="warning",
                            file=rel_path,
                            line=p_line,
                            column=p_col,
                            message=(
                                f"TOCTOU stat-then-open double-scan on `{p_path}`: "
                                f"`{p_label}` followed by `{o_label}` at line {o_line} "
                                f"({hint})"
                            ),
                            snippet=_snippet(p_line),
                            in_cfg_test=False,
                        )
                    )
                    break

        # Pattern B: unguarded fs::metadata / fs::symlink_metadata -> read/open (<= 15 lines)
        if meta_calls and opens:
            for m_start, m_end, m_line, m_norm, _m_stem, m_label, is_fs_meta, _m_recv in meta_calls:
                if not is_fs_meta:
                    continue
                if (m_line, m_norm) in seen:
                    continue
                for o_start, o_line, o_path, o_label in opens:
                    if o_label in ("metadata", "symlink_metadata"):
                        continue
                    if o_start <= m_end:
                        continue
                    if o_path != m_norm:
                        continue
                    if o_line - m_line > 15:
                        continue
                    if not _cfg_pair_satisfiable(m_start, o_start):
                        continue
                    between = masked[m_end:o_start]
                    if _PG006_MUTATION_RE.search(between) or _has_var_rebind(between, m_norm):
                        break
                    # Skip intentional size-cap (.len()), symlink security (.is_symlink()), or mtime cache early-return guards
                    if _PG006_SIZE_OR_SYMLINK_GUARD_RE.search(between):
                        continue
                    if _PG006_MODIFIED_RE.search(between) and _PG006_EARLY_EXIT_RE.search(between):
                        continue
                    seen.add((m_line, m_norm))
                    _, m_col = offset_to_line_col(source, m_start)
                    hint = _pg006_remediation_hint(m_label, between)
                    out.append(
                        Finding(
                            rule_id=RULE_STAT_OPEN_DOUBLE_SCAN,
                            severity="warning",
                            file=rel_path,
                            line=m_line,
                            column=m_col,
                            message=(
                                f"Unguarded metadata-then-open double-scan on `{m_norm}`: "
                                f"`{m_label}` followed by `{o_label}` at line {o_line} "
                                f"({hint})"
                            ),
                            snippet=_snippet(m_line),
                            in_cfg_test=False,
                        )
                    )
                    break

        # Pattern C: redundant get_metadata / fs::metadata double-stat on same stem (<= 25 lines)
        if len(meta_calls) >= 2:
            meta_calls.sort(key=lambda item: item[0])
            for idx, (m1_start, m1_end, m1_line, m1_norm, m1_stem, m1_label, m1_is_fs, m1_recv) in enumerate(meta_calls):
                if (m1_line, m1_norm) in seen or (m1_line, m1_stem) in seen:
                    continue
                for m2_start, _m2_end, m2_line, m2_norm, m2_stem, m2_label, m2_is_fs, m2_recv in meta_calls[idx + 1 :]:
                    if m2_start <= m1_end:
                        continue
                    if m2_line - m1_line > 25:
                        break
                    if m2_stem != m1_stem:
                        continue
                    # Require matching receiver identity for `.get_metadata()` pairs
                    if (not m1_is_fs) and (not m2_is_fs) and m1_recv != m2_recv:
                        continue
                    if not _cfg_pair_satisfiable(m1_start, m2_start):
                        continue
                    between = masked[m1_end:m2_start]
                    between_after_m1 = re.sub(r"^\s*\.await\b", "", between)
                    # Strip read-only `get_metadata(...).await` calls so an intervening metadata
                    # probe on a sibling path (e.g. `.git/HEAD`) does not hide a double-stat.
                    if (not m1_is_fs) and ".await" in between_after_m1:
                        between_after_m1 = re.sub(
                            r"get_metadata\s*\([^;]*?\)\s*\.await\b",
                            "",
                            between_after_m1,
                            flags=re.DOTALL,
                        )
                    if (
                        ".await" in between_after_m1
                        or _PG006_MUTATION_RE.search(between)
                        or _has_var_rebind(between, m1_norm)
                    ):
                        break
                    # Never flag `symlink_metadata(p)` -> `metadata(p)` when `is_symlink()` appears between them
                    if (
                        m1_label == "fs::symlink_metadata()"
                        and m2_label == "fs::metadata()"
                        and _PG006_IS_SYMLINK_RE.search(between)
                    ):
                        continue
                    seen.add((m1_line, m1_norm))
                    seen.add((m1_line, m1_stem))
                    _, m1_col = offset_to_line_col(source, m1_start)
                    out.append(
                        Finding(
                            rule_id=RULE_STAT_OPEN_DOUBLE_SCAN,
                            severity="warning",
                            file=rel_path,
                            line=m1_line,
                            column=m1_col,
                            message=(
                                f"Redundant metadata double-stat on `{m1_stem}`: "
                                f"`{m1_label}` (`{m1_norm}`) followed by `{m2_label}` (`{m2_norm}`) "
                                f"at line {m2_line} (reuse the earlier metadata result instead of re-statting)"
                            ),
                            snippet=_snippet(m1_line),
                            in_cfg_test=False,
                        )
                    )
                    break

    return out


def _is_large_or_const_buffer_arg(arg_str: str) -> bool:
    """Return True if `.buffered(arg)` uses an integer literal > 8 or an uppercase constant."""
    s = arg_str.strip()
    if not s:
        return False
    im = _PG007_INT_ARG_RE.match(s)
    if im:
        try:
            return int(im.group(1).replace("_", "")) > 8
        except ValueError:
            return False
    return bool(_PG007_CONST_ARG_RE.match(s))


def _loop_has_conditional_short_circuit(masked: str, loop_brace: int, loop_end: int) -> bool:
    """Return True if a `while let Some(...)` loop body contains a conditional `return` or `break`
    on a non-error hit (e.g. `if let Some(...) { return ... }`, `if cond { break; }`).

    Suppresses streaming/accumulating loops (`yield`, `.push(`, `.extend(`) and error-only
    early exits (`return Err(...)`).
    """
    loop_body = masked[loop_brace + 1 : loop_end]
    if "return" not in loop_body and "break" not in loop_body:
        return False
    if re.search(r"\byield\b|\.\s*(?:push|extend)\s*\(", loop_body):
        return False
    n = len(masked)
    for if_m in _PG007_IF_RE.finditer(loop_body):
        abs_if_end = loop_brace + 1 + if_m.end()
        # Skip `if let Err(...)` error-only propagation
        if _PG007_IF_LET_ERR_RE.match(masked, abs_if_end):
            continue
        pos = abs_if_end
        paren = 0
        while pos < loop_end:
            ch = masked[pos]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "{" and paren == 0:
                if_close = find_matching_brace(masked, pos)
                if_body = masked[pos + 1 : min(if_close, n)]
                has_break = bool(re.search(r"\bbreak\b", if_body))
                has_non_err_return = bool(re.search(r"\breturn\b(?!\s+Err\s*\()", if_body))
                if has_break or has_non_err_return:
                    return True
                break
            elif ch == ";" and paren == 0:
                break
            pos += 1
    return False


def _scan_pg007_speculative_buffered(
    source: str,
    masked: str,
    rel_path: str,
    lines: list[str],
    is_strictly_test_only: Any,
    allow_in_cfg_test: bool,
) -> list[Finding]:
    """PG007: detect `.buffered(N)` / `.buffer_unordered(N)` followed within <= 30 lines by a
    short-circuiting first-match `while let Some(...) = ...next().await` consumer loop.
    """
    if "buffered" not in masked and "buffer_unordered" not in masked:
        return []

    out: list[Finding] = []
    seen_lines: set[int] = set()

    def _snippet(line_no: int) -> str:
        if 1 <= line_no <= len(lines):
            return lines[line_no - 1].strip()
        return ""

    for fn_m in _ANY_FN_RE.finditer(masked):
        if allow_in_cfg_test and is_strictly_test_only(fn_m.start()):
            continue
        brace_pos = find_fn_body_brace(masked, fn_m.end())
        if brace_pos == -1:
            continue
        body_end = find_matching_brace(masked, brace_pos)
        body = masked[brace_pos : body_end + 1]
        if "buffered" not in body and "buffer_unordered" not in body:
            continue
        if "while" not in body or ".await" not in body:
            continue

        for bm in _PG007_BUFFERED_RE.finditer(body):
            abs_start = brace_pos + bm.start()
            if allow_in_cfg_test and is_strictly_test_only(abs_start):
                continue
            open_p = brace_pos + bm.end() - 1
            close_p = find_matching_paren(masked, open_p)
            if close_p <= open_p:
                continue

            # Do not flag streams that drain/collect all results immediately
            if _PG007_DRAIN_CHAIN_RE.match(masked, close_p + 1):
                continue

            arg_str = masked[open_p + 1 : close_p].strip()
            is_large_or_const = _is_large_or_const_buffer_arg(arg_str)

            # Inspect the stream pipeline leading up to `.buffered(...)`
            pipe_lookback_start = max(brace_pos, abs_start - 2500)
            pipe_slice = masked[pipe_lookback_start:abs_start]
            has_io_stream = bool(_PG007_IO_STREAM_RE.search(pipe_slice))
            if not (is_large_or_const or has_io_stream):
                continue

            # Capture optional `let [mut] <stream_var> = ...` binding for the stream
            bound_var: str | None = None
            let_matches = list(_PG007_LET_BINDING_RE.finditer(pipe_slice))
            if let_matches:
                # Use the last `let` binding whose statement has no top-level `;` before `.buffered(`
                for lm in reversed(let_matches):
                    between_let = pipe_slice[lm.end() :]
                    # Ignore `;` inside closures/blocks by tracking brace depth
                    b_depth = 0
                    has_top_semi = False
                    for ch in between_let:
                        if ch == "{":
                            b_depth += 1
                        elif ch == "}":
                            b_depth = max(0, b_depth - 1)
                        elif ch == ";" and b_depth == 0:
                            has_top_semi = True
                            break
                    if not has_top_semi:
                        bound_var = lm.group(1)
                        break

            buf_line, buf_col = offset_to_line_col(source, abs_start)
            if buf_line in seen_lines:
                continue

            # Search forward inside the function body for a short-circuiting `while let Some(...) = ...next().await`
            tail = masked[close_p + 1 : body_end]
            for wm in _PG007_WHILE_SOME_RE.finditer(tail):
                w_abs = close_p + 1 + wm.start()
                w_line, _ = offset_to_line_col(source, w_abs)
                if w_line - buf_line > 30:
                    break
                some_open_p = close_p + 1 + wm.end() - 1
                some_close_p = find_matching_paren(masked, some_open_p)
                if some_close_p <= some_open_p:
                    continue
                nm = _PG007_NEXT_AWAIT_BRACE_RE.match(masked, some_close_p + 1)
                if not nm:
                    continue
                if bound_var and not re.search(rf"\b{re.escape(bound_var)}\b", nm.group("rhs")):
                    continue
                loop_brace = nm.end() - 1
                loop_end = find_matching_brace(masked, loop_brace)
                if _loop_has_conditional_short_circuit(masked, loop_brace, loop_end):
                    seen_lines.add(buf_line)
                    op_name = bm.group("op")
                    out.append(
                        Finding(
                            rule_id=RULE_SPECULATIVE_BUFFERED_FIRST_MATCH,
                            severity="warning",
                            file=rel_path,
                            line=buf_line,
                            column=buf_col,
                            message=(
                                f"Speculative `.{op_name}({arg_str})` stream short-circuits on "
                                f"first match in `while let Some(...)` at line {w_line} "
                                "(spawns unneeded speculative I/O probes; use small waves or sequential probing)"
                            ),
                            snippet=_snippet(buf_line),
                            in_cfg_test=False,
                        )
                    )
                    break

    return out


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

    # 1. Trojan Source bidi check on RAW source (C-level ASCII fast-path + compiled regex).
    if not source.isascii():
        for bm in _BIDI_RE.finditer(source):
            idx = bm.start()
            cp = ord(bm.group(0))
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
        if any(_TEST_SUPPORT_CFG_RE.search(expr) for expr in stack):
            return True
        if stack not in prod_cache:
            res = check_production_reachable(stack, force_heuristic=force_heuristic_cfg)
            prod_cache[stack] = res.satisfiable
        # Strictly test-only iff `And(*stack, Not(test))` is UNSAT
        return not prod_cache[stack]

    # 2. Blocking calls inside `async fn` and `async [move] { ... }` blocks
    async_scopes: list[tuple[str, int, int, int]] = []
    if "async" in masked:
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

    if async_scopes:
        off_executor_spans = _collect_off_executor_spans(masked)
        gpui_bg_spans = _collect_gpui_background_spans(masked)
        imported_blocking = (
            _collect_imported_blocking_patterns(masked)
            if (
                "std::fs" in masked
                or "std::thread" in masked
                or "std::process" in masked
                or "std::net" in masked
                or "std::{" in masked
            )
            else []
        )
        active_static_blocking = [
            (lbl, pat)
            for lbl, pat in _BLOCKING_PATTERNS
            if (
                (lbl.startswith("std::fs") and "std::fs" in masked)
                or (lbl == "std::thread::sleep" and "sleep" in masked)
                or (lbl == "std::process::Command" and "Command" in masked)
                or (lbl == "std::net::TcpStream::connect" and "TcpStream" in masked)
                or (lbl == "Path::canonicalize" and "canonicalize" in masked)
                or (lbl == "dunce::canonicalize" and "dunce::" in masked)
                or (lbl == "Path::exists" and ".exists" in masked)
                or (lbl == "Path::try_exists" and "try_exists" in masked)
                or (lbl == "Path::is_file" and ".is_file" in masked)
                or (lbl == "Path::is_dir" and ".is_dir" in masked)
                or (lbl == "Path::symlink_metadata" and "symlink_metadata" in masked)
                or (lbl == "AllowStdIo::new" and "AllowStdIo" in masked)
                or (lbl.startswith("tempfile::") and "tempfile::" in masked)
                or (lbl.startswith("fs_err") and "fs_err::" in masked)
                or (lbl == "walkdir::WalkDir" and "walkdir::" in masked)
                or (lbl == "ignore::WalkBuilder" and "ignore::" in masked)
                or (lbl == "reqwest::blocking" and "reqwest::" in masked)
                or (lbl == "rusqlite::Connection::open" and "rusqlite::" in masked)
            )
        ]
        all_blocking_patterns = active_static_blocking + imported_blocking

        seen_blocking_offsets: set[tuple[int, str]] = set()
        for scope_label, decl_start, brace_pos, body_end in async_scopes:
            fn_in_test = _is_strictly_test_only(decl_start)
            if fn_in_test and config.hygiene.allow_in_cfg_test:
                continue
            nested_sync_spans = _collect_nested_sync_fn_spans(masked, brace_pos + 1, body_end)
            body = masked[brace_pos : body_end + 1]
            is_zero_await_async_fn = scope_label.startswith("async fn ") and ".await" not in body
            for label, pat in all_blocking_patterns:
                for bm in pat.finditer(body):
                    abs_off = brace_pos + bm.start()
                    abs_end = brace_pos + bm.end()
                    if (abs_off, label) in seen_blocking_offsets:
                        continue
                    if _in_any_span(abs_off, off_executor_spans):
                        continue
                    if _in_any_span(abs_off, nested_sync_spans):
                        continue
                    if _is_strictly_test_only(abs_off) and config.hygiene.allow_in_cfg_test:
                        continue
                    # Post-match guard for blocking Path methods: reject async `.await` methods
                    if label.startswith("Path::") and _AWAIT_SUFFIX_RE.match(masked, abs_end):
                        continue
                    # Precision guard for Path::is_file / Path::is_dir: exclude Metadata/FileType receivers
                    if label in ("Path::is_file", "Path::is_dir"):
                        cand_line, _ = offset_to_line_col(source, abs_off)
                        if _is_metadata_or_filetype_receiver(masked, lines, abs_off, cand_line):
                            continue
                    # Precision guard for OpenOptions::new(): skip if converted to tokio::fs::OpenOptions
                    if "OpenOptions" in label and _is_tokio_converted_open_options(masked, abs_off, body_end):
                        continue
                    # Allowlist non-blocking Command::new(...).spawn() without .output()/.status()
                    if "Command" in label and _is_nonblocking_command_spawn(masked, abs_off, abs_end, body_end):
                        continue
                    # Allowlist non-blocking pseudo-device opens: File::open("/dev/null" | "NUL")
                    if "File" in label and _is_dev_null_file_open(source, bm.group(0), abs_end - 1):
                        continue
                    seen_blocking_offsets.add((abs_off, label))
                    line, col = offset_to_line_col(source, abs_off)
                    in_gpui_bg = _in_any_span(abs_off, gpui_bg_spans)
                    severity = "warning" if (in_gpui_bg or is_zero_await_async_fn) else "error"
                    if is_zero_await_async_fn:
                        msg = (
                            f"Blocking call `{label}` inside `{scope_label}` "
                            "(no .await in async fn; offload via spawn_blocking / smol::unblock or use an async equivalent)"
                        )
                    else:
                        msg = (
                            f"Blocking call `{label}` inside `{scope_label}` "
                            "(offload via spawn_blocking / smol::unblock or use an async equivalent)"
                        )
                    findings.append(
                        Finding(
                            rule_id=RULE_ASYNC_BLOCKING,
                            severity=severity,
                            file=rel_path,
                            line=line,
                            column=col,
                            message=msg,
                            snippet=_snippet(line),
                            in_cfg_test=fn_in_test,
                        )
                    )

    # 3. Unix-only Tokio/std APIs under enclosing #[cfg(...)] / #![cfg(...)] stacks satisfiable on Windows
    if cfg_spans and ("unix" in masked or "Unix" in masked):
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
    if disallowed and in_startup_scope and "Command::new" in masked:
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

    # 5. PG006: Intra-function TOCTOU stat-then-open double-scan & metadata double-stat
    findings.extend(
        _scan_pg006_double_scans(
            source,
            masked,
            rel_path,
            lines,
            _is_strictly_test_only,
            config.hygiene.allow_in_cfg_test,
            cfg_spans,
            force_heuristic_cfg=force_heuristic_cfg,
        )
    )

    # 6. PG007: Speculative .buffered()/.buffer_unordered() with short-circuiting first-match loop
    findings.extend(
        _scan_pg007_speculative_buffered(
            source,
            masked,
            rel_path,
            lines,
            _is_strictly_test_only,
            config.hygiene.allow_in_cfg_test,
        )
    )

    findings.sort(key=lambda f: (f.line, f.column, f.rule_id))
    return findings


def _norm_path(p: Path) -> Path:
    """Normalize a path lexically without triggering a `realpath` syscall."""
    return Path(os.path.normpath(str(p)))


def _collect_cfg_test_mod_paths(
    rs_files: list[Path],
    *,
    force_heuristic_cfg: bool = False,
) -> tuple[set[Path], set[Path]]:
    """Pre-scan `lib.rs`/`main.rs`/`mod.rs` for `#[cfg(test)] mod <ident>;` declarations.

    Returns `(skip_files, skip_dirs)` of sibling `<ident>.rs` files and `<ident>/` directories
    that are only compiled under `#[cfg(test)]`.
    """
    skip_files: set[Path] = set()
    skip_dirs: set[Path] = set()

    for fp in rs_files:
        if fp.name not in ("lib.rs", "main.rs", "mod.rs"):
            continue
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "cfg" not in src or "mod " not in src or "test" not in src:
            continue
        masked = mask_rust_comments_and_strings(src)
        explicit_test_spans, cfg_spans = _collect_attribute_scopes(src, masked)
        for m in _MOD_DECL_RE.finditer(masked):
            off = m.start()
            is_test = _in_any_span(off, explicit_test_spans)
            if not is_test:
                stack = _enclosing_cfg_stack(off, cfg_spans)
                if stack:
                    res = check_production_reachable(stack, force_heuristic=force_heuristic_cfg)
                    is_test = not res.satisfiable
            if is_test:
                ident = m.group(1)
                parent = _norm_path(fp.parent)
                skip_files.add(_norm_path(parent / f"{ident}.rs"))
                skip_dirs.add(_norm_path(parent / ident))

    return skip_files, skip_dirs


def _is_under_cfg_test_mod(fp: Path, skip_files: set[Path], skip_dirs: set[Path]) -> bool:
    if not skip_files and not skip_dirs:
        return False
    norm = _norm_path(fp)
    if norm in skip_files:
        return True
    if skip_dirs:
        for parent in norm.parents:
            if parent in skip_dirs:
                return True
    return False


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
        skip_mod_files: set[Path] = set()
        skip_mod_dirs: set[Path] = set()
        if target_path.is_dir() and cfg.hygiene.allow_in_cfg_test and not include_tests:
            parent_candidates: list[Path] = []
            for rel_file in added_lines:
                if rel_file.endswith(".rs"):
                    fp = _norm_path(git_top / rel_file)
                    for anc in (fp.parent, fp.parent.parent):
                        for name in ("lib.rs", "main.rs", "mod.rs"):
                            cand = anc / name
                            if cand.is_file():
                                parent_candidates.append(cand)
            if parent_candidates:
                skip_mod_files, skip_mod_dirs = _collect_cfg_test_mod_paths(
                    list(dict.fromkeys(parent_candidates)),
                    force_heuristic_cfg=force_heuristic_cfg,
                )

        for rel_file, changed_line_set in sorted(added_lines.items()):
            if not rel_file.endswith(".rs"):
                continue
            full_path = _norm_path(git_top / rel_file)
            if not full_path.is_file():
                continue
            if target_path.is_dir():
                try:
                    display_rel = str(full_path.relative_to(target_path)).replace("\\", "/")
                except ValueError:
                    continue
                if not include_tests and _is_test_or_example_path(display_rel):
                    continue
                if _is_under_cfg_test_mod(full_path, skip_mod_files, skip_mod_dirs):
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
        skip_mod_files = set()
        skip_mod_dirs = set()
        if target_path.is_dir() and cfg.hygiene.allow_in_cfg_test and not include_tests:
            skip_mod_files, skip_mod_dirs = _collect_cfg_test_mod_paths(
                rs_files, force_heuristic_cfg=force_heuristic_cfg
            )
        for fp in rs_files:
            rel = str(fp.relative_to(repo_root)).replace("\\", "/")
            if target_path.is_dir() and not include_tests and _is_test_or_example_path(rel):
                continue
            if target_path.is_dir() and _is_under_cfg_test_mod(fp, skip_mod_files, skip_mod_dirs):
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
