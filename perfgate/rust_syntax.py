"""Shared conservative Rust syntactic helpers for `commute` and `cache_audit`.

Public API used by both experimental rankers so neither imports private
`_`-prefixed helpers across modules. Zero Z3 usage.
"""

from __future__ import annotations

import re

from perfgate.rust_lex import (
    find_fn_body_brace,
    find_matching_brace,
    mask_rust_comments_and_strings,
)

try:
    import tree_sitter  # type: ignore[import-untyped]
    import tree_sitter_rust  # type: ignore[import-untyped]

    HAS_TREE_SITTER = True
except Exception:  # pragma: no cover - optional dependency
    tree_sitter = None
    tree_sitter_rust = None
    HAS_TREE_SITTER = False


VERDICT_HAZARD = "HAZARD_OR_UNKNOWN"
VERDICT_NO_LOCAL_HAZARD = "no_local_syntactic_hazard"

SOUNDNESS_CAVEATS: tuple[str, ...] = (
    "Heuristic syntactic candidate ranker ONLY — NOT a formal proof of semantic equivalence.",
    "Does not perform interprocedural alias analysis, trait resolution, Drop-order analysis, or macro expansion.",
    "Every `no_local_syntactic_hazard` candidate requires human/compiler review and end-to-end test verification.",
)

TRY_OP_RE = re.compile(r"\?(?!\s*:)")
INTERIOR_MUT_RE = re.compile(
    r"\b(?:Arc|Mutex|RwLock|Atomic[A-Za-z0-9_]*|Cell|RefCell|UnsafeCell|OnceLock|OnceCell|LazyLock)\b"
    r"|\.(?:lock|try_lock|read|write|try_read|try_write|borrow|borrow_mut|fetch_add|fetch_sub|store|swap|compare_exchange|get_or_init|set)\s*\("
)
CONTROL_FLOW_RE = re.compile(r"\b(?:for|while|loop|if|match|return|break|continue)\b")
MUT_BORROW_RE = re.compile(r"&\s*mut\b|\bmut\s+[A-Za-z_]")
UNSAFE_RE = re.compile(r"\bunsafe\b")
MACRO_CALL_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_:]*!\s*[\(\[\{]")
AWAIT_RE = re.compile(r"\.await\b")
DIV_MOD_RE = re.compile(r"(?<![/!])/(?![/=])|(?<!%)%(?!=)")

CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_:]*)\s*\(")
METHOD_CALL_RE = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(")
IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
LET_BIND_RE = re.compile(r"^\s*let\s+")
ASSIGN_LHS_RE = re.compile(
    r"(?:^|[;\n])\s*(?:\*\s*)?([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s*(?:\.[A-Za-z_][A-Za-z0-9_]*|\[[^\]]*\]))*"
    r"\s*(?:\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=|=(?!=))"
)

# Strictly built-in / primitive / non-overridable pure helpers.
# User-overridable trait methods (`clone`, `into`, `from`, `to_string`,
# `to_owned`, `as_ref`, `unwrap_or_default`, `map`) are intentionally EXCLUDED.
KNOWN_PURE_HELPERS: frozenset[str] = frozenset(
    {
        "Some",
        "None",
        "Ok",
        "Err",
        "len",
        "is_empty",
        "as_str",
        "as_bytes",
        "as_slice",
        "as_ptr",
        "copied",
        "abs",
        "min",
        "max",
        "saturating_add",
        "saturating_sub",
        "checked_add",
        "checked_sub",
        "wrapping_add",
        "wrapping_sub",
        "to_ascii_lowercase",
        "to_ascii_uppercase",
        "trim",
        "starts_with",
        "ends_with",
        "contains",
        "is_some",
        "is_none",
        "is_ok",
        "is_err",
    }
)

RUST_KEYWORDS: frozenset[str] = frozenset(
    {
        "let",
        "mut",
        "pub",
        "fn",
        "async",
        "await",
        "if",
        "else",
        "match",
        "for",
        "in",
        "while",
        "loop",
        "return",
        "break",
        "continue",
        "true",
        "false",
        "self",
        "Self",
        "crate",
        "super",
        "as",
        "ref",
        "move",
        "const",
        "static",
        "struct",
        "enum",
        "trait",
        "impl",
        "where",
        "use",
        "mod",
        "type",
        "unsafe",
        "extern",
        "Some",
        "None",
        "Ok",
        "Err",
    }
)

_FN_DECL_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?(?:async\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_BLOCK_STMT_START_RE = re.compile(r"^\s*(?:if|match|for|while|loop|unsafe|\{)\b|^\s*\{")


def _extract_functions_treesitter(source: str) -> list[tuple[str, list[tuple[int, str]]]]:
    """Use tree-sitter-rust to extract `(fn_name, [(start_line, stmt_text), ...])`."""
    lang = tree_sitter.Language(tree_sitter_rust.language())
    parser = tree_sitter.Parser(lang)
    src_bytes = source.encode("utf-8")
    tree = parser.parse(src_bytes)
    out: list[tuple[str, list[tuple[int, str]]]] = []

    def _text(node: Any) -> str:
        return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def walk(node: Any) -> None:
        if node.type == "function_item":
            name_node = node.child_by_field_name("name")
            body_node = node.child_by_field_name("body")
            if name_node is not None and body_node is not None:
                fn_name = _text(name_node)
                stmts: list[tuple[int, str]] = []
                for ch in body_node.children:
                    if not ch.is_named or ch.type in ("line_comment", "block_comment"):
                        continue
                    raw = _text(ch).strip()
                    if raw:
                        stmts.append((ch.start_point[0] + 1, raw))
                out.append((fn_name, stmts))
        for ch in node.children:
            walk(ch)

    walk(tree.root_node)
    return out


def _extract_functions_fallback(source: str) -> list[tuple[str, int, str]]:
    masked = mask_rust_comments_and_strings(source)
    out: list[tuple[str, int, str]] = []
    for m in _FN_DECL_RE.finditer(masked):
        brace = find_fn_body_brace(masked, m.end())
        if brace == -1:
            continue
        end = find_matching_brace(masked, brace)
        body_start_line = source.count("\n", 0, brace + 1) + 1
        out.append((m.group(1), body_start_line, source[brace + 1 : end]))
    return out


def _split_top_level_statements(body: str, body_start_line: int) -> list[tuple[int, str]]:
    """Split a function body into top-level statements with 1-indexed line numbers."""
    masked = mask_rust_comments_and_strings(body)
    stmts: list[tuple[int, str]] = []
    depth_brace = 0
    depth_paren = 0
    depth_bracket = 0
    start = 0
    n = len(masked)

    def _emit(end_idx: int) -> None:
        chunk = body[start:end_idx]
        raw = chunk.strip()
        if raw:
            ws_off = len(chunk) - len(chunk.lstrip())
            line_no = body_start_line + body.count("\n", 0, start + ws_off)
            stmts.append((line_no, raw))

    i = 0
    while i < n:
        ch = masked[i]
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
            if depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
                cur_masked = masked[start : i + 1]
                if _BLOCK_STMT_START_RE.match(cur_masked):
                    rest_masked = masked[i + 1 :].lstrip()
                    if not rest_masked.startswith(("else", ";", ".", ",")):
                        _emit(i + 1)
                        start = i + 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif ch == ";" and depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
            _emit(i + 1)
            start = i + 1
        i += 1

    if start < n:
        _emit(n)
    return stmts


def extract_functions_and_statements(source: str) -> list[tuple[str, list[tuple[int, str]]]]:
    if HAS_TREE_SITTER:
        return _extract_functions_treesitter(source)
    return [
        (fn_name, _split_top_level_statements(body, body_start_line))
        for fn_name, body_start_line, body in _extract_functions_fallback(source)
    ]


def _extract_let_pattern_writes(pattern: str) -> set[str]:
    """Extract all bound variable names from a `let` pattern (including destructuring)."""
    pat = re.sub(r":[^=,)}\]]*", "", pattern)
    pat = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*::", " ", pat)
    pat = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*:", " ", pat)
    writes: set[str] = set()
    for tok in IDENT_RE.findall(pat):
        if tok in RUST_KEYWORDS or tok == "_" or tok[0].isupper():
            continue
        writes.add(tok)
    return writes


def reads_and_writes(stmt: str) -> tuple[set[str], set[str]]:
    """Extract local variable identifiers written and read by a Rust statement."""
    masked = mask_rust_comments_and_strings(stmt)
    writes: set[str] = set()
    rhs = masked

    let_m = LET_BIND_RE.match(masked)
    if let_m:
        depth = 0
        eq_idx = -1
        for idx in range(let_m.end(), len(masked)):
            ch = masked[idx]
            if ch in "({[":
                depth += 1
            elif ch in ")}]":
                depth = max(0, depth - 1)
            elif ch == "=" and depth == 0:
                if idx + 1 < len(masked) and masked[idx + 1] == "=":
                    continue
                if idx > 0 and masked[idx - 1] in "!<>=":
                    continue
                eq_idx = idx
                break
        if eq_idx != -1:
            writes.update(_extract_let_pattern_writes(masked[let_m.end() : eq_idx]))
            rhs = masked[eq_idx + 1 :]
        else:
            writes.update(_extract_let_pattern_writes(masked[let_m.end() :]))
            rhs = ""

    for am in ASSIGN_LHS_RE.finditer(masked):
        lhs_root = am.group(1)
        if lhs_root not in RUST_KEYWORDS:
            writes.add(lhs_root)

    reads = {tok for tok in IDENT_RE.findall(rhs) if tok not in RUST_KEYWORDS}
    return reads, writes


def has_unborrowed_use(masked: str, ident: str) -> bool:
    """Return True if `ident` appears in `masked` without a leading shared `&` borrow."""
    pat = re.compile(rf"\b{re.escape(ident)}\b")
    for m in pat.finditer(masked):
        prefix = masked[max(0, m.start() - 8) : m.start()].rstrip()
        if not prefix.endswith("&"):
            return True
    return False
