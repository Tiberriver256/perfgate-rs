"""Shared conservative Rust syntactic helpers for `commute` and `cache_audit`.

Public API used by both experimental rankers so neither imports private
`_`-prefixed helpers across modules. Zero Z3 usage.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from perfgate.rust_lex import (
    find_fn_body_brace,
    find_matching_brace,
    find_matching_paren,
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
    r"|\.(?:lock|try_lock|read|write|try_read|try_write|borrow|borrow_mut|fetch_add|fetch_sub|swap|compare_exchange|get_or_init|set)\s*\("
    r"|\.store\s*\(\s*(?!\))"
)
CONTROL_FLOW_RE = re.compile(r"\b(?:for|while|loop|if|else|match|return|break|continue)\b")
MUT_BORROW_RE = re.compile(r"&\s*mut\b|\bmut\s+[A-Za-z_]")
UNSAFE_RE = re.compile(r"\bunsafe\b")
MACRO_CALL_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_:]*!\s*[\(\[\{]")
AWAIT_RE = re.compile(r"\.await\b")
DIV_MOD_RE = re.compile(r"(?<![/!])/(?!/)|(?<!%)%")

CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_:]*)(?:::<[^>]*>)?\s*\(")
METHOD_CALL_RE = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)(?:::<[^>]*>)?\s*\(")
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

# `self` MUST be tracked in `reads_and_writes()` so `self.field = ...` writes
# and `self` reads are never silently dropped as keywords.
_RW_SKIP_KEYWORDS: frozenset[str] = RUST_KEYWORDS - {"self"}

NON_EXEC_ITEM_TYPES: frozenset[str] = frozenset(
    {
        "const_item",
        "static_item",
        "use_declaration",
        "type_item",
        "struct_item",
        "enum_item",
        "function_item",
        "trait_item",
        "impl_item",
        "mod_item",
        "extern_crate_declaration",
        "macro_definition",
        "attribute_item",
        "inner_attribute_item",
    }
)

_NON_EXEC_STMT_RE = re.compile(
    r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:const|static|use|type|struct|enum|fn|trait|impl|mod|extern\s+crate|macro_rules!)\b"
)

_FN_DECL_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?(?P<async>async\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_ASYNC_BLOCK_RE = re.compile(r"\basync(?:\s+move)?\s*\{")
_BLOCK_STMT_START_RE = re.compile(r"^\s*(?:if|match|for|while|loop|unsafe|\{)\b|^\s*\{")
_IMMUT_REF_TYPE_RE = re.compile(r"^&\s*(?:'[A-Za-z_][A-Za-z0-9_]*\s*)?(?!mut\b)")


@dataclass(frozen=True)
class StatementRecord:
    line: int
    text: str
    is_tail: bool = False
    node_type: str = ""


@dataclass(frozen=True)
class FunctionBlock:
    name: str
    statements: tuple[StatementRecord, ...]
    immutable_ref_params: frozenset[str] = frozenset()
    is_async: bool = False
    is_test: bool = False


def _is_test_attr_text(attr_text: str) -> bool:
    compact = re.sub(r"\s+", "", attr_text)
    if compact in ("#[test]", "#[tokio::test]", "#[async_std::test]"):
        return True
    if "::test]" in compact or "::test(" in compact:
        return True
    if compact.startswith("#[cfg(") and re.search(r"\btest\b", attr_text):
        return True
    return False


def _node_has_test_attr(node: Any, src_bytes: bytes) -> bool:
    cur = node.prev_named_sibling
    while cur is not None:
        if cur.type == "attribute_item":
            txt = src_bytes[cur.start_byte : cur.end_byte].decode("utf-8", errors="replace")
            if _is_test_attr_text(txt):
                return True
            cur = cur.prev_named_sibling
        elif cur.type in ("line_comment", "block_comment"):
            cur = cur.prev_named_sibling
        else:
            break
    return False


def _extract_immut_ref_params_ts(fn_node: Any, src_bytes: bytes) -> frozenset[str]:
    params_node = fn_node.child_by_field_name("parameters")
    if params_node is None:
        return frozenset()
    immut: set[str] = set()
    for ch in params_node.children:
        if ch.type == "self_parameter":
            raw = src_bytes[ch.start_byte : ch.end_byte].decode("utf-8", errors="replace").strip()
            if raw.startswith("&") and not re.search(r"\bmut\b", raw):
                immut.add("self")
        elif ch.type == "parameter":
            pat = ch.child_by_field_name("pattern")
            typ = ch.child_by_field_name("type")
            if pat is not None and typ is not None:
                pat_txt = src_bytes[pat.start_byte : pat.end_byte].decode("utf-8", errors="replace").strip()
                typ_txt = src_bytes[typ.start_byte : typ.end_byte].decode("utf-8", errors="replace").strip()
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", pat_txt) and _IMMUT_REF_TYPE_RE.match(typ_txt):
                    immut.add(pat_txt)
    return frozenset(immut)


def _extract_immut_ref_params_text(params_text: str) -> frozenset[str]:
    immut: set[str] = set()
    # Split top-level comma-separated parameters
    depth = 0
    parts: list[str] = []
    start = 0
    for i, ch in enumerate(params_text):
        if ch in "({[<":
            depth += 1
        elif ch in ")}]>":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(params_text[start:i])
            start = i + 1
    parts.append(params_text[start:])
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if re.fullmatch(r"&(?:\s*'[A-Za-z_][A-Za-z0-9_]*\s*)?self", p):
            immut.add("self")
            continue
        if ":" in p:
            lhs, rhs = p.split(":", 1)
            lhs = lhs.strip()
            rhs = rhs.strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs) and _IMMUT_REF_TYPE_RE.match(rhs):
                immut.add(lhs)
    return frozenset(immut)


def _extract_block_statements_ts(block_node: Any, src_bytes: bytes) -> tuple[StatementRecord, ...]:
    exec_children = [
        ch
        for ch in block_node.children
        if ch.is_named
        and ch.type not in ("line_comment", "block_comment")
        and ch.type not in NON_EXEC_ITEM_TYPES
    ]
    records: list[StatementRecord] = []
    last_idx = len(exec_children) - 1
    for idx, ch in enumerate(exec_children):
        raw = src_bytes[ch.start_byte : ch.end_byte].decode("utf-8", errors="replace").strip()
        if not raw:
            continue
        is_tail = idx == last_idx and ch.type not in (
            "let_declaration",
            "expression_statement",
            "empty_statement",
        )
        records.append(
            StatementRecord(
                line=ch.start_point[0] + 1,
                text=raw,
                is_tail=is_tail,
                node_type=ch.type,
            )
        )
    return tuple(records)


def _extract_function_blocks_treesitter(source: str) -> list[FunctionBlock]:
    """Use tree-sitter-rust to extract functions and nested `async_block` scopes."""
    lang = tree_sitter.Language(tree_sitter_rust.language())
    parser = tree_sitter.Parser(lang)
    src_bytes = source.encode("utf-8")
    tree = parser.parse(src_bytes)
    out: list[FunctionBlock] = []

    def _text(node: Any) -> str:
        return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def _collect_async_blocks(
        node: Any,
        owner_name: str,
        immut_params: frozenset[str],
        in_test: bool,
    ) -> None:
        for ch in node.children:
            if ch.type == "function_item":
                continue
            if ch.type == "async_block":
                blk = None
                for sub in ch.children:
                    if sub.type == "block":
                        blk = sub
                        break
                if blk is not None:
                    stmts = _extract_block_statements_ts(blk, src_bytes)
                    if stmts:
                        out.append(
                            FunctionBlock(
                                name=f"{owner_name}::async_block@L{ch.start_point[0] + 1}",
                                statements=stmts,
                                immutable_ref_params=immut_params,
                                is_async=True,
                                is_test=in_test,
                            )
                        )
                    _collect_async_blocks(blk, owner_name, immut_params, in_test)
                continue
            _collect_async_blocks(ch, owner_name, immut_params, in_test)

    def walk(node: Any, in_test: bool = False) -> None:
        cur_test = in_test
        if node.type in ("mod_item", "function_item", "impl_item") and _node_has_test_attr(node, src_bytes):
            cur_test = True
        if node.type == "function_item":
            name_node = node.child_by_field_name("name")
            body_node = node.child_by_field_name("body")
            if name_node is not None and body_node is not None:
                fn_name = _text(name_node)
                immut_params = _extract_immut_ref_params_ts(node, src_bytes)
                sig_prefix = src_bytes[node.start_byte : body_node.start_byte].decode(
                    "utf-8", errors="replace"
                )
                is_async = bool(re.search(r"\basync\s+fn\b", sig_prefix))
                stmts = _extract_block_statements_ts(body_node, src_bytes)
                out.append(
                    FunctionBlock(
                        name=fn_name,
                        statements=stmts,
                        immutable_ref_params=immut_params,
                        is_async=is_async,
                        is_test=cur_test,
                    )
                )
                _collect_async_blocks(body_node, fn_name, immut_params, cur_test)
        for ch in node.children:
            walk(ch, in_test=cur_test)

    walk(tree.root_node, in_test=False)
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


def _to_statement_records(raw_stmts: list[tuple[int, str]]) -> tuple[StatementRecord, ...]:
    filtered: list[tuple[int, str]] = []
    for ln, raw in raw_stmts:
        masked_raw = mask_rust_comments_and_strings(raw).strip()
        if not masked_raw or _NON_EXEC_STMT_RE.match(masked_raw):
            continue
        filtered.append((ln, raw))
    records: list[StatementRecord] = []
    last_idx = len(filtered) - 1
    for idx, (ln, raw) in enumerate(filtered):
        masked_raw = mask_rust_comments_and_strings(raw).rstrip()
        is_tail = idx == last_idx and not masked_raw.endswith(";")
        records.append(StatementRecord(line=ln, text=raw, is_tail=is_tail))
    return tuple(records)


_MOD_OR_IMPL_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?(?:mod|impl)\b"
)
_INNER_TEST_ATTR_RE = re.compile(r"#!\[cfg\([^\]]*\btest\b[^\]]*\)\]")


def _has_preceding_test_attr_fallback(source: str, masked: str, pos: int) -> bool:
    """Return True if any outer attribute immediately before `pos` marks a test item."""
    cur = pos
    while cur > 0:
        while cur > 0 and masked[cur - 1].isspace():
            cur -= 1
        if cur <= 0 or masked[cur - 1] != "]":
            break
        depth = 0
        j = cur - 1
        while j >= 0:
            ch = masked[j]
            if ch == "]":
                depth += 1
            elif ch == "[":
                depth -= 1
                if depth == 0:
                    break
            j -= 1
        if j < 1 or masked[j] != "[" or masked[j - 1] != "#":
            break
        attr_text = source[j - 1 : cur]
        if _is_test_attr_text(attr_text):
            return True
        cur = j - 1
    return False


def _find_test_block_ranges_fallback(source: str, masked: str) -> list[tuple[int, int]]:
    """Find `(brace_open, brace_close)` spans of `mod` / `impl` blocks gated by test attrs."""
    ranges: list[tuple[int, int]] = []
    n = len(masked)
    for mm in _MOD_OR_IMPL_RE.finditer(masked):
        outer_test = _has_preceding_test_attr_fallback(source, masked, mm.start())
        i = mm.end()
        depth_p = 0
        depth_b = 0
        depth_a = 0
        brace = -1
        while i < n:
            ch = masked[i]
            if ch == "(":
                depth_p += 1
            elif ch == ")":
                depth_p = max(0, depth_p - 1)
            elif ch == "[":
                depth_b += 1
            elif ch == "]":
                depth_b = max(0, depth_b - 1)
            elif ch == "<":
                depth_a += 1
            elif ch == ">":
                depth_a = max(0, depth_a - 1)
            elif depth_p == 0 and depth_b == 0 and depth_a == 0:
                if ch == "{":
                    brace = i
                    break
                if ch == ";":
                    break
            i += 1
        if brace == -1:
            continue
        end = find_matching_brace(masked, brace)
        if outer_test or _INNER_TEST_ATTR_RE.search(masked[brace + 1 : end]):
            ranges.append((brace, end))
    return ranges


def _extract_function_blocks_fallback(source: str) -> list[FunctionBlock]:
    masked = mask_rust_comments_and_strings(source)
    test_ranges = _find_test_block_ranges_fallback(source, masked)
    out: list[FunctionBlock] = []
    for m in _FN_DECL_RE.finditer(masked):
        brace = find_fn_body_brace(masked, m.end())
        if brace == -1:
            continue
        end = find_matching_brace(masked, brace)
        fn_name = m.group("name")
        is_async = bool(m.group("async"))
        is_test = any(lo <= m.start() <= hi for lo, hi in test_ranges) or _has_preceding_test_attr_fallback(
            source, masked, m.start()
        )
        paren_open = masked.find("(", m.end(), brace)
        immut_params: frozenset[str] = frozenset()
        if paren_open != -1:
            paren_close = find_matching_paren(masked, paren_open)
            immut_params = _extract_immut_ref_params_text(source[paren_open + 1 : paren_close])
        body_start_line = source.count("\n", 0, brace + 1) + 1
        body = source[brace + 1 : end]
        stmts = _to_statement_records(_split_top_level_statements(body, body_start_line))
        out.append(
            FunctionBlock(
                name=fn_name,
                statements=stmts,
                immutable_ref_params=immut_params,
                is_async=is_async,
                is_test=is_test,
            )
        )
        # Also extract nested `async { ... }` / `async move { ... }` blocks
        body_masked = masked[brace + 1 : end]
        for am in _ASYNC_BLOCK_RE.finditer(body_masked):
            ab_open = am.end() - 1
            ab_close = find_matching_brace(body_masked, ab_open)
            ab_line = body_start_line + body.count("\n", 0, ab_open)
            ab_body = body[ab_open + 1 : ab_close]
            ab_stmts = _to_statement_records(_split_top_level_statements(ab_body, ab_line))
            if ab_stmts:
                out.append(
                    FunctionBlock(
                        name=f"{fn_name}::async_block@L{ab_line}",
                        statements=ab_stmts,
                        immutable_ref_params=immut_params,
                        is_async=True,
                        is_test=is_test,
                    )
                )
    return out


def extract_function_blocks(source: str) -> list[FunctionBlock]:
    """Extract function & async-block statement sequences with `&T` param and tail metadata."""
    if HAS_TREE_SITTER:
        return _extract_function_blocks_treesitter(source)
    return _extract_function_blocks_fallback(source)


def extract_functions_and_statements(source: str) -> list[tuple[str, list[tuple[int, str]]]]:
    """Backwards-compatible `(fn_name, [(line, stmt_text), ...])` extractor."""
    return [
        (blk.name, [(s.line, s.text) for s in blk.statements])
        for blk in extract_function_blocks(source)
    ]


_PRIMITIVE_TYPES: frozenset[str] = frozenset(
    {
        "u8", "u16", "u32", "u64", "u128", "usize",
        "i8", "i16", "i32", "i64", "i128", "isize",
        "f32", "f64", "bool", "char", "str",
    }
)


def _extract_let_pattern_writes(pattern: str) -> set[str]:
    """Extract all bound variable names from a `let` pattern (including destructuring)."""
    # Strip top-level `: Type` annotation only at delimiter depth 0 so struct field
    # destructuring like `Foo { a: x, b: y }` preserves `x` and `y`.
    depth = 0
    pat = pattern
    for idx, ch in enumerate(pattern):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            if idx + 1 < len(pattern) and pattern[idx + 1] == ":":
                continue
            if idx > 0 and pattern[idx - 1] == ":":
                continue
            pat = pattern[:idx]
            break
    pat = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*::", " ", pat)
    pat = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*:", " ", pat)
    writes: set[str] = set()
    for tok in IDENT_RE.findall(pat):
        if tok in RUST_KEYWORDS or tok == "_" or tok[0].isupper():
            continue
        writes.add(tok)
    return writes


def reads_and_writes(stmt: str) -> tuple[set[str], set[str]]:
    """Extract local variable identifiers written and read by a Rust statement (including `self`)."""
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
        if lhs_root not in _RW_SKIP_KEYWORDS:
            writes.add(lhs_root)

    rhs_clean = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*!", " ", rhs)
    # Strip module/type path prefixes (`std::fs::`), field/method accesses (`.foo`),
    # and free-function callees (`foo(` or `foo::<T>(`) so they are not treated as moved local vars.
    rhs_clean = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*::", " ", rhs_clean)
    rhs_clean = re.sub(r"\.[A-Za-z_][A-Za-z0-9_]*", " ", rhs_clean)
    rhs_clean = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*(?:::<[^>]*>)?\s*(?=\()", " ", rhs_clean)
    reads = {
        tok
        for tok in IDENT_RE.findall(rhs_clean)
        if tok not in _RW_SKIP_KEYWORDS and tok not in _PRIMITIVE_TYPES
    }
    return reads, writes


def has_unborrowed_use(masked: str, ident: str) -> bool:
    """Return True if `ident` appears in `masked` without a leading shared `&` borrow."""
    pat = re.compile(rf"\b{re.escape(ident)}\b")
    for m in pat.finditer(masked):
        prefix = masked[max(0, m.start() - 8) : m.start()].rstrip()
        if not prefix.endswith("&"):
            return True
    return False
