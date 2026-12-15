"""[Experimental] Conservative syntactic heuristic candidate ranker for Rust caching & deduplication.

ZERO Z3 / ZERO formal-proof theater:
  Scans Rust functions for repeated expressions or candidate memoization/caching
  sites and conservatively flags `HAZARD_OR_UNKNOWN` whenever invalidation or
  semantic hazards are present:
    - `?` error short-circuiting (caching errors changes retry behavior)
    - Bare `.await` suspension points across the span
    - `unsafe` blocks/expressions or macro invocations (`foo!(...)`)
    - Interior mutability (`Arc<Mutex<_>>`, `RwLock`, `Atomic*`, `Cell`,
      `RefCell`, `OnceLock`, `OnceCell`, `LazyLock`)
    - Loops / branches (`for`, `while`, `loop`, `if`, `match`)
    - Intervening reassignments (`x = ...`), shadowing `let x = ...`, `&mut`
      borrows, or filesystem/env mutations touching any identifier in `expr`
    - Unanalyzed cross-function callees between repeated calls

  By default, skips `#[cfg(test)]` functions/modules, tracks disjoint `if let` /
  `while let` / `match` pattern binding scopes so distinct variables with the
  same name in separate branches are not paired as duplicates, ignores trivial
  constructors and accessors (`Some`, `Ok`, `Err`, `Vec::new`, `Default::default`,
  `.clone()`, `.to_string()`, `.as_ref()`, `.iter()`, `.len()`), and targets I/O,
  config, git, and async sinks (pass `include_all_calls=True` / `--include-all-calls`
  to audit all call expressions).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any

from perfgate import __version__
from perfgate.rust_lex import mask_rust_comments_and_strings
from perfgate.rust_syntax import (
    AWAIT_RE,
    CALL_RE,
    CONTROL_FLOW_RE,
    HAS_TREE_SITTER,
    IDENT_RE,
    INTERIOR_MUT_RE,
    KNOWN_PURE_HELPERS,
    MACRO_CALL_RE,
    METHOD_CALL_RE,
    MUT_BORROW_RE,
    NON_EXEC_ITEM_TYPES,
    RUST_KEYWORDS,
    SOUNDNESS_CAVEATS,
    TRY_OP_RE,
    UNSAFE_RE,
    VERDICT_HAZARD,
    VERDICT_NO_LOCAL_HAZARD,
    _node_has_test_attr,
    extract_function_blocks,
    reads_and_writes,
    tree_sitter,
    tree_sitter_rust,
)

SCHEMA_VERSION = "1.0"

_MUTATION_CALL_RE = re.compile(
    r"\b(?:std::fs::(?:write|remove_file|remove_dir|remove_dir_all|rename|create_dir|create_dir_all|copy)|"
    r"tokio::fs::(?:write|remove_file|rename)|"
    r"std::env::(?:set_var|remove_var|set_current_dir))\b"
)

_CANDIDATE_CALL_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_:]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\s*\([^;\n]{0,120}\))"
)

_TRIVIAL_FREE_CALLEES: frozenset[str] = frozenset(
    {
        "Some",
        "Ok",
        "Err",
        "Vec::new",
        "Default::default",
        "String::new",
        "String::from",
        "Box::new",
        "Arc::new",
        "PathBuf::from",
        "HashMap::new",
        "HashSet::new",
        "BTreeMap::new",
        "BTreeSet::new",
    }
)

_TRIVIAL_METHODS: frozenset[str] = frozenset(
    {
        "clone",
        "to_string",
        "as_ref",
        "iter",
        "len",
        "is_empty",
        "as_str",
        "as_bytes",
        "as_path",
        "as_deref",
        "into",
        "to_owned",
        "to_path_buf",
        "copied",
        "cloned",
        "unwrap",
        "expect",
        "ok",
        "is_some",
        "is_none",
        "is_ok",
        "is_err",
        "unwrap_or",
        "unwrap_or_default",
    }
)

_TARGET_SINK_RE = re.compile(
    r"\.await\b"
    r"|\b(?:std::fs|tokio::fs|fs_err|fs|File|OpenOptions|Command|std::env|env|"
    r"std::process|tokio::process|which|reqwest|rusqlite|sqlx|tempfile|walkdir|"
    r"WalkDir|WalkBuilder|serde_json|toml|serde_yaml)::"
    r"|\.(?:exists|is_file|is_dir|metadata|symlink_metadata|canonicalize|"
    r"read_to_string|read_dir|read_link|open|status|output|spawn|"
    r"load|read|fetch|parse|resolve|discover|detect|lookup|query|connect|"
    r"git_[a-z0-9_]+|config[a-z0-9_]*)\s*\("
    r"|\b[A-Za-z0-9_:]*?(?:config|git|env|file|path|dir|repo|root|home|cache|"
    r"store|db|sqlite|load|read|fetch|parse|resolve|discover|detect|lookup|"
    r"query|connect|open)[A-Za-z0-9_]*\s*\(",
    re.IGNORECASE,
)


def _is_trivial_call(expr: str) -> bool:
    """Return True if `expr` is a trivial constructor or accessor call."""
    # Extract outermost call head before the final balanced `(...)`
    paren = expr.rfind("(")
    if paren == -1:
        return False
    # Handle nested parens by finding the opening paren matching the trailing `)`
    if expr.endswith(")"):
        depth = 0
        open_idx = -1
        for i in range(len(expr) - 1, -1, -1):
            ch = expr[i]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    open_idx = i
                    break
        if open_idx != -1:
            paren = open_idx
    head = expr[:paren].strip()
    if head in _TRIVIAL_FREE_CALLEES:
        return True
    if "." in head:
        method = head.rsplit(".", 1)[-1].strip()
        # Strip turbofish `::<...>` if present
        method = method.split("::<", 1)[0].strip()
        if method in _TRIVIAL_METHODS:
            return True
    return False


def _is_target_sink(expr: str) -> bool:
    """Return True if `expr` looks like an I/O, config, git, env, DB, or async sink."""
    return bool(_TARGET_SINK_RE.search(expr))


@dataclass(frozen=True)
class CacheCandidate:
    function: str
    file: str
    expression: str
    occurrence_lines: list[int]
    verdict: str  # "HAZARD_OR_UNKNOWN" | "no_local_syntactic_hazard"
    hazards: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_ts_functions_with_calls(
    source: str,
    *,
    include_tests: bool = False,
) -> list[tuple[str, list[tuple[int, str]], list[tuple[int, int, str, tuple[tuple[str, int], ...]]]]]:
    """Use tree-sitter-rust to extract `(fn_name, stmts, [(stmt_idx, call_line, expr, scope_sig), ...])`.

    Tracks disjoint `if let` / `while let` / `match` pattern binding scopes so two distinct
    variables sharing the same name (e.g. `path` in two separate `if let Some(path) = ...`
    blocks) are assigned distinct scope signatures and never paired as duplicate calls.
    """
    lang = tree_sitter.Language(tree_sitter_rust.language())
    parser = tree_sitter.Parser(lang)
    src_bytes = source.encode("utf-8")
    tree = parser.parse(src_bytes)
    out: list[tuple[str, list[tuple[int, str]], list[tuple[int, int, str, tuple[tuple[str, int], ...]]]]] = []
    scope_counter = 0

    def _next_scope_id() -> int:
        nonlocal scope_counter
        scope_counter += 1
        return scope_counter

    def _text(node: Any) -> str:
        return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def _collect_pattern_idents(pat_node: Any) -> set[str]:
        """Extract bound lowercase variable identifiers from a tree-sitter Rust pattern node."""
        bound: set[str] = set()
        if pat_node is None:
            return bound
        ntype = pat_node.type
        if ntype == "shorthand_field_identifier":
            tok = _text(pat_node)
            if tok and tok != "_" and not tok[0].isupper() and tok not in RUST_KEYWORDS:
                bound.add(tok)
            return bound
        if ntype == "identifier":
            # Skip path segments or struct field names; only take binding identifiers
            parent = pat_node.parent
            if parent is not None and parent.type in ("scoped_identifier", "field_pattern"):
                if parent.type == "field_pattern" and parent.child_by_field_name("pattern") is None:
                    # Shorthand `Foo { bar }` binds `bar`
                    tok = _text(pat_node)
                    if tok and tok != "_" and not tok[0].isupper() and tok not in RUST_KEYWORDS:
                        bound.add(tok)
                return bound
            tok = _text(pat_node)
            if tok and tok != "_" and not tok[0].isupper() and tok not in RUST_KEYWORDS:
                bound.add(tok)
            return bound
        if ntype in ("scoped_identifier", "type_identifier"):
            return bound
        for ch in pat_node.children:
            bound.update(_collect_pattern_idents(ch))
        return bound

    def _scope_sig_for_expr(raw_expr: str, bound_scopes: dict[str, int]) -> tuple[tuple[str, int], ...]:
        if not bound_scopes:
            return ()
        masked = mask_rust_comments_and_strings(raw_expr)
        idents = {tok for tok in IDENT_RE.findall(masked) if tok not in RUST_KEYWORDS}
        matched = [(ident, bound_scopes[ident]) for ident in idents if ident in bound_scopes]
        if not matched:
            return ()
        matched.sort()
        return tuple(matched)

    def _collect_calls(
        node: Any,
        stmt_idx: int,
        calls_out: list[tuple[int, int, str, tuple[tuple[str, int], ...]]],
        bound_scopes: dict[str, int],
    ) -> None:
        ntype = node.type
        if ntype in ("attribute_item", "inner_attribute_item", "function_item"):
            return

        if ntype in ("if_expression", "while_expression"):
            cond = node.child_by_field_name("condition")
            conseq = node.child_by_field_name("consequence")
            alt = node.child_by_field_name("alternative")
            inner_scopes = dict(bound_scopes)
            if cond is not None:
                if cond.type == "let_condition":
                    val_node = cond.child_by_field_name("value")
                    pat_node = cond.child_by_field_name("pattern")
                    if val_node is not None:
                        _collect_calls(val_node, stmt_idx, calls_out, bound_scopes)
                    bound_vars = _collect_pattern_idents(pat_node)
                    if bound_vars:
                        sid = _next_scope_id()
                        for v in bound_vars:
                            inner_scopes[v] = sid
                elif cond.type == "let_chain":
                    cur_scopes = dict(bound_scopes)
                    for ch in cond.children:
                        if ch.type == "let_condition":
                            val_node = ch.child_by_field_name("value")
                            pat_node = ch.child_by_field_name("pattern")
                            if val_node is not None:
                                _collect_calls(val_node, stmt_idx, calls_out, cur_scopes)
                            bound_vars = _collect_pattern_idents(pat_node)
                            if bound_vars:
                                sid = _next_scope_id()
                                for v in bound_vars:
                                    cur_scopes[v] = sid
                        else:
                            _collect_calls(ch, stmt_idx, calls_out, cur_scopes)
                    inner_scopes = cur_scopes
                else:
                    _collect_calls(cond, stmt_idx, calls_out, bound_scopes)
            if conseq is not None:
                _collect_calls(conseq, stmt_idx, calls_out, inner_scopes)
            if alt is not None:
                # `else` / `else if` does NOT inherit the `if let` bindings
                _collect_calls(alt, stmt_idx, calls_out, bound_scopes)
            return

        if ntype == "match_arm":
            pat_node = node.child_by_field_name("pattern")
            val_node = node.child_by_field_name("value")
            arm_scopes = dict(bound_scopes)
            bound_vars = _collect_pattern_idents(pat_node)
            if bound_vars:
                sid = _next_scope_id()
                for v in bound_vars:
                    arm_scopes[v] = sid
            # Visit guard expression inside match_pattern if present (under arm_scopes)
            if pat_node is not None:
                guard = pat_node.child_by_field_name("condition")
                if guard is not None:
                    _collect_calls(guard, stmt_idx, calls_out, arm_scopes)
            if val_node is not None:
                _collect_calls(val_node, stmt_idx, calls_out, arm_scopes)
            return

        if ntype in ("call_expression", "method_call_expression"):
            # Include trailing `.await` if immediately wrapped by an `await_expression`
            target_node = node
            if node.parent is not None and node.parent.type == "await_expression":
                target_node = node.parent
            raw_expr = " ".join(_text(target_node).strip().split())
            if raw_expr and len(raw_expr) <= 160:
                calls_out.append(
                    (
                        stmt_idx,
                        target_node.start_point[0] + 1,
                        raw_expr,
                        _scope_sig_for_expr(raw_expr, bound_scopes),
                    )
                )
        for ch in node.children:
            _collect_calls(ch, stmt_idx, calls_out, bound_scopes)

    def walk(node: Any, in_test: bool = False) -> None:
        cur_test = in_test
        if node.type in ("mod_item", "function_item", "impl_item") and _node_has_test_attr(node, src_bytes):
            cur_test = True
        if cur_test and not include_tests:
            return
        if node.type == "function_item":
            name_node = node.child_by_field_name("name")
            body_node = node.child_by_field_name("body")
            if name_node is not None and body_node is not None:
                fn_name = _text(name_node)
                stmts: list[tuple[int, str]] = []
                calls: list[tuple[int, int, str, tuple[tuple[str, int], ...]]] = []
                for ch in body_node.children:
                    if not ch.is_named or ch.type in ("line_comment", "block_comment") or ch.type in NON_EXEC_ITEM_TYPES:
                        continue
                    raw = _text(ch).strip()
                    if raw:
                        stmt_idx = len(stmts)
                        stmts.append((ch.start_point[0] + 1, raw))
                        _collect_calls(ch, stmt_idx, calls, {})
                out.append((fn_name, stmts, calls))
        for ch in node.children:
            walk(ch, in_test=cur_test)

    walk(tree.root_node, in_test=False)
    return out


def audit_rust_source(
    source: str,
    file_label: str = "<memory>",
    *,
    include_all_calls: bool = False,
    include_tests: bool = False,
) -> dict[str, Any]:
    """Audit repeated call expressions in Rust functions for caching hazards."""
    candidates: list[CacheCandidate] = []

    if HAS_TREE_SITTER:
        fn_entries = _extract_ts_functions_with_calls(source, include_tests=include_tests)
    else:
        fn_entries = []
        for blk in extract_function_blocks(source):
            if blk.is_test and not include_tests:
                continue
            stmts = [(s.line, s.text) for s in blk.statements]
            calls: list[tuple[int, int, str, tuple[tuple[str, int], ...]]] = []
            for idx, (ln, stmt) in enumerate(stmts):
                stmt_masked = mask_rust_comments_and_strings(stmt)
                for m in _CANDIDATE_CALL_RE.finditer(stmt_masked):
                    raw_expr = " ".join(stmt[m.start() : m.end()].split())
                    call_ln = ln + stmt.count("\n", 0, m.start())
                    calls.append((idx, call_ln, raw_expr, ()))
            fn_entries.append((blk.name, stmts, calls))

    for fn_name, stmts, calls in fn_entries:
        if not calls:
            continue

        # Pre-compute masked statements and per-statement writes ONCE per function (O(S), not O(C*S))
        masked_stmts = [mask_rust_comments_and_strings(s) for _, s in stmts]
        stmt_writes = [reads_and_writes(s)[1] for _, s in stmts]

        expr_occurrences: dict[tuple[str, tuple[tuple[str, int], ...]], list[tuple[int, int]]] = defaultdict(list)
        for stmt_idx, call_ln, expr, scope_sig in calls:
            if _is_trivial_call(expr):
                continue
            if not include_all_calls and not _is_target_sink(expr):
                continue
            expr_occurrences[(expr, scope_sig)].append((stmt_idx, call_ln))

        for (expr, _scope_sig), occs in sorted(expr_occurrences.items()):
            if len(occs) < 2:
                continue
            first_idx = occs[0][0]
            last_idx = occs[-1][0]
            span_masked = "\n".join(masked_stmts[first_idx : last_idx + 1])
            intervening_masked = "\n".join(masked_stmts[first_idx + 1 : last_idx])

            hazards: list[str] = []
            if TRY_OP_RE.search(span_masked):
                hazards.append("error_short_circuit_try_operator: `?` may alter error/retry semantics if cached")

            if AWAIT_RE.search(span_masked):
                hazards.append("await_suspension_point: `.await` across span may mutate external/shared state")

            if UNSAFE_RE.search(span_masked):
                hazards.append("unsafe_code: `unsafe` in span may invalidate cached value")

            macros = sorted(set(MACRO_CALL_RE.findall(span_masked)))
            if macros:
                hazards.append(f"macro_invocation: unexpanded macro(s) {', '.join(m.strip() for m in macros[:4])}")

            im_hits = sorted(set(INTERIOR_MUT_RE.findall(span_masked)))
            if im_hits:
                hazards.append(f"interior_mutability: detected {', '.join(im_hits[:4])}")

            cf_hits = sorted(set(CONTROL_FLOW_RE.findall(span_masked)))
            if cf_hits:
                hazards.append(f"control_flow: loops or branches ({', '.join(cf_hits)}) across occurrences")

            if MUT_BORROW_RE.search(span_masked):
                hazards.append("mutable_borrow: `&mut` in span may invalidate cached value")

            mut_hits = sorted(set(_MUTATION_CALL_RE.findall(span_masked)))
            if mut_hits:
                hazards.append(f"state_mutation: {', '.join(mut_hits)}")

            # Check intervening reassignments / shadowing `let` touching any identifier in `expr`
            expr_masked = mask_rust_comments_and_strings(expr)
            expr_idents = {
                tok for tok in IDENT_RE.findall(expr_masked) if tok not in RUST_KEYWORDS
            }
            intervening_writes: set[str] = set()
            for iv_idx in range(first_idx + 1, last_idx):
                intervening_writes.update(stmt_writes[iv_idx])
            mutated_inputs = sorted(expr_idents & intervening_writes)
            if mutated_inputs:
                hazards.append(
                    f"intervening_reassignment_or_shadowing: {', '.join(mutated_inputs)} modified between occurrences"
                )

            # Check for unanalyzed callees in intervening statements
            intervening_callees: set[str] = set()
            for cm in CALL_RE.finditer(intervening_masked):
                c = cm.group(1)
                if c not in KNOWN_PURE_HELPERS and c.split("::")[-1] not in KNOWN_PURE_HELPERS and c not in RUST_KEYWORDS:
                    intervening_callees.add(c)
            for mm in METHOD_CALL_RE.finditer(intervening_masked):
                mname = mm.group(1)
                if mname not in KNOWN_PURE_HELPERS:
                    intervening_callees.add(f".{mname}")
            if intervening_callees:
                hazards.append(
                    f"unanalyzed_intervening_callees: {', '.join(sorted(intervening_callees)[:5])}"
                )

            # Do NOT disqualify recognized target sinks with `unanalyzed_target_callee`
            if not _is_target_sink(expr):
                expr_callees: set[str] = set()
                for cm in CALL_RE.finditer(expr_masked):
                    c = cm.group(1)
                    if c not in KNOWN_PURE_HELPERS and c.split("::")[-1] not in KNOWN_PURE_HELPERS and c not in RUST_KEYWORDS:
                        expr_callees.add(c)
                for mm in METHOD_CALL_RE.finditer(expr_masked):
                    mname = mm.group(1)
                    if mname not in KNOWN_PURE_HELPERS:
                        expr_callees.add(f".{mname}")
                if expr_callees:
                    hazards.append(
                        f"unanalyzed_target_callee: cannot verify purity/idempotence of {', '.join(sorted(expr_callees)[:4])}"
                    )

            verdict = VERDICT_HAZARD if hazards else VERDICT_NO_LOCAL_HAZARD
            candidates.append(
                CacheCandidate(
                    function=fn_name,
                    file=file_label,
                    expression=expr,
                    occurrence_lines=[ln for _, ln in occs],
                    verdict=verdict,
                    hazards=hazards,
                )
            )

    no_hazard_count = sum(1 for c in candidates if c.verdict == VERDICT_NO_LOCAL_HAZARD)
    hazard_count = sum(1 for c in candidates if c.verdict == VERDICT_HAZARD)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "perfgate-cache-audit",
        "version": __version__,
        "stability": "experimental",
        "analysis_kind": "conservative_syntactic_heuristic_ranker",
        "formal_proof": False,
        "soundness_caveats": list(SOUNDNESS_CAVEATS),
        "file": file_label,
        "summary": {
            "candidates_evaluated": len(candidates),
            "no_local_syntactic_hazard": no_hazard_count,
            "hazard_or_unknown": hazard_count,
        },
        "candidates": [c.to_dict() for c in candidates],
    }


def audit_file(
    file_path: str | Path,
    *,
    include_all_calls: bool = False,
    include_tests: bool = False,
) -> dict[str, Any]:
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Rust source file not found: {file_path}")
    source = path.read_text(encoding="utf-8", errors="replace")
    return audit_rust_source(
        source,
        str(path),
        include_all_calls=include_all_calls,
        include_tests=include_tests,
    )


def format_human(result: dict[str, Any], *, show_all: bool = False) -> str:
    s = result["summary"]
    lines = [
        f"perfgate cache-audit [experimental] ({result['analysis_kind']}): {s['candidates_evaluated']} candidate(s) "
        f"-> {s['no_local_syntactic_hazard']} no_local_syntactic_hazard, "
        f"{s['hazard_or_unknown']} HAZARD_OR_UNKNOWN"
    ]
    for c in result["candidates"]:
        if not show_all and c["verdict"] != VERDICT_NO_LOCAL_HAZARD:
            continue
        lines.append(
            f"  [{c['verdict']}] {c['function']} lines={c['occurrence_lines']} `{c['expression']}`"
            + (f" — {'; '.join(c['hazards'])}" if c["hazards"] else "")
        )
    if not show_all and s["hazard_or_unknown"] > 0:
        lines.append(
            f"  ({s['hazard_or_unknown']} HAZARD_OR_UNKNOWN candidate(s) hidden; pass --all to display)"
        )
    return "\n".join(lines)
