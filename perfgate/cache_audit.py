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
    - Unanalyzed cross-function callees between repeated calls or in the target

  Only candidates with no detected local syntactic hazard receive
  `no_local_syntactic_hazard`, always with explicit soundness caveats.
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
    IDENT_RE,
    INTERIOR_MUT_RE,
    KNOWN_PURE_HELPERS,
    MACRO_CALL_RE,
    METHOD_CALL_RE,
    MUT_BORROW_RE,
    RUST_KEYWORDS,
    SOUNDNESS_CAVEATS,
    TRY_OP_RE,
    UNSAFE_RE,
    VERDICT_HAZARD,
    VERDICT_NO_LOCAL_HAZARD,
    extract_functions_and_statements,
    reads_and_writes,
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


def audit_rust_source(source: str, file_label: str = "<memory>") -> dict[str, Any]:
    """Audit repeated call expressions in Rust functions for caching hazards."""
    candidates: list[CacheCandidate] = []

    for fn_name, stmts in extract_functions_and_statements(source):
        expr_occurrences: dict[str, list[tuple[int, int, str]]] = defaultdict(list)

        for idx, (ln, stmt) in enumerate(stmts):
            stmt_masked = mask_rust_comments_and_strings(stmt)
            for m in _CANDIDATE_CALL_RE.finditer(stmt_masked):
                raw_expr = stmt[m.start() : m.end()]
                expr = " ".join(raw_expr.split())
                expr_occurrences[expr].append((idx, ln, stmt))

        for expr, occs in sorted(expr_occurrences.items()):
            if len(occs) < 2:
                continue
            first_idx = occs[0][0]
            last_idx = occs[-1][0]
            span_stmts = [stmts[i][1] for i in range(first_idx, last_idx + 1)]
            intervening_stmts = [stmts[i][1] for i in range(first_idx + 1, last_idx)]
            span_masked = "\n".join(mask_rust_comments_and_strings(s) for s in span_stmts)
            intervening_masked = "\n".join(
                mask_rust_comments_and_strings(s) for s in intervening_stmts
            )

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
            for iv_stmt in intervening_stmts:
                _, w = reads_and_writes(iv_stmt)
                intervening_writes.update(w)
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

            # Check if the repeated expression itself calls an unanalyzed external function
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
                    occurrence_lines=[ln for _, ln, _ in occs],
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


def audit_file(file_path: str | Path) -> dict[str, Any]:
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Rust source file not found: {file_path}")
    source = path.read_text(encoding="utf-8", errors="replace")
    return audit_rust_source(source, str(path))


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
