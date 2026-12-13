"""[Experimental] Conservative syntactic heuristic candidate ranker for Rust reordering / `tokio::join!`.

ZERO Z3 / ZERO formal-proof theater:
  This module is an honest syntactic heuristic candidate ranker. It NEVER claims
  formal semantic equivalence. Instead, it flags any adjacent statement pair with
  potential reordering hazards as `HAZARD_OR_UNKNOWN`:
    - `?` error short-circuiting (changes error precedence / short-circuit behavior)
    - `unsafe` blocks/expressions
    - Macro invocations (`foo!(...)`, `bar![...]`, `baz!{...}`)
    - Bare `.await` suspension points (side-effect & cancellation ordering)
    - `/` or `%` (division/modulo panic-on-zero or overflow ordering hazard)
    - Interior mutability (`Arc<Mutex<_>>`, `RwLock`, `Atomic*`, `Cell`,
      `RefCell`, `OnceLock`, `OnceCell`, `LazyLock`)
    - Loops / branches / non-local control flow (`for`, `while`, `loop`, `if`,
      `match`, `return`, `break`, `continue`)
    - Mutable borrows (`&mut`) or local RAW/WAR/WAW data dependencies (including
      destructuring `let (a, b) = ...`, index writes `arr[i] = ...`, field writes `s.f = ...`)
    - Potential move / use-after-move overlaps (`reads_a & reads_b` when not `&`-borrowed)
    - Unanalyzed cross-function callees (including user-overridable trait methods
      like `.clone()`, `.into()`, `.to_string()`, `.map()`)

  Only pairs with zero detected local syntactic hazards receive
  `no_local_syntactic_hazard`, always accompanied by explicit soundness caveats.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from perfgate import __version__
from perfgate.rust_lex import mask_rust_comments_and_strings
from perfgate.rust_syntax import (
    AWAIT_RE,
    CALL_RE,
    CONTROL_FLOW_RE,
    DIV_MOD_RE,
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
    has_unborrowed_use,
    reads_and_writes,
)

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class StatementPairAssessment:
    function: str
    file: str
    stmt_a_line: int
    stmt_b_line: int
    stmt_a: str
    stmt_b: str
    verdict: str  # "HAZARD_OR_UNKNOWN" | "no_local_syntactic_hazard"
    hazards: list[str]
    involves_await: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_statement_pair(
    stmt_a: str,
    stmt_b: str,
    *,
    function: str = "<snippet>",
    file: str = "<memory>",
    stmt_a_line: int = 1,
    stmt_b_line: int = 2,
    allow_pure_callees: set[str] | None = None,
) -> StatementPairAssessment:
    """Conservatively assess whether two adjacent Rust statements have local syntactic hazards."""
    hazards: list[str] = []
    masked_a = mask_rust_comments_and_strings(stmt_a)
    masked_b = mask_rust_comments_and_strings(stmt_b)
    combined = f"{masked_a}\n{masked_b}"

    # 1. `?` error short-circuiting
    if TRY_OP_RE.search(masked_a) or TRY_OP_RE.search(masked_b):
        hazards.append("error_short_circuit_try_operator: `?` alters error precedence and short-circuiting")

    # 2. `unsafe`
    if UNSAFE_RE.search(combined):
        hazards.append("unsafe_code: `unsafe` block or expression may perform unchecked memory/FFI effects")

    # 3. Macro invocations
    macros = sorted(set(MACRO_CALL_RE.findall(combined)))
    if macros:
        hazards.append(f"macro_invocation: unexpanded macro(s) {', '.join(m.strip() for m in macros[:4])}")

    # 4. Bare `.await` suspension points
    if AWAIT_RE.search(masked_a) or AWAIT_RE.search(masked_b):
        hazards.append("await_suspension_point: `.await` polls a future with unanalyzed side effects and cancellation")

    # 5. Division/modulo potential panic hazard
    if DIV_MOD_RE.search(combined):
        hazards.append("arithmetic_panic_hazard: `/` or `%` can panic on zero/overflow, changing panic order")

    # 6. Interior mutability primitives
    im_matches = sorted(set(INTERIOR_MUT_RE.findall(combined)))
    if im_matches:
        hazards.append(f"interior_mutability: detected {', '.join(im_matches[:4])}")

    # 7. Loops / branches / non-local control flow
    cf_matches = sorted(set(CONTROL_FLOW_RE.findall(combined)))
    if cf_matches:
        hazards.append(f"control_flow: detected {', '.join(cf_matches)}")

    # 8. Mutable borrows
    if MUT_BORROW_RE.search(masked_a) or MUT_BORROW_RE.search(masked_b):
        hazards.append("mutable_borrow: `&mut` may alias or mutate shared state")

    # 9. Local data dependencies (RAW / WAR / WAW) and move/use-after-move overlap
    reads_a, writes_a = reads_and_writes(stmt_a)
    reads_b, writes_b = reads_and_writes(stmt_b)
    raw = sorted(writes_a & reads_b)
    war = sorted(reads_a & writes_b)
    waw = sorted(writes_a & writes_b)
    if raw:
        hazards.append(f"data_dependency_RAW: statement B reads {', '.join(raw)} written by A")
    if war:
        hazards.append(f"data_dependency_WAR: statement B writes {', '.join(war)} read by A")
    if waw:
        hazards.append(f"data_dependency_WAW: both statements write {', '.join(waw)}")

    shared_reads = sorted(
        ident
        for ident in (reads_a & reads_b)
        if not ident[0].isupper()
        and (has_unborrowed_use(masked_a, ident) or has_unborrowed_use(masked_b, ident))
    )
    if shared_reads:
        hazards.append(
            f"potential_move_overlap: both statements use {', '.join(shared_reads)} by value (non-Copy move hazard)"
        )

    # 10. Unanalyzed cross-function callees
    pure = KNOWN_PURE_HELPERS | (allow_pure_callees or set())
    callees: set[str] = set()
    for text in (masked_a, masked_b):
        for cm in CALL_RE.finditer(text):
            callee = cm.group(1)
            short = callee.split("::")[-1]
            if callee not in pure and short not in pure and callee not in RUST_KEYWORDS:
                callees.add(callee)
        for mm in METHOD_CALL_RE.finditer(text):
            mname = mm.group(1)
            if mname not in pure:
                callees.add(f".{mname}")
    if callees:
        hazards.append(
            f"unanalyzed_callees: cannot verify side effects of {', '.join(sorted(callees)[:5])}"
        )

    involves_await = bool(AWAIT_RE.search(masked_a) or AWAIT_RE.search(masked_b))
    verdict = VERDICT_HAZARD if hazards else VERDICT_NO_LOCAL_HAZARD
    return StatementPairAssessment(
        function=function,
        file=file,
        stmt_a_line=stmt_a_line,
        stmt_b_line=stmt_b_line,
        stmt_a=" ".join(stmt_a.split()),
        stmt_b=" ".join(stmt_b.split()),
        verdict=verdict,
        hazards=hazards,
        involves_await=involves_await,
    )


def analyze_rust_source(
    source: str,
    file_label: str = "<memory>",
    await_only: bool = False,
    allow_pure_callees: set[str] | None = None,
) -> dict[str, Any]:
    """Scan adjacent statement pairs across all functions in a Rust file."""
    candidates: list[StatementPairAssessment] = []
    for fn_name, stmts in extract_functions_and_statements(source):
        for i in range(len(stmts) - 1):
            ln_a, s_a = stmts[i]
            ln_b, s_b = stmts[i + 1]
            if await_only and (".await" not in s_a and ".await" not in s_b):
                continue
            candidates.append(
                assess_statement_pair(
                    s_a,
                    s_b,
                    function=fn_name,
                    file=file_label,
                    stmt_a_line=ln_a,
                    stmt_b_line=ln_b,
                    allow_pure_callees=allow_pure_callees,
                )
            )

    no_hazard_count = sum(1 for c in candidates if c.verdict == VERDICT_NO_LOCAL_HAZARD)
    hazard_count = sum(1 for c in candidates if c.verdict == VERDICT_HAZARD)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "perfgate-commute",
        "version": __version__,
        "stability": "experimental",
        "analysis_kind": "conservative_syntactic_heuristic_ranker",
        "formal_proof": False,
        "soundness_caveats": list(SOUNDNESS_CAVEATS),
        "file": file_label,
        "summary": {
            "pairs_evaluated": len(candidates),
            "no_local_syntactic_hazard": no_hazard_count,
            "hazard_or_unknown": hazard_count,
        },
        "candidates": [c.to_dict() for c in candidates],
    }


def analyze_file(
    file_path: str | Path,
    await_only: bool = False,
    allow_pure_callees: set[str] | None = None,
) -> dict[str, Any]:
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Rust source file not found: {file_path}")
    source = path.read_text(encoding="utf-8", errors="replace")
    return analyze_rust_source(
        source,
        file_label=str(path),
        await_only=await_only,
        allow_pure_callees=allow_pure_callees,
    )


def format_human(result: dict[str, Any], *, show_all: bool = False) -> str:
    s = result["summary"]
    lines = [
        f"perfgate commute [experimental] ({result['analysis_kind']}): {s['pairs_evaluated']} pair(s) "
        f"-> {s['no_local_syntactic_hazard']} no_local_syntactic_hazard, "
        f"{s['hazard_or_unknown']} HAZARD_OR_UNKNOWN"
    ]
    shown = 0
    for c in result["candidates"]:
        if not show_all and c["verdict"] != VERDICT_NO_LOCAL_HAZARD:
            continue
        shown += 1
        lines.append(
            f"  [{c['verdict']}] {c['function']} L{c['stmt_a_line']}<->L{c['stmt_b_line']}"
            + (f" — {'; '.join(c['hazards'])}" if c["hazards"] else "")
        )
    if not show_all and s["hazard_or_unknown"] > 0:
        lines.append(
            f"  ({s['hazard_or_unknown']} HAZARD_OR_UNKNOWN pair(s) hidden; pass --all to display)"
        )
    return "\n".join(lines)
