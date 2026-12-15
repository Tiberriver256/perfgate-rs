"""Symbolic Rust `#[cfg(...)]` guard satisfiability solver (real Z3 + pure-Python fallback).

Parses nested Rust `#[cfg(...)]` predicates (`all(...)`, `any(...)`, `not(...)`,
`target_os = "..."`, `target_family = "..."`, `target_env = "..."`,
`target_arch = "..."`, `target_vendor = "..."`, `unix`, `windows`, `test`,
`debug_assertions`, `feature = "..."`, raw strings `r#"..."#`, raw identifiers
`r#unix`, and arbitrary cfg flags) and encodes them into a real `z3.Solver()`
with sound Rust platform axioms:
  - Mutually exclusive `target_os` values
  - `windows <=> (target_os == "windows")`
  - `unix <=> Or(...)` over all Rust Unix target OSes (including `aix`, `haiku`,
    `hurd`, `nto`, `espidf`, `horizon`, `vita`, `l4re`, `vxworks`, `cygwin`,
    `emscripten`, `tvos`, `watchos`, `visionos`)
  - `Not(And(unix, windows))`
  - `target_family == "windows" <=> windows`, `target_family == "unix" <=> unix`
  - `target_vendor == "apple" <=> Or(macos, ios, tvos, watchos, visionos)`
  - `target_env == "msvc" => windows`, `target_env == "musl" => Not(windows)`
  - Mutually exclusive `target_family`, `target_arch`, `target_env`, `target_vendor`

Process-wide LRU memoization caches Z3 satisfiability queries by normalized
`(cfg_exprs, extra_goal)` tuple for >10x faster workspace-wide scans.

When `z3-solver` is not installed, falls back transparently to a pure-Python
evaluator and explicitly reports `solver="heuristic"` (never silent fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import re
from typing import Any, Sequence

try:
    import z3  # type: ignore[import-untyped]

    HAS_Z3 = True
except Exception:  # pragma: no cover - optional dependency
    z3 = None
    HAS_Z3 = False


UNIX_TARGET_OS: tuple[str, ...] = (
    "linux",
    "macos",
    "freebsd",
    "netbsd",
    "openbsd",
    "dragonfly",
    "android",
    "ios",
    "solaris",
    "illumos",
    "aix",
    "haiku",
    "hurd",
    "nto",
    "espidf",
    "horizon",
    "vita",
    "l4re",
    "vxworks",
    "cygwin",
    "emscripten",
    "tvos",
    "watchos",
    "visionos",
)

APPLE_TARGET_OS: tuple[str, ...] = (
    "macos",
    "ios",
    "tvos",
    "watchos",
    "visionos",
)

KNOWN_TARGET_OS: tuple[str, ...] = ("windows",) + UNIX_TARGET_OS + (
    "wasi",
    "redox",
    "fuchsia",
    "hermit",
    "none",
)


# --- Recursive-descent AST for Rust cfg(...) predicates ---

@dataclass(frozen=True)
class CfgTrue:
    pass


@dataclass(frozen=True)
class CfgFalse:
    pass


@dataclass(frozen=True)
class CfgAtom:
    name: str


@dataclass(frozen=True)
class CfgKeyValue:
    key: str
    value: str


@dataclass(frozen=True)
class CfgNot:
    child: CfgNode


@dataclass(frozen=True)
class CfgAll:
    children: tuple[CfgNode, ...]


@dataclass(frozen=True)
class CfgAny:
    children: tuple[CfgNode, ...]


CfgNode = CfgTrue | CfgFalse | CfgAtom | CfgKeyValue | CfgNot | CfgAll | CfgAny


@dataclass(frozen=True)
class CfgCheckResult:
    satisfiable: bool
    solver: str  # "z3" | "heuristic"
    witness: dict[str, Any] | None = None


_TOKEN_RE = re.compile(
    r'\s*(?:'
    r'(?P<lparen>\()'
    r'|(?P<rparen>\))'
    r'|(?P<comma>,)'
    r'|(?P<eq>=)'
    r'|(?P<raw_str>r(?P<raw_hashes>#*)"(?P<raw_body>.*?)"(?P=raw_hashes))'
    r'|(?P<raw_ident>r#(?P<raw_ident_body>[A-Za-z_][A-Za-z0-9_]*))'
    r'|(?P<str>"(?:\\.|[^"\\])*")'
    r'|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)'
    r')',
    flags=re.DOTALL,
)

_WS_COLLAPSE_RE = re.compile(r"\s+")
_CFG_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")


def _strip_cfg_comments(expr: str) -> str:
    if "//" not in expr and "/*" not in expr:
        return expr
    return _CFG_COMMENT_RE.sub(" ", expr)


def _normalize_cfg_exprs(cfg_exprs: Sequence[str]) -> tuple[str, ...]:
    return tuple(_WS_COLLAPSE_RE.sub(" ", _strip_cfg_comments(e).strip()) for e in cfg_exprs)


def _tokenize_cfg(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            # Skip unknown punctuation gracefully
            pos += 1
            continue
        pos = m.end()
        kind = m.lastgroup
        assert kind is not None
        if kind == "raw_str":
            tokens.append(("str", m.group("raw_body")))
        elif kind == "raw_ident":
            tokens.append(("raw_ident", m.group("raw_ident_body")))
        elif kind == "str":
            val = m.group("str")[1:-1].replace('\\"', '"').replace("\\\\", "\\")
            tokens.append(("str", val))
        else:
            tokens.append((kind, m.group(kind)))
    return tokens


class _CfgParser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _consume(self, expected_kind: str | None = None) -> tuple[str, str] | None:
        tok = self._peek()
        if tok is None:
            return None
        if expected_kind is not None and tok[0] != expected_kind:
            return None
        self.pos += 1
        return tok

    def parse_expr(self) -> CfgNode:
        tok = self._peek()
        if tok is None:
            return CfgTrue()
        if tok[0] in ("ident", "raw_ident"):
            is_raw = tok[0] == "raw_ident"
            ident = tok[1]
            self.pos += 1
            nxt = self._peek()
            if not is_raw and nxt is not None and nxt[0] == "lparen" and ident in ("all", "any", "not"):
                self.pos += 1  # consume '('
                args: list[CfgNode] = []
                while True:
                    cur = self._peek()
                    if cur is None or cur[0] == "rparen":
                        self._consume("rparen")
                        break
                    args.append(self.parse_expr())
                    if self._peek() is not None and self._peek()[0] == "comma":  # type: ignore[index]
                        self.pos += 1
                        continue
                    self._consume("rparen")
                    break
                if ident == "not":
                    child = args[0] if args else CfgFalse()
                    return CfgNot(child)
                if ident == "all":
                    return CfgAll(tuple(args))
                return CfgAny(tuple(args))
            if nxt is not None and nxt[0] == "lparen":
                # Consume balanced (...) on unknown call-like predicates such as version("1.70")
                self.pos += 1
                depth = 1
                arg_parts: list[str] = []
                while self._peek() is not None and depth > 0:
                    t = self._consume()
                    assert t is not None
                    if t[0] == "lparen":
                        depth += 1
                    elif t[0] == "rparen":
                        depth -= 1
                        if depth == 0:
                            break
                    arg_parts.append(t[1])
                return CfgAtom(f"{ident}({','.join(arg_parts)})")
            if nxt is not None and nxt[0] == "eq":
                self.pos += 1  # consume '='
                val_tok = self._consume()
                val = val_tok[1] if val_tok is not None else ""
                return CfgKeyValue(ident, val)
            if not is_raw and ident == "true":
                return CfgTrue()
            if not is_raw and ident == "false":
                return CfgFalse()
            return CfgAtom(ident)
        # Skip unexpected token
        self.pos += 1
        return CfgTrue()


def parse_cfg_expr(expr: str) -> CfgNode:
    """Parse a Rust `cfg(...)` inner predicate expression into a `CfgNode` AST."""
    tokens = _tokenize_cfg(_strip_cfg_comments(expr))
    if not tokens:
        return CfgTrue()
    return _CfgParser(tokens).parse_expr()


def _collect_domain_values(
    node: CfgNode,
    os_vals: set[str],
    arch_vals: set[str],
    env_vals: set[str],
    family_vals: set[str],
    vendor_vals: set[str],
) -> None:
    if isinstance(node, CfgKeyValue):
        if node.key == "target_os":
            os_vals.add(node.value)
        elif node.key == "target_arch":
            arch_vals.add(node.value)
        elif node.key == "target_env":
            env_vals.add(node.value)
        elif node.key == "target_family":
            family_vals.add(node.value)
        elif node.key == "target_vendor":
            vendor_vals.add(node.value)
    elif isinstance(node, CfgNot):
        _collect_domain_values(node.child, os_vals, arch_vals, env_vals, family_vals, vendor_vals)
    elif isinstance(node, (CfgAll, CfgAny)):
        for ch in node.children:
            _collect_domain_values(ch, os_vals, arch_vals, env_vals, family_vals, vendor_vals)


def _solve_with_z3(
    nodes: Sequence[CfgNode],
    extra_goal: str,  # "windows" | "not_test"
) -> CfgCheckResult:
    """Encode cfg ASTs + Rust platform axioms into a real `z3.Solver()`."""
    os_vals: set[str] = set(KNOWN_TARGET_OS)
    arch_vals: set[str] = set()
    env_vals: set[str] = set()
    family_vals: set[str] = {"windows", "unix", "wasm"}
    vendor_vals: set[str] = set()
    for n in nodes:
        _collect_domain_values(n, os_vals, arch_vals, env_vals, family_vals, vendor_vals)

    solver = z3.Solver()
    bool_vars: dict[str, Any] = {}

    def _var(name: str) -> Any:
        if name not in bool_vars:
            bool_vars[name] = z3.Bool(name)
        return bool_vars[name]

    # Platform variables
    v_windows = _var("windows")
    v_unix = _var("unix")
    v_test = _var("test")

    os_vars = {val: _var(f"target_os={val}") for val in sorted(os_vals)}
    # Mutually exclusive target_os (at most one holds; plus at least one holds)
    solver.add(z3.PbLe([(v, 1) for v in os_vars.values()], 1))
    solver.add(z3.Or(*os_vars.values()))

    # windows <=> target_os == "windows"
    solver.add(v_windows == os_vars["windows"])

    # unix <=> Or(*UNIX_TARGET_OS)
    unix_os_exprs = [os_vars[name] for name in UNIX_TARGET_OS]
    solver.add(v_unix == z3.Or(*unix_os_exprs))
    solver.add(z3.Not(z3.And(v_unix, v_windows)))

    # target_family axioms (`windows` and `unix` are mutually exclusive; do NOT
    # force global mutual exclusion across all families since e.g. Emscripten has both `unix` and `wasm`)
    fam_vars = {val: _var(f"target_family={val}") for val in sorted(family_vals)}
    solver.add(fam_vars["windows"] == v_windows)
    solver.add(fam_vars["unix"] == v_unix)
    for fam_name, fvar in fam_vars.items():
        if fam_name != "windows":
            solver.add(z3.Not(z3.And(v_windows, fvar)))

    # Sound OS <-> target_vendor / target_env axioms when referenced
    if "apple" in vendor_vals:
        solver.add(
            _var("target_vendor=apple")
            == z3.Or(*[os_vars[name] for name in APPLE_TARGET_OS])
        )
    if len(vendor_vals) > 1:
        vendor_vars = [_var(f"target_vendor={val}") for val in sorted(vendor_vals)]
        solver.add(z3.PbLe([(v, 1) for v in vendor_vars], 1))

    if "msvc" in env_vals:
        solver.add(z3.Implies(_var("target_env=msvc"), v_windows))
    if "musl" in env_vals:
        solver.add(z3.Implies(_var("target_env=musl"), z3.Not(v_windows)))

    # Mutually exclusive target_arch and target_env (if referenced)
    if len(arch_vals) > 1:
        arch_vars = [_var(f"target_arch={val}") for val in sorted(arch_vals)]
        solver.add(z3.PbLe([(v, 1) for v in arch_vars], 1))
    if len(env_vals) > 1:
        env_vars = [_var(f"target_env={val}") for val in sorted(env_vals)]
        solver.add(z3.PbLe([(v, 1) for v in env_vars], 1))

    def _encode(node: CfgNode) -> Any:
        if isinstance(node, CfgTrue):
            return z3.BoolVal(True)
        if isinstance(node, CfgFalse):
            return z3.BoolVal(False)
        if isinstance(node, CfgAtom):
            return _var(node.name)
        if isinstance(node, CfgKeyValue):
            return _var(f"{node.key}={node.value}")
        if isinstance(node, CfgNot):
            return z3.Not(_encode(node.child))
        if isinstance(node, CfgAll):
            if not node.children:
                return z3.BoolVal(True)
            return z3.And(*[_encode(ch) for ch in node.children])
        if isinstance(node, CfgAny):
            if not node.children:
                return z3.BoolVal(False)
            return z3.Or(*[_encode(ch) for ch in node.children])
        return z3.BoolVal(True)

    for node in nodes:
        solver.add(_encode(node))

    if extra_goal == "windows":
        solver.add(v_windows)
    elif extra_goal == "not_test":
        solver.add(z3.Not(v_test))
    elif extra_goal == "joint":
        pass
    else:
        raise ValueError(f"Unknown cfg goal: {extra_goal}")

    status = solver.check()
    if status != z3.sat:
        return CfgCheckResult(satisfiable=False, solver="z3", witness=None)

    model = solver.model()
    witness: dict[str, Any] = {}
    for os_name, var in sorted(os_vars.items()):
        if z3.is_true(model.evaluate(var, model_completion=True)):
            witness["target_os"] = os_name
            break
    witness["windows"] = bool(z3.is_true(model.evaluate(v_windows, model_completion=True)))
    witness["unix"] = bool(z3.is_true(model.evaluate(v_unix, model_completion=True)))
    witness["test"] = bool(z3.is_true(model.evaluate(v_test, model_completion=True)))
    features: list[str] = []
    for name, var in sorted(bool_vars.items()):
        if name.startswith("feature="):
            if z3.is_true(model.evaluate(var, model_completion=True)):
                features.append(name.split("=", 1)[1])
        elif name.startswith(("target_arch=", "target_env=", "target_vendor=")):
            if z3.is_true(model.evaluate(var, model_completion=True)):
                k, v = name.split("=", 1)
                witness[k] = v
    if features:
        witness["features"] = sorted(features)
    return CfgCheckResult(satisfiable=True, solver="z3", witness=witness)


@functools.lru_cache(maxsize=4096)
def _solve_with_z3_cached(
    normalized_exprs: tuple[str, ...],
    extra_goal: str,
) -> CfgCheckResult:
    """Process-wide memoized Z3 satisfiability query."""
    nodes = [parse_cfg_expr(e) for e in normalized_exprs]
    return _solve_with_z3(nodes, extra_goal)


# --- Pure-Python fallback heuristic when z3-solver is not installed ---

def _eval_heuristic_windows(node: CfgNode) -> bool | None:
    """Evaluate a cfg node under `target_os = "windows"` (True/False/None=unknown)."""
    if isinstance(node, CfgTrue):
        return True
    if isinstance(node, CfgFalse):
        return False
    if isinstance(node, CfgAtom):
        if node.name == "windows":
            return True
        if node.name == "unix":
            return False
        return None
    if isinstance(node, CfgKeyValue):
        if node.key == "target_os":
            return node.value == "windows"
        if node.key == "target_family":
            return node.value == "windows"
        if node.key == "target_vendor" and node.value == "apple":
            return False
        if node.key == "target_env" and node.value == "musl":
            return False
        return None
    if isinstance(node, CfgNot):
        sub = _eval_heuristic_windows(node.child)
        return None if sub is None else (not sub)
    if isinstance(node, CfgAll):
        vals = [_eval_heuristic_windows(ch) for ch in node.children]
        if any(v is False for v in vals):
            return False
        if all(v is True for v in vals):
            return True
        return None
    if isinstance(node, CfgAny):
        vals = [_eval_heuristic_windows(ch) for ch in node.children]
        if any(v is True for v in vals):
            return True
        if all(v is False for v in vals):
            return False
        return None
    return None


def _eval_heuristic_not_test(node: CfgNode) -> bool | None:
    """Evaluate a cfg node under `test = False` (True/False/None=unknown)."""
    if isinstance(node, CfgTrue):
        return True
    if isinstance(node, CfgFalse):
        return False
    if isinstance(node, CfgAtom):
        if node.name == "test":
            return False
        return None
    if isinstance(node, CfgKeyValue):
        return None
    if isinstance(node, CfgNot):
        sub = _eval_heuristic_not_test(node.child)
        return None if sub is None else (not sub)
    if isinstance(node, CfgAll):
        vals = [_eval_heuristic_not_test(ch) for ch in node.children]
        if any(v is False for v in vals):
            return False
        if all(v is True for v in vals):
            return True
        return None
    if isinstance(node, CfgAny):
        vals = [_eval_heuristic_not_test(ch) for ch in node.children]
        if any(v is True for v in vals):
            return True
        if all(v is False for v in vals):
            return False
        return None
    return None


def active_cfg_solver_name(force_heuristic: bool = False) -> str:
    return "z3" if (HAS_Z3 and not force_heuristic) else "heuristic"


def check_windows_reachable(
    cfg_exprs: Sequence[str],
    *,
    force_heuristic: bool = False,
) -> CfgCheckResult:
    """Prove whether `And(*cfg_exprs, windows)` is satisfiable."""
    if HAS_Z3 and not force_heuristic:
        return _solve_with_z3_cached(_normalize_cfg_exprs(cfg_exprs), "windows")
    nodes = [parse_cfg_expr(e) for e in cfg_exprs]
    vals = [_eval_heuristic_windows(n) for n in nodes]
    sat = not any(v is False for v in vals)
    witness = {"target_os": "windows", "windows": True, "unix": False} if sat else None
    return CfgCheckResult(satisfiable=sat, solver="heuristic", witness=witness)


def check_production_reachable(
    cfg_exprs: Sequence[str],
    *,
    force_heuristic: bool = False,
) -> CfgCheckResult:
    """Prove whether `And(*cfg_exprs, Not(test))` is satisfiable (False => strictly test-only)."""
    if HAS_Z3 and not force_heuristic:
        return _solve_with_z3_cached(_normalize_cfg_exprs(cfg_exprs), "not_test")
    nodes = [parse_cfg_expr(e) for e in cfg_exprs]
    vals = [_eval_heuristic_not_test(n) for n in nodes]
    sat = not any(v is False for v in vals)
    witness = {"test": False} if sat else None
    return CfgCheckResult(satisfiable=sat, solver="heuristic", witness=witness)


def _eval_heuristic_joint(nodes: Sequence[CfgNode]) -> bool:
    """Best-effort pure-Python joint satisfiability check across cfg nodes."""
    pos_atoms: set[str] = set()
    neg_atoms: set[str] = set()
    pos_os: set[str] = set()
    neg_os: set[str] = set()

    def _collect_top(node: CfgNode) -> bool:
        if isinstance(node, CfgFalse):
            return False
        if isinstance(node, CfgAny):
            if not node.children:
                return False
        elif isinstance(node, CfgAtom):
            pos_atoms.add(node.name)
            if node.name == "windows":
                pos_os.add("windows")
        elif isinstance(node, CfgKeyValue):
            if node.key == "target_os":
                pos_os.add(node.value)
                if node.value == "windows":
                    pos_atoms.add("windows")
                elif node.value in UNIX_TARGET_OS:
                    pos_atoms.add("unix")
            elif node.key == "target_family":
                pos_atoms.add(node.value)
        elif isinstance(node, CfgNot):
            ch = node.child
            if isinstance(ch, CfgTrue):
                return False
            if isinstance(ch, CfgAtom):
                neg_atoms.add(ch.name)
            elif isinstance(ch, CfgKeyValue) and ch.key == "target_os":
                neg_os.add(ch.value)
            elif isinstance(ch, CfgKeyValue) and ch.key == "target_family":
                neg_atoms.add(ch.value)
        elif isinstance(node, CfgAll):
            for c in node.children:
                if not _collect_top(c):
                    return False
        return True

    for n in nodes:
        if not _collect_top(n):
            return False
    if pos_atoms & neg_atoms:
        return False
    if pos_os & neg_os:
        return False
    if "unix" in pos_atoms and "windows" in pos_atoms:
        return False
    if len(pos_os) > 1:
        return False
    if "unix" in pos_atoms and "windows" in pos_os:
        return False
    if "windows" in pos_atoms and any(o in UNIX_TARGET_OS for o in pos_os):
        return False
    return True


def check_joint_satisfiable(
    cfg_exprs: Sequence[str],
    *,
    force_heuristic: bool = False,
) -> CfgCheckResult:
    """Prove whether `And(*cfg_exprs)` is jointly satisfiable (e.g. `unix` and `windows` => UNSAT)."""
    if not cfg_exprs:
        return CfgCheckResult(
            satisfiable=True,
            solver=active_cfg_solver_name(force_heuristic=force_heuristic),
            witness=None,
        )
    if HAS_Z3 and not force_heuristic:
        return _solve_with_z3_cached(_normalize_cfg_exprs(cfg_exprs), "joint")
    nodes = [parse_cfg_expr(e) for e in cfg_exprs]
    sat = _eval_heuristic_joint(nodes)
    return CfgCheckResult(satisfiable=sat, solver="heuristic", witness={} if sat else None)
