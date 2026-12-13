# perfgate-rs

**Catch Rust startup regressions before merge — in under a second, with zero required dependencies.**

`perfgate-rs` is a self-contained, MIT-licensed Python 3.11+ toolkit for guarding and optimizing Rust CLI and daemon startup latency. It pairs diff-scoped PR hygiene (`SARIF 2.1.0` + optional Z3 symbolic `#[cfg]` satisfiability) with Cargo workspace crate cone mapping, signature-first Rust inspection, trace-driven critical-path & CoZ virtual-speedup analysis, adversarial startup fuzzing, and exact treewidth DP patch selection.

## 1-Command Install

```bash
# Core CLI (zero required dependencies, Python 3.11+ stdlib only)
pip install git+https://github.com/Tiberriver256/perfgate-rs

# Optional extras: Tree-sitter AST (`ast`), SciPy HiGHS (`milp`), Z3 SMT (`smt`), or all
pip install 'perfgate-rs[all] @ git+https://github.com/Tiberriver256/perfgate-rs'

# Run directly without installing
uvx --from git+https://github.com/Tiberriver256/perfgate-rs perfgate --version
```

## Drop-In PR CI Gate (Copy-Paste)

```yaml
name: Startup Hygiene Gate
on:
  pull_request:
    paths: ["**/*.rs"]

permissions:
  contents: read
  security-events: write

jobs:
  perfgate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
        with:
          fetch-depth: 0
      - uses: Tiberriver256/perfgate-rs/.github/actions/perfgate@<RELEASE_COMMIT_SHA>
        with:
          target: .
          git-ref: origin/main
          sarif-file: perfgate.sarif
          fail-on-error: "true"
```

## Sample Output & Empirical Proof Receipt

Verbatim CLI output from `perfgate hygiene` and `perfgate critical-path`:

```text
$ perfgate hygiene bad.rs --fail-on-error
perfgate hygiene (cfg_solver=z3): scanned 1 Rust file(s) -> 1 error(s), 0 warning(s)
  [ERROR] RUST-ASYNC-BLOCKING bad.rs:1:28 — Blocking call `std::fs` inside `async fn f` (offload via spawn_blocking or use async equivalent)

$ perfgate hygiene /path/to/epem
perfgate hygiene (cfg_solver=z3): scanned 11 Rust file(s) -> 0 error(s), 0 warning(s)

$ perfgate critical-path dag.strace --format strace
perfgate critical-path (strace): 4 spans across 2 thread(s), measured makespan = 111.0 ms
  syscall:openat: spans=1, excl=100.0 ms, max_makespan_reduction=100.0 ms (90.09%), coz_slope@50%=0.9009
  syscall:read: spans=1, excl=10.0 ms, max_makespan_reduction=10.0 ms (9.009%), coz_slope@50%=0.0901
  syscall:clone: spans=1, excl=1.0 ms, max_makespan_reduction=1.0 ms (0.901%), coz_slope@50%=0.009
  syscall:wait4: spans=1, excl=100.0 ms, max_makespan_reduction=0.0 ms (0.0%), coz_slope@50%=0.0
```

Real `epem analyze` captures on `codex` startup under adversarial environments (full table in [`docs/OPENAI_HANDOFF.md`](docs/OPENAI_HANDOFF.md)):

| Adversarial Scenario | Syscalls | Double-Scans (`stat`→`open`) | Redundant Opens | Redundant Spawns | Recoverable Latency |
|---|---:|---:|---:|---:|---:|
| `large_skills_tree` (`thread/start`) | 4,850 | 495 | 526 | 6 | 20.73 ms |
| `deep_git_worktree` (`thread/start`) | 1,989 | 92 | 151 | 6 | 7.43 ms |
| `contended_sqlite_wal` (`thread/start`) | 1,577 | 72 | 98 | 5 | 6.76 ms |
| `enterprise_proxy_ca` (`thread/start`) | 1,341 | 75 | 101 | 5 | 7.48 ms |

## How `epem` and `perfgate-rs` Fit Together

[`epem`](https://github.com/Tiberriver256/epem) is the Rust syscall/environment emulator that records real startup traces; `perfgate-rs` is the static gate, cone mapper, trace analyzer, and fuzzer orchestration layer around it:

| Stage | Tool | Role |
|---|---|---|
| PR Gate (<1s) | `perfgate hygiene` + `perfgate/clippy/startup-clippy.toml` | Diff-scoped async-I/O, Z3 `#[cfg]` Windows-API, bidi, and spawn/guard checks (`SARIF 2.1.0`) |
| Discovery | `perfgate cone` + `perfgate read-rust` | Map shared Cargo workspace startup cones (`cargo metadata`) and inspect symbols by `file:line` |
| Measurement | `epem --profile enterprise-heavy` + `perfgate fuzz` | Capture reproducible traces under WAL lock contention, proxy CA bundles, and deep git worktrees |
| Triage & Selection | `epem analyze --baseline` + `perfgate critical-path` + `perfgate patch-dp` | Gate regressions, compute cross-thread CoZ virtual speedups, and select optimal patch sets |

## Install the Agent Skill (1 Line)

Bundle `perfgate/skill/SKILL.md` directly into your coding agent:

```bash
# Codex
mkdir -p ~/.codex/skills/perfgate-rs && curl -fsSL https://raw.githubusercontent.com/Tiberriver256/perfgate-rs/main/perfgate/skill/SKILL.md -o ~/.codex/skills/perfgate-rs/SKILL.md

# Claude Code
mkdir -p ~/.claude/skills/perfgate-rs && curl -fsSL https://raw.githubusercontent.com/Tiberriver256/perfgate-rs/main/perfgate/skill/SKILL.md -o ~/.claude/skills/perfgate-rs/SKILL.md

# Gemini CLI
mkdir -p ~/.gemini/skills/perfgate-rs && curl -fsSL https://raw.githubusercontent.com/Tiberriver256/perfgate-rs/main/perfgate/skill/SKILL.md -o ~/.gemini/skills/perfgate-rs/SKILL.md
```

## Non-Codex Verification (`epem`)

Verified out of the box on the standalone Rust repository [`epem`](https://github.com/Tiberriver256/epem) (zero Codex configuration required):

- `perfgate hygiene /path/to/epem --json`: scanned **11** Rust files (`cfg_solver: "z3"`) → **0** errors, **0** warnings (`schema_version: "1.0"`).
- `perfgate cone /path/to/epem --summary --json`: resolved **1** workspace crate (`epem`) cleanly via `cargo_metadata`.

## Scope, Non-Goals & Maintenance Policy

- **Tier 1 (Stable Core)**: `hygiene`, `cone`, `read-rust`, `fuzz`, `critical-path`, `select-patches` (alias `patch-dp`). Every `--json` payload emits `"schema_version": "1.0"` with consistent exit codes (`0` pass, `1` gate/regression/no-match, `2` CLI/config/I/O error).
- **Trace Parser Delegation Policy**:
  - **Tier 1 canonical AV/IO trace pipeline**: `epem analyze <trace> --emit-jsonl out.jsonl` → `perfgate critical-path out.jsonl --format epem` (or `perfgate critical-path <trace> --prefer-epem` for 1-step delegation on filesystem/spawn AV subsets, recording `"parser_backend": "epem_canonical"`).
  - **Tier 2 frozen best-effort full-syscall DAG parser**: built-in Python `strace`/`procmon` parser (`"parser_backend": "python_fallback"`), used by default for raw `strace`/`procmon` files because full critical-path DAG analysis needs non-AV syscalls (`read`, `write`, `clone`/`clone3`, `wait4`) that `epem`'s AV-focused model intentionally filters out.
- **Tier 2 (`[experimental]` Rankers)**: `commute` and `cache-audit` are conservative syntactic heuristic candidate rankers (`"stability": "experimental"`, `no_local_syntactic_hazard` vs. `HAZARD_OR_UNKNOWN`). They do **not** use Z3 and never claim formal proofs of behavioral equivalence, alias freedom, or `Drop` ordering. Default text output shows only clean candidates (pass `--all` / `--verbose` for hazard rows).
- **Where Real Z3 Is Used (Optional Extra `smt`)**: Z3 (`z3-solver>=4.12`) is strictly optional and used **only** where an SMT solver provides genuine value:
  1. `perfgate/cfg_smt.py` (in `hygiene`): symbolic satisfiability of nested Rust `#[cfg(...)]` / `#![cfg(...)]` stacks against Rust platform axioms (`target_os`, `target_family`, `unix`, `windows`, `test`), producing concrete counterexample witnesses. Falls back cleanly to a pure-Python heuristic and always reports `"cfg_solver": "z3" | "heuristic"`.
  2. `perfgate/patch_dp.py` (in `select-patches` / `patch-dp`): independent `z3.Optimize()` optimality verification (`--verifier z3|both|auto`) and minimal UNSAT-core diagnostics (`--explain-required`) explaining which conflicts or budgets block a required patch set.
- **Bundled Single-Source Assets**: Package assets live under `perfgate/presets/codex.toml`, `perfgate/clippy/startup-clippy.toml`, and `perfgate/skill/SKILL.md` (resolved via `importlib.resources` so `--preset codex` works from installed wheels and `uvx`).
- **Non-Goals**: `perfgate-rs` is not a full Rust type-checker, macro expander, or steady-state CPU profiler. Pair `hygiene` with `perfgate/clippy/startup-clippy.toml` (`cargo clippy --lib --bins -- -D clippy::disallowed_methods`) for compile-time enforcement.

## License

MIT — Copyright (c) 2026 Tiberriver256
