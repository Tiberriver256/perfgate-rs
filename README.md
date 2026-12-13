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
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9b6839 # v4.2.2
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

```text
$ perfgate hygiene ./my-rust-repo --git-diff --fail-on-error
perfgate hygiene: 12 files scanned (cfg_solver=z3), 1 error(s), 0 warning(s)
  [error] PG-HYG-001 src/startup.rs:42:9 — Blocking `std::fs::read_to_string(` inside `async fn load_config`
  [error] PG-HYG-002 src/net.rs:88:13 — Unix-only Tokio API reachable on Windows under `#[cfg(not(target_os = "linux"))]` (Z3 witness: target_os="windows")

$ perfgate critical-path trace.jsonl --format epem
perfgate critical-path (epem_jsonl): total_wall=113.50 ms, events=4850, threads=3
  Top CoZ sensitivity (20% speedup): fs_open_config -> -14.20 ms (-12.5% wall)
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

- `perfgate hygiene /path/to/epem --json`: scanned **7** Rust files (`cfg_solver: "z3"`) → **0** errors, **0** warnings (`schema_version: "1.0"`).
- `perfgate cone /path/to/epem --summary --json`: resolved **1** workspace crate (`epem`) cleanly via `cargo_metadata`.

## Scope, Non-Goals & Maintenance Policy

- **Tier 1 (Stable Core)**: `hygiene`, `cone`, `read-rust`, `fuzz`, `critical-path`, `select-patches` (alias `patch-dp`). Every `--json` payload emits `"schema_version": "1.0"` with consistent exit codes (`0` pass, `1` gate/regression/no-match, `2` CLI/config/I/O error).
- **Tier 2 (`[experimental]` Rankers)**: `commute` and `cache-audit` are conservative syntactic heuristic candidate rankers (`"stability": "experimental"`, `no_local_syntactic_hazard` vs. `HAZARD_OR_UNKNOWN`). They do **not** use Z3 and never claim formal proofs of behavioral equivalence, alias freedom, or `Drop` ordering. Default text output shows only clean candidates (pass `--all` / `--verbose` for hazard rows).
- **Where Real Z3 Is Used (Optional Extra `smt`)**: Z3 (`z3-solver>=4.12`) is strictly optional and used **only** where an SMT solver provides genuine value:
  1. `perfgate/cfg_smt.py` (in `hygiene`): symbolic satisfiability of nested Rust `#[cfg(...)]` stacks against Rust platform axioms (`target_os`, `target_family`, `unix`, `windows`, `test`), producing concrete counterexample witnesses. Falls back cleanly to a pure-Python heuristic and always reports `"cfg_solver": "z3" | "heuristic"`.
  2. `perfgate/patch_dp.py` (in `select-patches` / `patch-dp`): independent `z3.Optimize()` optimality verification (`--verifier z3|both|auto`) and minimal UNSAT-core diagnostics (`--explain-required`) explaining which conflicts or budgets block a required patch set.
- **Bundled Single-Source Assets**: Package assets live under `perfgate/presets/codex.toml`, `perfgate/clippy/startup-clippy.toml`, and `perfgate/skill/SKILL.md` (resolved via `importlib.resources` so `--preset codex` works from installed wheels and `uvx`).
- **Non-Goals**: `perfgate-rs` is not a full Rust type-checker, macro expander, or steady-state CPU profiler. Pair `hygiene` with `perfgate/clippy/startup-clippy.toml` (`cargo clippy --lib --bins -- -D clippy::disallowed_methods`) for compile-time enforcement.

## License

MIT — Copyright (c) 2026 Tiberriver256
