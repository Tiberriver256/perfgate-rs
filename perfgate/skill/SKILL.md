---
name: perfgate-rs
description: Measure and optimize Rust CLI/daemon startup latency using the 3-step loop: workspace crate cone mapping (`perfgate cone`), signature-first code reading (`perfgate read-rust`), and empirical trace analysis (`epem analyze --baseline` + `perfgate critical-path`). Do NOT trigger for general Rust compilation errors, non-Rust repositories, runtime throughput microbenchmarks, or memory-leak debugging.
---

# Rust Startup Performance Loop (`perfgate-rs` + `epem`)

Use this 3-step loop whenever investigating or patching Rust startup latency. Never guess bottlenecks or claim formal proofs from syntactic heuristics.

## Preflight

Verify `perfgate` is available (via installed CLI, `uvx`, or `python3 -m perfgate`):

```bash
perfgate --version || uvx --from git+https://github.com/Tiberriver256/perfgate-rs perfgate --version || python3 -m perfgate --version
```

## When NOT to Use

- Do **not** use for general Rust compiler/borrow-checker errors or feature development unrelated to startup latency.
- Do **not** use for non-Rust repositories (Python, Go, TypeScript, C++).
- Do **not** use for steady-state CPU/memory profiling or Criterion microbenchmarks of hot inner loops.

## Step 1: Map the Shared Crate Cone (`cone`)

Identify which workspace crates actually sit on the startup dependency cone (resolved via `cargo metadata --format-version 1 --no-deps`):

```bash
perfgate cone <repo-root> --summary --json
# With a bundled or local project preset (e.g., Codex):
perfgate cone <repo-root> --preset codex --summary --json
```

Focus optimization work on `shared_crates` before touching single-entrypoint crates.

## Step 2: Inspect Code Signature-First (`read-rust` + `hygiene`)

Read candidate startup files by signature with exact `file:line` coordinates instead of dumping whole files:

```bash
perfgate read-rust <path/to/file.rs>
perfgate read-rust <path/to/file.rs> --symbol <fn_or_struct_name>
```

Before proposing any patch, run the sub-second hygiene gate (with optional Z3 symbolic `#[cfg(...)]` satisfiability) and `[experimental]` syntactic pre-screeners:

```bash
perfgate hygiene <repo-root> --git-diff --fail-on-error
perfgate commute <path/to/file.rs> --await-only --json
perfgate cache-audit <path/to/file.rs> --json
```

Note: `commute` and `cache-audit` are `[experimental]` conservative syntactic rankers (`no_local_syntactic_hazard` vs `HAZARD_OR_UNKNOWN`, zero Z3), NOT formal proofs. Always verify safety with code review and tests.

## Step 3: Measure Empirically (`epem analyze --baseline` + `critical-path`)

Capture an observed trace before and after your change, diff against the baseline JSON report, and compute measured CoZ-style virtual-speedup sensitivity:

```bash
# 1. Capture baseline report + trace
epem --profile enterprise-heavy --seed 47291 \
  --report before.json --trace before.jsonl -- <binary> <real-init-args>

# 2. Capture post-change trace and gate against baseline JSON report
epem --profile enterprise-heavy --seed 47291 \
  --report after.json --trace after.jsonl -- <binary> <real-init-args>

epem analyze after.jsonl --baseline before.json --fail-on-regression --json
perfgate critical-path after.jsonl --format epem --json
```

For adversarial startup conditions (contended SQLite WAL, deep git worktrees, valid X.509 proxy CA bundles), run:

```bash
perfgate fuzz run contended_sqlite_wal --cmd "<binary> <real-init-args>" --runs 5 --artifact-dir ./fuzz-artifacts --json
```
