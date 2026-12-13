# `perfgate-rs` Handoff Guide for `openai/codex` Maintainers

`perfgate-rs` is a self-contained, MIT-licensed, zero-required-dependency Python 3.11+ toolkit for guarding and optimizing Rust startup performance. All Codex-specific crate roots, disallowed spawns, and security guards live in the bundled `codex` preset (`perfgate/presets/codex.toml`) — zero Codex references exist in core modules.

## 1. Enable Diff-Scoped PR Hygiene in 5 Minutes

Add a PR workflow using the pinned external action reference, `fetch-depth: 0` (required for `git diff --merge-base`), and `security-events: write` for SARIF 2.1.0 upload:

```yaml
name: Startup Hygiene Gate
on:
  pull_request:
    paths: ["codex-rs/**/*.rs"]

permissions:
  contents: read
  security-events: write

jobs:
  perfgate-hygiene:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
        with:
          fetch-depth: 0
      - uses: Tiberriver256/perfgate-rs/.github/actions/perfgate@<RELEASE_COMMIT_SHA>
        with:
          target: codex-rs
          preset: codex
          git-ref: origin/main
          sarif-file: perfgate.sarif
          fail-on-error: "true"
```

This flags blocking `std::fs::*(...)` / `std::thread::sleep(...)` inside `async fn` and `async { ... }` blocks, Unix-only Tokio APIs reachable under Windows (proved via optional Z3 symbolic `#[cfg(...)]` satisfiability with concrete witness models, falling back cleanly to balanced-paren heuristics), Trojan Source bidi characters, disallowed startup `Command::new("git")` spawns across the verified startup crates (`core`, `cli`, `tui`, `app-server`, `config`, `exec`, `state`, `models-manager`, `skills`, `login`, `codex-home`), and accidental removal of verified security guards (`SandboxPolicy`, `AskForApproval`, `FileSystemSandboxPolicy`, `NetworkSandboxPolicy`, `load_exec_policy`, `validate_environment_network_policy`).

## 2. Pair with Native `clippy::disallowed_methods`

Do **not** overwrite `codex-rs/clippy.toml` (which already enforces `await-holding-invalid-types`, `ratatui`, and `sqlx` rules). Append the entries from `perfgate/clippy/startup-clippy.toml` into `codex-rs/clippy.toml`'s `disallowed-methods` list and run against production targets only:

```bash
cargo clippy --lib --bins -- -D clippy::disallowed_methods
```

## 3. Daily Developer & Agent Workflow

1. **Scope changes to the shared CLI ∩ App-Server cone**:
   ```bash
   perfgate cone codex-rs --preset codex --summary --json
   ```
   Uses `cargo metadata --format-version 1 --no-deps` so renamed, target-gated, and optional workspace dependencies are resolved accurately.
2. **Inspect startup paths without context bloat**:
   ```bash
   perfgate read-rust codex-rs/core/src/config/mod.rs --symbol load_config_toml_with_layer_stack
   ```
3. **Rank candidate refactors honestly (`[experimental]`)**:
   `perfgate commute` and `perfgate cache-audit` are `[experimental]` conservative syntactic heuristic candidate rankers (zero Z3) that flag `?` short-circuiting, `unsafe`, macros, `.await`, `/` & `%`, `Arc<Mutex<_>>`/`RwLock`/`Atomic*`/`OnceLock`, control flow, reassignments, move overlaps, and unanalyzed callees as `HAZARD_OR_UNKNOWN`. They never claim formal proofs.
4. **Analyze real traces & adversarial environments**:
   - Feed `epem` JSONL (`epem analyze <trace> --emit-jsonl out.jsonl` → `perfgate critical-path out.jsonl --format epem`, or pass `--prefer-epem` on raw `strace`/`procmon` for 1-step delegation on filesystem/spawn AV subsets), `strace -f -T -tt/-ttt`, Chrome Trace JSON, or Windows Procmon CSV into `perfgate critical-path <trace> --json` for measured CoZ-style virtual-speedup sensitivity. Raw `strace`/`procmon` defaults to the Tier 2 frozen full-syscall DAG parser so non-AV syscalls (`read`, `write`, `clone`/`clone3`, `wait4`) and cross-thread happens-before edges are preserved.
   - Stress-test SQLite WAL contention with a persistent lock-holder (`perfgate fuzz run contended_sqlite_wal --sqlite-db-path state.sqlite --cmd "./target/release/codex ..."`), valid X.509 proxy CA bundles, deep git worktrees, and symlink mazes.

## 4. External Sentinel: Nightly Adversarial Startup Regression Workflow

Run `epem` + `perfgate fuzz` in a separate nightly workflow so PR latency stays sub-second while adversarial startup regressions (double-scans, duplicate opens/spawns, WAL lock stalls) are caught deterministically:

```yaml
name: Nightly Startup Sentinel
on:
  schedule:
    - cron: "0 6 * * *"
  workflow_dispatch:

permissions:
  contents: read
  security-events: write

jobs:
  sentinel:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2

      - name: Set up Python
        uses: actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065 # v5.6.0
        with:
          python-version: "3.11"

      - name: Install perfgate-rs and epem
        run: |
          set -euo pipefail
          python3 -m pip install "git+https://github.com/Tiberriver256/perfgate-rs@<RELEASE_COMMIT_SHA>"
          cargo install --locked --git https://github.com/Tiberriver256/epem

      - name: Build codex release binary
        working-directory: codex-rs
        run: cargo build --release --bin codex

      - name: Run adversarial WAL & skills-tree startup sentinel
        run: |
          set -euo pipefail
          perfgate fuzz run contended_sqlite_wal \
            --runner epem --runs 5 \
            --sqlite-db-path .codex/state.sqlite \
            --sqlite-db-env-var CODEX_SQLITE_DB \
            --artifact-dir fuzz-artifacts \
            --baseline baselines/codex-app-server.json \
            --fail-on-regression \
            --sarif fuzz-sentinel.sarif \
            --cmd "./codex-rs/target/release/codex app-server --listen stdio://"

      - name: Upload Sentinel SARIF to GitHub Code Scanning
        if: always() && hashFiles('fuzz-sentinel.sarif') != ''
        uses: github/codeql-action/upload-sarif@ff0a06e83cb2de871e5a09832bc6a81e7276941f # v3.28.18
        with:
          sarif_file: fuzz-sentinel.sarif
```

## 5. Measured Codex Trace Baseline (`epem analyze` on Real `.strace` Captures)

Running `epem analyze <trace>.strace --json` on real Linux `strace -f -T -tt` captures of `codex` across five adversarial startup environments shows where redundant I/O and subprocess spawns concentrate:

| Scenario & Entrypoint | Syscall Events | Double-Scans (`stat`→`open`) | Redundant Opens | Redundant Spawns | Emulated Injected (ms) | Deduplicated Recoverable (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `large_skills_tree` — `app-server thread/start` | 4,850 | 495 | 526 | 6 | 113.50 | 20.73 |
| `deep_git_worktree` — `app-server thread/start` | 1,989 | 92 | 151 | 6 | 60.00 | 7.43 |
| `unc_and_symlink_maze` — `app-server thread/start` | 1,568 | 72 | 98 | 5 | 61.17 | 6.66 |
| `contended_sqlite_wal` — `app-server thread/start` | 1,577 | 72 | 98 | 5 | 58.98 | 6.76 |
| `enterprise_proxy_ca` — `app-server thread/start` | 1,341 | 75 | 101 | 5 | 45.86 | 7.48 |
| `contended_sqlite_wal` — `app-server init` | 846 | 36 | 40 | 3 | 20.91 | 3.72 |
| `deep_git_worktree` — `app-server init` | 979 | 42 | 59 | 3 | 18.27 | 2.72 |
| `deep_git_worktree` — `cli mcp list` | 208 | 8 | 18 | 0 | 3.75 | 0.51 |

Key recurring hotspots observed across the `app-server` traces include repeated reads of `/etc/codex/requirements.toml` (up to 12 opens), `~/.gitconfig` (7 opens / 7 double-scans), `/etc/codex/managed_config.toml` (6 opens), per-skill directory `stat`→`open` double-scans under `skills/.system/`, and duplicate `git`, `getconf`, and `lsb_release` subprocess spawns.
