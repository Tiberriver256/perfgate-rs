# Changelog

All notable changes to `perfgate-rs` are documented in this file.

## [0.1.0] - 2026-12-13

### Added
- Unified `perfgate` CLI (`hygiene`, `cone`, `read-rust`, `commute`, `cache-audit`, `fuzz`, `critical-path`, `select-patches`) with `"schema_version": "1.0"` on all JSON outputs and clean exit codes (`0` pass, `1` gate/regression/no-match, `2` usage/config/I/O error).
- Sub-second Rust hygiene gate with comment/raw-string masking, recursive `**` glob matching, `#[test]` / `#[tokio::test]` scoping, merge-base `--git-diff`, and valid SARIF 2.1.0 output.
- Cargo workspace crate cone mapper using `cargo metadata --format-version 1 --no-deps` with explicit `tomllib_fallback` reporting and `--summary` mode.
- Signature-first Rust reader (`tree-sitter-rust` with brace-counting fallback) preserving exact `file:line` coordinates and compact `--symbol` / `--lines` JSON responses.
- Honest, conservative syntactic heuristic rankers (`commute` and `cache-audit`) flagging `?`, interior mutability, `unsafe`, macros, control flow, reassignments, and unanalyzed callees as `HAZARD_OR_UNKNOWN`.
- Exact nice-treewidth DP patch selector with genuine independent optimality verification via SciPy HiGHS MILP (`mip_rel_gap = 0.0`, `mip_abs_gap = 0.0`) or small-instance exact enumeration.
- Real trace-driven critical-path and CoZ-style virtual-speedup analyzer supporting `epem` JSONL, `strace -f -T -tt` (with `<unfinished ...>` / `<... resumed>` reassembly and `-ttt` epoch timestamps), Chrome Trace JSON (with nested exclusive-time stack accounting), and Windows Procmon CSV.
- Declarative adversarial startup environment fuzzer with persistent SQLite WAL lock-holder, valid self-signed X.509 PEM CA bundle generation, honest cache state labeling, and `epem` / `hyperfine` composition.
- Bundled package data (`perfgate/presets/codex.toml`, `perfgate/clippy/startup-clippy.toml`, `perfgate/skill/SKILL.md`), composite GitHub Action with SHA-pinned steps, and `docs/OPENAI_HANDOFF.md`.
