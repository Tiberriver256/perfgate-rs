"""Unified CLI for `perfgate-rs`.

Subcommands:
  - hygiene        Sub-second Rust lexical + Z3 symbolic `#[cfg]` gate
  - cone           Shared Cargo workspace crate cone mapper (`cargo metadata` + `tomllib` fallback)
  - read-rust      Signature-first Rust reader with exact `file:line` coordinates
  - commute        [experimental] Conservative syntactic heuristic commutativity ranker (zero Z3)
  - cache-audit    [experimental] Conservative syntactic heuristic caching/dedup ranker (zero Z3)
  - fuzz           Adversarial startup environment fuzzer (`setup`, `run`, `list-scenarios`)
  - critical-path  Real trace-driven critical-path & CoZ virtual-speedup analyzer
  - select-patches Exact nice-treewidth DP patch selector + HiGHS/Z3 verifier (alias: `patch-dp`)

Exit codes:
  0  Success
  1  Gate failure, regression detected, or `--symbol` matched 0 items
  2  CLI usage, invalid config/TOML/JSON, or file I/O error
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import tomllib
from typing import Any

from perfgate import __version__
from perfgate import cache_audit, commute, cone, critical_path, fuzzer, hygiene, patch_dp, read_rust
from perfgate.config import load_config

SCHEMA_VERSION = "1.0"


def _emit_json(data: dict[str, Any], json_out: str | None = None) -> None:
    payload = dict(data)
    payload.setdefault("schema_version", SCHEMA_VERSION)
    text = json.dumps(payload, indent=2)
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _fuzz_to_sarif(res: dict[str, Any]) -> dict[str, Any]:
    """Build a valid SARIF 2.1.0 report for fuzz run failures or baseline regressions."""
    rules = [
        {
            "id": "FUZZ-NONZERO-EXIT",
            "name": "FuzzCommandNonZeroExit",
            "shortDescription": {"text": "Benchmark command exited non-zero under adversarial scenario"},
            "defaultConfiguration": {"level": "error"},
        },
        {
            "id": "FUZZ-BASELINE-REGRESSION",
            "name": "FuzzBaselineLatencyRegression",
            "shortDescription": {"text": "Adversarial startup benchmark regressed beyond baseline threshold"},
            "defaultConfiguration": {"level": "error"},
        },
    ]
    results: list[dict[str, Any]] = []
    scenario = str(res.get("scenario", "unknown"))
    exits = res.get("exit_codes") or []
    nonzero = [c for c in exits if c != 0]
    if nonzero:
        results.append(
            {
                "ruleId": "FUZZ-NONZERO-EXIT",
                "level": "error",
                "message": {
                    "text": (
                        f"Command failed under fuzz scenario `{scenario}` "
                        f"with exit codes {exits}"
                    )
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f"fuzz/{scenario}"},
                            "region": {"startLine": 1},
                        }
                    }
                ],
            }
        )
    if res.get("regression_detected"):
        bc = res.get("baseline_comparison") or {}
        delta_pct = bc.get("delta_pct")
        msg = (
            f"Regression detected in fuzz scenario `{scenario}` "
            + (f"(median +{delta_pct}% vs baseline)" if delta_pct is not None else "(epem analyze gate failed)")
        )
        results.append(
            {
                "ruleId": "FUZZ-BASELINE-REGRESSION",
                "level": "error",
                "message": {"text": msg},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f"fuzz/{scenario}"},
                            "region": {"startLine": 1},
                        }
                    }
                ],
            }
        )
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "perfgate-fuzz",
                        "version": __version__,
                        "informationUri": "https://github.com/Tiberriver256/perfgate-rs",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }


def _cmd_hygiene(args: argparse.Namespace) -> int:
    target = Path(args.target).resolve()
    repo_root = target if target.is_dir() else target.parent
    cfg = load_config(repo_root=repo_root, config_path=args.config, preset=args.preset)
    res = hygiene.run_hygiene(
        target,
        config=cfg,
        git_diff=args.git_diff,
        git_ref=args.git_ref,
        force_heuristic_cfg=args.heuristic_cfg,
        include_tests=args.include_tests,
    )
    if args.sarif:
        sarif_doc = hygiene.to_sarif(res)
        if args.sarif == "-":
            print(json.dumps(sarif_doc, indent=2))
        else:
            p = Path(args.sarif)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(sarif_doc, indent=2) + "\n", encoding="utf-8")
            if args.json or args.json_out:
                _emit_json(res, args.json_out)
            else:
                print(hygiene.format_human(res))
    elif args.json or args.json_out:
        _emit_json(res, args.json_out)
    else:
        print(hygiene.format_human(res))

    if args.fail_on_error and res["summary"]["errors"] > 0:
        return 1
    return 0


def _parse_group_args(raw_groups: list[str] | None) -> dict[str, tuple[str, ...]] | None:
    if not raw_groups:
        return None
    out: dict[str, tuple[str, ...]] = {}
    for item in raw_groups:
        if "=" not in item:
            raise ValueError(f"Invalid --group `{item}`: expected `name=crate1,crate2`")
        name, crates_csv = item.split("=", 1)
        out[name.strip()] = tuple(c.strip() for c in crates_csv.split(",") if c.strip())
    return out


def _cmd_cone(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    cfg = load_config(repo_root=repo, config_path=args.config, preset=args.preset)
    groups = _parse_group_args(args.group)
    res = cone.map_workspace_cone(
        repo,
        groups=groups,
        config=cfg,
        force_tomllib=args.tomllib_fallback,
        include_build_deps=args.include_build_deps,
        include_optional=args.include_optional,
        target=args.target,
        summary_only=args.summary,
    )
    if args.json or args.json_out:
        _emit_json(res, args.json_out)
    else:
        print(cone.format_human(res))
    return 0


def _cmd_read_rust(args: argparse.Namespace) -> int:
    line_range = None
    if args.lines:
        parts = args.lines.split(":", 1)
        if len(parts) != 2:
            raise ValueError("`--lines` must be formatted as START:END")
        line_range = (int(parts[0]), int(parts[1]))
    res = read_rust.read_rust_file(
        args.file,
        symbol=args.symbol,
        line_range=line_range,
        force_fallback=args.brace_fallback,
        include_skeleton=args.include_skeleton,
    )
    if args.json or args.json_out:
        _emit_json(res, args.json_out)
    else:
        print(read_rust.format_human(res))
    if args.symbol is not None and not res.get("symbol_matches"):
        return 1
    return 0


def _cmd_commute(args: argparse.Namespace) -> int:
    res = commute.analyze_file(
        args.file,
        await_only=args.await_only,
        include_tests=args.include_tests,
    )
    if args.json or args.json_out:
        _emit_json(res, args.json_out)
    else:
        print(commute.format_human(res, show_all=args.show_all))
    return 0


def _cmd_cache_audit(args: argparse.Namespace) -> int:
    res = cache_audit.audit_file(
        args.file,
        include_all_calls=args.include_all_calls,
        include_tests=args.include_tests,
    )
    if args.json or args.json_out:
        _emit_json(res, args.json_out)
    else:
        print(cache_audit.format_human(res, show_all=args.show_all))
    return 0


def _cmd_fuzz(args: argparse.Namespace) -> int:
    action = args.fuzz_action
    if action == "list-scenarios":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "scenarios": list(fuzzer.ALL_SCENARIOS),
            "aliases": dict(fuzzer.SCENARIO_ALIASES),
        }
        if args.json:
            _emit_json(payload)
        else:
            for s in fuzzer.ALL_SCENARIOS:
                print(s)
        return 0
    if action == "hold-wal-lock":
        return fuzzer.hold_wal_lock(
            args.db,
            pidfile=args.pidfile,
            ready_file=args.ready_file,
            timeout_sec=args.timeout,
        )
    if action == "setup":
        cfg = load_config(config_path=args.config, preset=args.preset)
        canonical = fuzzer.resolve_scenario_name(args.scenario)
        params = dict(cfg.fuzzer.scenarios.get(canonical, {}))
        if getattr(args, "sqlite_db_path", None) is not None:
            params["db_path"] = args.sqlite_db_path
        if getattr(args, "sqlite_db_env_var", None) is not None:
            params["db_env_var"] = args.sqlite_db_env_var
        if getattr(args, "fresh_openssl", False):
            params["fresh_openssl"] = True
        res = fuzzer.setup_scenario(canonical, args.dest, params=params)
        if args.json or args.json_out:
            _emit_json(res, args.json_out)
        else:
            print(f"perfgate fuzz setup ({res['scenario']}): workdir={res['workdir']}")
        return 0
    if action == "run":
        cfg = load_config(config_path=args.config, preset=args.preset)
        cmd_list = shlex.split(args.cmd) if args.cmd else list(cfg.fuzzer.default_cmd)
        if not cmd_list:
            raise ValueError("`--cmd` is required when `fuzzer.default_cmd` is not configured in perfgate.toml")
        res = fuzzer.run_fuzz_benchmark(
            args.scenario,
            cmd_list,
            runs=args.runs,
            runner=args.runner,
            cache_mode=args.cache_mode,
            workdir=args.workdir,
            epem_bin=args.epem_bin,
            epem_scenario=args.epem_scenario,
            baseline_json=args.baseline,
            artifact_dir=args.artifact_dir,
            sqlite_db_path=args.sqlite_db_path,
            sqlite_db_env_var=args.sqlite_db_env_var,
            fresh_openssl=getattr(args, "fresh_openssl", False),
            config=cfg,
        )
        if args.sarif:
            sarif_doc = _fuzz_to_sarif(res)
            if args.sarif == "-":
                print(json.dumps(sarif_doc, indent=2))
            else:
                p = Path(args.sarif)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(sarif_doc, indent=2) + "\n", encoding="utf-8")
                if args.json or args.json_out:
                    _emit_json(res, args.json_out)
                else:
                    print(
                        f"perfgate fuzz ({res['scenario']}, runner={res['runner']}, cache={res['cache_state']}): "
                        f"median={res['summary']['median_ms']} ms, exits={res['exit_codes']}"
                    )
        elif args.json or args.json_out:
            _emit_json(res, args.json_out)
        else:
            print(
                f"perfgate fuzz ({res['scenario']}, runner={res['runner']}, cache={res['cache_state']}): "
                f"median={res['summary']['median_ms']} ms, exits={res['exit_codes']}"
            )
        if args.fail_on_regression and (
            res.get("regression_detected") or any(c != 0 for c in res.get("exit_codes", []))
        ):
            return 1
        return 0
    raise ValueError(f"Unknown fuzz action: {action}")


def _cmd_critical_path(args: argparse.Namespace) -> int:
    res = critical_path.analyze_trace_file(
        args.trace,
        fmt=args.format,
        prefer_epem=args.prefer_epem,
    )
    if args.json or args.json_out:
        _emit_json(res, args.json_out)
    else:
        print(critical_path.format_human(res))
    return 0


def _cmd_select_patches(args: argparse.Namespace) -> int:
    p = Path(args.problem_json)
    if not p.is_file():
        raise FileNotFoundError(f"Patch problem JSON not found: {args.problem_json}")
    data = json.loads(p.read_text(encoding="utf-8"))
    problem = patch_dp.problem_from_dict(data)
    dp_sol = patch_dp.solve_patch_dp(problem)
    cert = patch_dp.verify_optimality_certificate(
        problem,
        dp_sol,
        verifier=args.verifier,
        force_no_scipy=args.no_scipy,
        force_no_z3=args.no_z3,
    )
    out: dict[str, Any] = {**dp_sol, "verification": cert}
    if args.explain_required:
        req_ids = [r.strip() for r in args.explain_required.split(",") if r.strip()]
        out["infeasibility_explanation"] = patch_dp.explain_infeasibility_z3(problem, req_ids)
    if args.json or args.json_out:
        _emit_json(out, args.json_out)
    else:
        line = (
            f"perfgate select-patches: selected={out['selected_patches']} "
            f"obj={out['dp_objective']} tw={out['treewidth']} "
            f"verify={cert['verification_method']} optimal={cert['verified_optimal']}"
        )
        print(line)
        if "infeasibility_explanation" in out:
            expl = out["infeasibility_explanation"]
            print(
                f"  explain_required({expl['required_patches']}): "
                f"feasible={expl['feasible']} core={expl['unsat_core']}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perfgate",
        description="Self-contained Rust startup performance gate and analysis toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"perfgate-rs {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # hygiene
    p_hyg = sub.add_parser("hygiene", help="Sub-second Rust lexical + Z3 symbolic #[cfg] hygiene gate")
    p_hyg.add_argument("target", nargs="?", default=".", help="Rust file or repository root")
    p_hyg.add_argument("--config", default=None, help="Path to perfgate.toml")
    p_hyg.add_argument("--preset", default=None, help="Preset name or path (e.g. codex or perfgate/presets/codex.toml)")
    p_hyg.add_argument("--git-diff", action="store_true", help="Scope scan to lines changed in git diff")
    p_hyg.add_argument("--git-ref", default=None, help="Optional git ref for --git-diff (e.g. origin/main)")
    p_hyg.add_argument(
        "--include-tests",
        action="store_true",
        default=False,
        help="Include test/bench/example files (tests/, benches/, examples/, tests.rs, *_test.rs, *_tests.rs) when scanning directories",
    )
    p_hyg.add_argument("--heuristic-cfg", action="store_true", help="Force pure-Python heuristic #[cfg] fallback instead of Z3")
    p_hyg.add_argument("--json", action="store_true", help="Emit JSON report")
    p_hyg.add_argument("--json-out", default=None, help="Write JSON report to file")
    p_hyg.add_argument("--sarif", nargs="?", const="-", default=None, help="Emit SARIF 2.1.0 (stdout if `-` or path)")
    p_hyg.add_argument("--fail-on-error", action="store_true", help="Exit 1 if any error-severity finding is present")
    p_hyg.set_defaults(func=_cmd_hygiene)

    # cone
    p_cone = sub.add_parser("cone", help="Shared Cargo workspace crate cone mapper")
    p_cone.add_argument("repo", nargs="?", default=".", help="Cargo workspace root")
    p_cone.add_argument("--config", default=None, help="Path to perfgate.toml")
    p_cone.add_argument("--preset", default=None, help="Preset name or path")
    p_cone.add_argument("--group", action="append", help="Named root group: name=crate1,crate2")
    p_cone.add_argument("--tomllib-fallback", action="store_true", help="Force tomllib fallback resolver")
    p_cone.add_argument("--include-build-deps", action="store_true", help="Include build-dependencies in cone")
    p_cone.add_argument("--include-optional", action="store_true", help="Include non-default optional dependencies")
    p_cone.add_argument("--target", default=None, help="Target triple for target-specific dependencies (e.g. x86_64-pc-windows-msvc)")
    p_cone.add_argument("--summary", action="store_true", help="Omit full `crates` map from JSON output")
    p_cone.add_argument("--json", action="store_true", help="Emit JSON output")
    p_cone.add_argument("--json-out", default=None, help="Write JSON output to file")
    p_cone.set_defaults(func=_cmd_cone)

    # read-rust
    p_rr = sub.add_parser("read-rust", help="Signature-first Rust file reader")
    p_rr.add_argument("file", help="Path to .rs file")
    p_rr.add_argument("--symbol", default=None, help="Extract full code for matching symbol")
    p_rr.add_argument("--lines", default=None, help="Extract exact line range START:END")
    p_rr.add_argument("--include-skeleton", action="store_true", help="Include full `items` list alongside --symbol/--lines in JSON")
    p_rr.add_argument("--brace-fallback", action="store_true", help="Force brace-counting fallback parser")
    p_rr.add_argument("--json", action="store_true", help="Emit JSON output")
    p_rr.add_argument("--json-out", default=None, help="Write JSON output to file")
    p_rr.set_defaults(func=_cmd_read_rust)

    # commute [experimental]
    p_com = sub.add_parser(
        "commute",
        help="[experimental] Conservative syntactic heuristic commutativity ranker (zero Z3)",
    )
    p_com.add_argument("file", help="Path to .rs file")
    p_com.add_argument("--await-only", action="store_true", help="Only report adjacent .await pairs")
    p_com.add_argument(
        "--include-tests",
        action="store_true",
        default=False,
        help="Include #[cfg(test)] / #[test] functions in commute analysis",
    )
    p_com.add_argument(
        "--all",
        "--verbose",
        dest="show_all",
        action="store_true",
        help="Include HAZARD_OR_UNKNOWN pairs in text output",
    )
    p_com.add_argument("--json", action="store_true", help="Emit JSON output")
    p_com.add_argument("--json-out", default=None, help="Write JSON output to file")
    p_com.set_defaults(func=_cmd_commute)

    # cache-audit [experimental]
    p_ca = sub.add_parser(
        "cache-audit",
        help="[experimental] Conservative syntactic heuristic caching/dedup ranker (zero Z3)",
    )
    p_ca.add_argument("file", help="Path to .rs file")
    p_ca.add_argument(
        "--include-all-calls",
        action="store_true",
        default=False,
        help="Audit all repeated call expressions instead of focusing on I/O, config, git, and async sinks",
    )
    p_ca.add_argument(
        "--include-tests",
        action="store_true",
        default=False,
        help="Include #[cfg(test)] / #[test] functions in cache-audit",
    )
    p_ca.add_argument(
        "--all",
        "--verbose",
        dest="show_all",
        action="store_true",
        help="Include HAZARD_OR_UNKNOWN call pairs in text output",
    )
    p_ca.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ca.add_argument("--json-out", default=None, help="Write JSON output to file")
    p_ca.set_defaults(func=_cmd_cache_audit)

    # fuzz
    p_fz = sub.add_parser("fuzz", help="Adversarial startup environment fuzzer")
    fz_sub = p_fz.add_subparsers(dest="fuzz_action", required=True, metavar="{list-scenarios,setup,run}")

    p_fz_ls = fz_sub.add_parser("list-scenarios", help="List built-in fuzz scenarios")
    p_fz_ls.add_argument("--json", action="store_true")
    p_fz_ls.set_defaults(func=_cmd_fuzz)

    # Internal helper subcommand hidden from top-level help output
    p_fz_wal = fz_sub.add_parser("hold-wal-lock")
    p_fz_wal.add_argument("db", help="Path to SQLite database file")
    p_fz_wal.add_argument("--pidfile", required=True, help="Path to write lock-holder PID")
    p_fz_wal.add_argument("--ready-file", default=None, help="Optional file created once lock is acquired")
    p_fz_wal.add_argument("--timeout", type=float, default=None, help="Optional max hold duration in seconds")
    p_fz_wal.set_defaults(func=_cmd_fuzz)

    p_fz_setup = fz_sub.add_parser("setup", help="Materialize a fuzz fixture directory")
    p_fz_setup.add_argument("scenario", choices=fuzzer.VALID_SCENARIO_CHOICES)
    p_fz_setup.add_argument("dest", help="Destination directory")
    p_fz_setup.add_argument("--sqlite-db-path", default=None, help="Override SQLite DB relative/absolute path for contended_sqlite_wal")
    p_fz_setup.add_argument("--sqlite-db-env-var", default=None, help="Override SQLite DB env var name for contended_sqlite_wal")
    p_fz_setup.add_argument("--fresh-openssl", action="store_true", default=False, help="Generate a fresh RSA-2048 cert via openssl for proxy_ca_bundle")
    p_fz_setup.add_argument("--config", default=None)
    p_fz_setup.add_argument("--preset", default=None)
    p_fz_setup.add_argument("--json", action="store_true")
    p_fz_setup.add_argument("--json-out", default=None)
    p_fz_setup.set_defaults(func=_cmd_fuzz)

    p_fz_run = fz_sub.add_parser("run", help="Run parameterized command in a fuzz scenario")
    p_fz_run.add_argument("scenario", choices=fuzzer.VALID_SCENARIO_CHOICES)
    p_fz_run.add_argument("--cmd", required=False, default=None, help="Command to execute (falls back to fuzzer.default_cmd in config)")
    p_fz_run.add_argument("--runs", type=int, default=3)
    p_fz_run.add_argument("--runner", choices=("direct", "hyperfine", "epem"), default="direct")
    p_fz_run.add_argument(
        "--cache-mode",
        choices=("warm", "fresh_copy_per_run", "try_drop_os_cache"),
        default="warm",
    )
    p_fz_run.add_argument("--workdir", default=None)
    p_fz_run.add_argument("--artifact-dir", default=None, help="Directory to persist epem trace/report artifacts")
    p_fz_run.add_argument("--sqlite-db-path", default=None, help="Override SQLite DB relative/absolute path for contended_sqlite_wal")
    p_fz_run.add_argument("--sqlite-db-env-var", default=None, help="Override SQLite DB env var name for contended_sqlite_wal")
    p_fz_run.add_argument("--fresh-openssl", action="store_true", default=False, help="Generate a fresh RSA-2048 cert via openssl for proxy_ca_bundle")
    p_fz_run.add_argument("--epem-bin", default="epem")
    p_fz_run.add_argument("--epem-scenario", default=None)
    p_fz_run.add_argument("--baseline", default=None, help="Optional baseline JSON report for delta")
    p_fz_run.add_argument("--fail-on-regression", action="store_true", help="Exit 1 on non-zero child exit or baseline regression")
    p_fz_run.add_argument("--config", default=None)
    p_fz_run.add_argument("--preset", default=None)
    p_fz_run.add_argument("--json", action="store_true")
    p_fz_run.add_argument("--json-out", default=None)
    p_fz_run.add_argument("--sarif", nargs="?", const="-", default=None)
    p_fz_run.set_defaults(func=_cmd_fuzz)

    # critical-path
    p_cp = sub.add_parser("critical-path", help="Trace-driven critical-path & CoZ sensitivity analyzer")
    p_cp.add_argument("trace", help="Path to epem JSONL, strace -f -T -tt/-ttt, Chrome Trace JSON, or Procmon CSV")
    p_cp.add_argument(
        "--format",
        choices=("auto", "epem", "epem_jsonl", "strace", "chrome_trace", "procmon"),
        default="auto",
    )
    p_cp.add_argument(
        "--prefer-epem",
        action="store_true",
        default=False,
        help="Delegate raw strace/procmon files to epem analyze --emit-jsonl (filesystem/spawn AV subset only; omits non-AV syscalls and cross-thread clone/wait4 edges)",
    )
    p_cp.add_argument("--json", action="store_true")
    p_cp.add_argument("--json-out", default=None)
    p_cp.set_defaults(func=_cmd_critical_path)

    # select-patches (alias: patch-dp)
    p_dp = sub.add_parser(
        "select-patches",
        aliases=["patch-dp"],
        help="Exact treewidth DP patch selector + independent HiGHS/Z3 verifier",
    )
    p_dp.add_argument("problem_json", help="Path to patch selection problem JSON")
    p_dp.add_argument(
        "--verifier",
        choices=("auto", "highs", "z3", "both"),
        default="auto",
        help="Independent optimality verifier backend (default: auto)",
    )
    p_dp.add_argument("--no-scipy", action="store_true", help="Disable SciPy HiGHS verifier")
    p_dp.add_argument("--no-z3", action="store_true", help="Disable Z3 SMT verifier")
    p_dp.add_argument(
        "--explain-required",
        default=None,
        help="Comma-separated patch IDs to check for feasibility / minimal Z3 UNSAT core",
    )
    p_dp.add_argument("--json", action="store_true")
    p_dp.add_argument("--json-out", default=None)
    p_dp.set_defaults(func=_cmd_select_patches)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rc = int(args.func(args))
        sys.stdout.flush()
        return rc
    except BrokenPipeError:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except OSError:
            pass
        return 0
    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        json.JSONDecodeError,
        tomllib.TOMLDecodeError,
    ) as exc:
        msg = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        if getattr(args, "json", False):
            print(json.dumps({"schema_version": SCHEMA_VERSION, "error": msg}))
        else:
            print(f"perfgate: error: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
