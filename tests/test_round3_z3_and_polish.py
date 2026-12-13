"""Round-3 regression tests: targeted real Z3 integration + all Round-2 expert fixes."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from perfgate import cache_audit, cfg_smt, cli, commute, critical_path, hygiene, patch_dp
from perfgate.config import PerfGateConfig


class TestRound3Z3AndPolish(unittest.TestCase):
    # --- A.1 Real Z3 Symbolic #[cfg(...)] Satisfiability ---

    @unittest.skipUnless(cfg_smt.active_cfg_solver_name() == "z3", "requires optional smt extra (z3-solver)")
    def test_cfg_smt_z3_windows_satisfiability_and_witness(self) -> None:
        self.assertEqual(cfg_smt.active_cfg_solver_name(), "z3")

        # Mutually exclusive unix + not(windows) -> UNSAT with windows
        r1 = cfg_smt.check_windows_reachable(['all(unix, not(target_os = "windows"))'])
        self.assertEqual(r1.solver, "z3")
        self.assertFalse(r1.satisfiable)

        # any(linux, macos) -> UNSAT with windows
        r2 = cfg_smt.check_windows_reachable(['any(target_os = "linux", target_os = "macos")'])
        self.assertEqual(r2.solver, "z3")
        self.assertFalse(r2.satisfiable)

        # Subtle real bug: not(target_os = "linux") IS reachable on Windows!
        r3 = cfg_smt.check_windows_reachable(['not(target_os = "linux")'])
        self.assertEqual(r3.solver, "z3")
        self.assertTrue(r3.satisfiable)
        self.assertIsNotNone(r3.witness)
        self.assertEqual(r3.witness.get("target_os"), "windows")

        # Production reachability under cfg(test)
        p_test_only = cfg_smt.check_production_reachable(["all(test, unix)"])
        self.assertFalse(p_test_only.satisfiable)

        p_bench = cfg_smt.check_production_reachable(['any(test, feature = "bench")'])
        self.assertTrue(p_bench.satisfiable)  # feature="bench" & !test is SAT!

    @unittest.skipUnless(cfg_smt.active_cfg_solver_name() == "z3", "requires optional smt extra (z3-solver)")
    def test_hygiene_uses_z3_cfg_smt_and_reports_solver_and_witness(self) -> None:
        src = """
#[cfg(all(unix, not(target_os = "windows")))]
mod safe_unix {
    pub fn ok() {
        let _ = tokio::net::UnixStream::connect("/tmp/a");
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod safe_linux_mac {
    pub fn ok() {
        let _ = tokio::net::UnixListener::bind("/tmp/b");
    }
}

#[cfg(not(target_os = "linux"))]
mod subtle_bug {
    pub fn bad() {
        let _ = tokio::net::UnixStream::connect("/tmp/c");
    }
}

#[cfg(any(test, feature = "bench"))]
pub async fn bench_reachable() {
    let _ = std::fs::read("bench.bin");
}
"""
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "src.rs"
            fp.write_text(src, encoding="utf-8")

            res_z3 = hygiene.run_hygiene(fp)
            self.assertEqual(res_z3["cfg_solver"], "z3")
            by_rule: dict[str, list[dict]] = {}
            for f in res_z3["findings"]:
                by_rule.setdefault(f["rule_id"], []).append(f)

            # Only subtle_bug triggers RULE_WINDOWS_UNIX_TOKIO (with Z3 witness); safe_unix & safe_linux_mac do NOT
            win_findings = by_rule.get(hygiene.RULE_WINDOWS_UNIX_TOKIO, [])
            self.assertEqual(len(win_findings), 1)
            self.assertIn("z3 witness", win_findings[0]["message"].lower())

            # bench_reachable is production-reachable (feature="bench" & !test) so RULE_ASYNC_BLOCKING fires!
            async_findings = by_rule.get(hygiene.RULE_ASYNC_BLOCKING, [])
            self.assertEqual(len(async_findings), 1)

            # Heuristic fallback mode reports cfg_solver == "heuristic"
            res_h = hygiene.run_hygiene(fp, force_heuristic_cfg=True)
            self.assertEqual(res_h["cfg_solver"], "heuristic")

    # --- A.2 Real Z3 Optimizer & UNSAT Core in patch_dp ---

    @unittest.skipUnless(
        patch_dp._HAS_Z3 and patch_dp._HAS_SCIPY_MILP,
        "requires optional smt and milp extras (z3-solver, scipy)",
    )
    def test_patch_dp_z3_verifier_both_and_unsat_core(self) -> None:
        prob = patch_dp.PatchProblem(
            patches=(
                patch_dp.Patch("p1", gain=10.0, cost=3, risk=1),
                patch_dp.Patch("p2", gain=12.0, cost=3, risk=1),
                patch_dp.Patch("p3", gain=8.0, cost=2, risk=1),
            ),
            conflicts=(("p1", "p2"),),
            synergies=(patch_dp.Synergy("p1", "p3", bonus=4.0),),
            max_cost=5,
            max_risk=2,
        )
        dp_sol = patch_dp.solve_patch_dp(prob)
        cert_z3 = patch_dp.verify_optimality_certificate(prob, dp_sol, verifier="z3")
        self.assertEqual(cert_z3["verification_method"], "independent_smt_z3")
        self.assertTrue(cert_z3["verified_optimal"])
        self.assertAlmostEqual(cert_z3["gap"], 0.0, places=6)

        cert_both = patch_dp.verify_optimality_certificate(prob, dp_sol, verifier="both")
        self.assertEqual(cert_both["verification_method"], "independent_cross_check_highs_and_z3")
        self.assertTrue(cert_both["verified_optimal"])

        # UNSAT core for conflicting required patches p1 & p2
        expl_conflict = patch_dp.explain_infeasibility_z3(prob, ["p1", "p2"])
        self.assertFalse(expl_conflict["feasible"])
        self.assertEqual(expl_conflict["solver"], "z3")
        self.assertIn("conflict:p1:p2", expl_conflict["unsat_core"])

        # UNSAT core for budget-exceeding required patches p1 & p3
        tight = patch_dp.PatchProblem(
            patches=(
                patch_dp.Patch("p1", gain=10.0, cost=3, risk=1),
                patch_dp.Patch("p3", gain=8.0, cost=3, risk=1),
            ),
            max_cost=5,
        )
        expl_budget = patch_dp.explain_infeasibility_z3(tight, ["p1", "p3"])
        self.assertFalse(expl_budget["feasible"])
        self.assertIn("budget:max_cost<=5", expl_budget["unsat_core"])

        # CLI alias `patch-dp` + `--verifier z3` + `--explain-required`
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prob.json"
            p.write_text(
                json.dumps(
                    {
                        "patches": [
                            {"id": "p1", "gain": 10.0, "cost": 3, "risk": 1},
                            {"id": "p2", "gain": 12.0, "cost": 3, "risk": 1},
                        ],
                        "conflicts": [["p1", "p2"]],
                        "synergies": [],
                        "max_cost": 5,
                    }
                ),
                encoding="utf-8",
            )
            out = Path(td) / "out.json"
            rc = cli.main(
                [
                    "patch-dp",
                    str(p),
                    "--verifier",
                    "z3",
                    "--explain-required",
                    "p1,p2",
                    "--json-out",
                    str(out),
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["verification"]["verification_method"], "independent_smt_z3")
            self.assertIn("conflict:p1:p2", data["infeasibility_explanation"]["unsat_core"])

    # --- B.1 Const-Generic Return Type in Hygiene ---

    def test_hygiene_const_generic_return_type_brace_not_mistaken_for_body(self) -> None:
        src = """
pub async fn load_fixed<const N: usize>() -> [u8; { 1 + 1 }] {
    let _ = std::fs::read("blocked.bin");
    [0; { 1 + 1 }]
}
"""
        findings = hygiene.scan_rust_source(src, "src/const_gen.rs", PerfGateConfig())
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule_id, hygiene.RULE_ASYNC_BLOCKING)
        self.assertEqual(findings[0].line, 3)

    # --- B.3 Cache Audit Intervening .await & Experimental Tag + Filtered Output ---

    def test_cache_audit_intervening_await_and_experimental_filtering(self) -> None:
        src = """
async fn with_await(x: i32) -> i32 {
    let a = x.abs();
    yield_now().await;
    let b = x.abs();
    a + b
}

fn clean_pair(x: i32) -> i32 {
    let a = x.abs();
    let b = x.abs();
    a + b
}
"""
        res = cache_audit.audit_rust_source(src, include_all_calls=True)
        self.assertEqual(res["stability"], "experimental")
        by_fn = {c["function"]: c for c in res["candidates"]}
        self.assertEqual(by_fn["with_await"]["verdict"], cache_audit.VERDICT_HAZARD)
        self.assertTrue(any("await_suspension_point" in h for h in by_fn["with_await"]["hazards"]))
        self.assertEqual(by_fn["clean_pair"]["verdict"], cache_audit.VERDICT_NO_LOCAL_HAZARD)

        # Default human output hides HAZARD_OR_UNKNOWN rows; --all reveals them
        human_default = cache_audit.format_human(res, show_all=False)
        self.assertIn("clean_pair", human_default)
        self.assertNotIn("with_await", human_default)
        human_all = cache_audit.format_human(res, show_all=True)
        self.assertIn("with_await", human_all)

        # Commute also carries stability == experimental
        com_res = commute.analyze_rust_source(src)
        self.assertEqual(com_res["stability"], "experimental")

    # --- B.3 Critical Path: UTF-8 BOM, 12 AM Procmon, Cross-Thread clone->wait4 DAG ---

    def test_critical_path_procmon_bom_12am_and_cross_thread_dag(self) -> None:
        # 1. UTF-8 BOM + 12:00:00.1 AM normalization + midnight rollover
        csv_text = (
            "\ufeffTime of Day,Process Name,PID,Operation,Path,Result,Detail,Duration\n"
            "11:59:59.9000000 PM,app.exe,100,CreateFile,C:\\a.toml,SUCCESS,,0.050\n"
            "12:00:00.1000000 AM,app.exe,100,ReadFile,C:\\a.toml,SUCCESS,,0.040\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "procmon.csv"
            p.write_text(csv_text, encoding="utf-8")
            res = critical_path.analyze_trace_file(p, fmt="procmon", prefer_epem=False)
            self.assertEqual(res["trace_format"], "procmon")
            self.assertEqual(res["parser_backend"], "python_fallback")
            self.assertEqual(res["span_count"], 2)
            # Wall time across midnight: 11:59:59.900 -> 12:00:00.140 = 240 ms
            self.assertAlmostEqual(res["makespan_ms"], 240.0, delta=5.0)

        # 2. Cross-thread clone -> child work -> wait4 happens-before propagation
        strace_text = (
            "100 1000.000000 clone(child_stack=NULL) = 200 <0.001000>\n"
            '200 1000.001000 openat(AT_FDCWD, "/etc/slow.toml", O_RDONLY) = 3 <0.100000>\n'
            "100 1000.001000 wait4(200, NULL, 0, NULL) = 200 <0.100000>\n"
            '100 1000.101000 read(3, "ok", 2) = 2 <0.010000>\n'
        )
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "dag.strace"
            sp.write_text(strace_text, encoding="utf-8")
            res_dag = critical_path.analyze_trace_file(sp, fmt="strace", prefer_epem=False)
            self.assertEqual(res_dag["parser_backend"], "python_fallback")
            self.assertGreaterEqual(res_dag["cross_thread_sync_edges"], 2)
            # Speeding up child's openat (/etc/slow.toml, 100ms) by 100% must reduce makespan by ~100ms!
            openat_cat = next(
                (c for c in res_dag["categories"] if "openat" in c["category"]),
                None,
            )
            self.assertIsNotNone(openat_cat)
            self.assertGreater(openat_cat["max_recoverable_makespan_ms"], 80.0)


if __name__ == "__main__":
    unittest.main()
