"""Round-4 & Round-5 surgical polish regression tests."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from perfgate import cfg_smt, cli, critical_path, hygiene, patch_dp
from perfgate.config import PerfGateConfig


class TestRound4Polish(unittest.TestCase):
    # --- Expert #1: Rust Inner Attributes (#![...]) ---

    def test_hygiene_inner_cfg_unix_at_file_top_suppresses_windows_fp(self) -> None:
        src = """#![cfg(unix)]

pub fn connect_sock() {
    let _ = tokio::net::UnixStream::connect("/tmp/app.sock");
}
"""
        findings = hygiene.scan_rust_source(src, "src/unix_only.rs", PerfGateConfig())
        win_findings = [f for f in findings if f.rule_id == hygiene.RULE_WINDOWS_UNIX_TOKIO]
        self.assertEqual(win_findings, [])

    def test_hygiene_inner_cfg_test_inside_mod_suppresses_only_that_mod(self) -> None:
        src = """
mod tests {
    #![cfg(test)]
    pub async fn helper_test() {
        let _ = std::fs::read("fixture.bin");
    }
}

pub async fn prod_fn() {
    let _ = std::fs::read("real.bin");
}
"""
        findings = hygiene.scan_rust_source(src, "src/lib.rs", PerfGateConfig())
        blocking = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(blocking), 1)
        self.assertIn("prod_fn", blocking[0].message)

    # --- Expert #1 & #3: cfg_smt raw strings, raw idents, target_family mutual exclusion, features list ---

    def test_cfg_smt_raw_strings_and_raw_idents(self) -> None:
        # Raw strings r"windows" and r#"windows"#
        r1 = cfg_smt.check_windows_reachable(['target_os = r"windows"'])
        self.assertTrue(r1.satisfiable)

        r2 = cfg_smt.check_windows_reachable(['not(target_os = r#"windows"#)'])
        self.assertFalse(r2.satisfiable)

        # Raw identifier r#unix
        r3 = cfg_smt.check_windows_reachable(["r#unix"])
        self.assertFalse(r3.satisfiable)

    def test_cfg_smt_target_family_mutual_exclusion(self) -> None:
        res = cfg_smt.check_windows_reachable(['all(target_os = "windows", target_family = "wasm")'])
        self.assertFalse(res.satisfiable)

    @unittest.skipUnless(cfg_smt.active_cfg_solver_name() == "z3", "requires optional smt extra (z3-solver)")
    def test_cfg_smt_witness_collects_all_features_sorted(self) -> None:
        res = cfg_smt.check_windows_reachable(['all(feature = "z_feat", feature = "a_feat")'])
        self.assertTrue(res.satisfiable)
        self.assertIsNotNone(res.witness)
        self.assertEqual(res.witness.get("features"), ["a_feat", "z_feat"])

    # --- Expert #3: patch_dp _verify_via_z3 n == 0 with negative budget ---

    @unittest.skipUnless(patch_dp._HAS_Z3, "requires optional smt extra (z3-solver)")
    def test_patch_dp_verify_via_z3_empty_negative_budget(self) -> None:
        prob = patch_dp.PatchProblem(patches=(), max_cost=-1)
        res_z3 = patch_dp._verify_via_z3(prob)
        self.assertTrue(res_z3["success"])
        self.assertFalse(res_z3["feasible"])
        self.assertIsNone(res_z3["z3_objective"])

        if patch_dp._HAS_SCIPY_MILP:
            res_highs = patch_dp._verify_via_highs_milp(prob)
            self.assertEqual(res_z3["feasible"], res_highs["feasible"])
            self.assertEqual(res_z3["z3_objective"], res_highs["highs_objective"])

    # --- Expert #4: malformed patch-dp JSON missing "gain" exits 2 cleanly ---

    def test_cli_patch_dp_malformed_json_missing_gain_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text(json.dumps({"patches": [{"id": "p1"}]}), encoding="utf-8")
            err_buf = io.StringIO()
            with mock.patch("sys.stderr", err_buf):
                rc = cli.main(["patch-dp", str(bad)])
            self.assertEqual(rc, 2)
            err_text = err_buf.getvalue()
            self.assertIn("perfgate: error:", err_text)
            self.assertIn("gain", err_text)
            self.assertNotIn("Traceback", err_text)

    # --- Experts #8 & #10: full-syscall DAG default + explicit --prefer-epem delegation ---

    def test_critical_path_default_preserves_full_syscall_dag_even_when_epem_on_path(self) -> None:
        strace_text = (
            "100 1000.000000 clone3({flags=CLONE_VM}, 88) = 200 <0.001000>\n"
            '200 1000.001000 openat(AT_FDCWD, "/etc/slow.toml", O_RDONLY) = 3 <0.100000>\n'
            "100 1000.001000 wait4(200, NULL, 0, NULL) = 200 <0.100000>\n"
            '100 1000.101000 read(3, "ok", 2) = 2 <0.010000>\n'
        )
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "dag_clone3.strace"
            sp.write_text(strace_text, encoding="utf-8")

            with mock.patch("perfgate.critical_path.shutil.which", return_value="/usr/local/bin/epem"), \
                 mock.patch("perfgate.critical_path.subprocess.run") as mock_run:
                fmt, spans, skipped, backend = critical_path.parse_trace_file(sp, fmt="strace")
                res = critical_path.analyze_trace_file(sp, fmt="strace")

            mock_run.assert_not_called()
            self.assertEqual(fmt, "strace")
            self.assertEqual(backend, "python_fallback")
            self.assertEqual(len(spans), 4)
            self.assertEqual(skipped, 0)
            self.assertEqual(res["parser_backend"], "python_fallback")
            self.assertGreaterEqual(res["cross_thread_sync_edges"], 2)

    def test_critical_path_prefer_epem_delegation_cli_and_fallback(self) -> None:
        strace_text = (
            '100 1000.000000 openat(AT_FDCWD, "/etc/a.toml", O_RDONLY) = 3 <0.020000>\n'
            '100 1000.025000 read(3, "hi", 2) = 2 <0.005000>\n'
        )
        epem_jsonl = (
            json.dumps({"t_ms": 0.0, "duration_ms": 20.0, "tid": 100, "event": "openat", "subsystem": "fs_open"})
            + "\n"
            + json.dumps({"t_ms": 25.0, "duration_ms": 5.0, "tid": 100, "event": "read", "subsystem": "fs_read"})
            + "\n"
        )

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "sample.strace"
            sp.write_text(strace_text, encoding="utf-8")

            def fake_epem_run(cmd, **kwargs):
                out_idx = cmd.index("--emit-jsonl") + 1
                Path(cmd[out_idx]).write_text(epem_jsonl, encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            # 1. Explicit prefer_epem=True delegates to epem -> parser_backend == "epem_canonical"
            with mock.patch("perfgate.critical_path.shutil.which", return_value="/usr/local/bin/epem"), \
                 mock.patch("perfgate.critical_path.subprocess.run", side_effect=fake_epem_run):
                res_epem = critical_path.analyze_trace_file(sp, fmt="strace", prefer_epem=True)
            self.assertEqual(res_epem["parser_backend"], "epem_canonical")
            self.assertEqual(res_epem["trace_format"], "strace")
            self.assertEqual(res_epem["span_count"], 2)
            self.assertEqual(res_epem["categories"][0]["category"], "fs_open")

            # 2. CLI --prefer-epem delegates to epem -> parser_backend == "epem_canonical"
            out_json = Path(td) / "cli_epem.json"
            with mock.patch("perfgate.critical_path.shutil.which", return_value="/usr/local/bin/epem"), \
                 mock.patch("perfgate.critical_path.subprocess.run", side_effect=fake_epem_run):
                rc = cli.main(["critical-path", str(sp), "--format", "strace", "--prefer-epem", "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            cli_data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(cli_data["parser_backend"], "epem_canonical")
            self.assertEqual(cli_data["categories"][0]["category"], "fs_open")

            # 3. prefer_epem=True when epem absent -> clean Tier 2 python_fallback
            with mock.patch("perfgate.critical_path.shutil.which", return_value=None):
                res_fb_absent = critical_path.analyze_trace_file(sp, fmt="strace", prefer_epem=True)
            self.assertEqual(res_fb_absent["parser_backend"], "python_fallback")
            self.assertEqual(res_fb_absent["span_count"], 2)

            # 4. prefer_epem=True when epem exits non-zero -> clean Tier 2 python_fallback
            def fake_epem_fail(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="parse error")

            with mock.patch("perfgate.critical_path.shutil.which", return_value="/usr/local/bin/epem"), \
                 mock.patch("perfgate.critical_path.subprocess.run", side_effect=fake_epem_fail):
                res_fb_err = critical_path.analyze_trace_file(sp, fmt="strace", prefer_epem=True)
            self.assertEqual(res_fb_err["parser_backend"], "python_fallback")
            self.assertEqual(res_fb_err["span_count"], 2)


if __name__ == "__main__":
    unittest.main()
