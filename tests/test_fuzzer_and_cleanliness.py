"""Unit tests for perfgate.fuzzer (persistent WAL lock, valid X.509 PEM, SARIF, worktree) and cleanliness."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

from perfgate import cli, fuzzer


class TestFuzzerAndCleanliness(unittest.TestCase):
    def test_persistent_wal_lock_blocks_concurrent_writer_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fixture = fuzzer.setup_scenario("contended_sqlite_wal", root)
            db = Path(fixture["artifacts"]["sqlite_db"])
            pidfile = Path(fixture["artifacts"]["pidfile"])
            ready = Path(fixture["artifacts"]["ready_file"])

            proc = fuzzer.start_wal_lock_holder(db, pidfile, ready)
            try:
                self.assertIsNone(proc.poll())
                self.assertTrue(pidfile.is_file())
                conn = sqlite3.connect(str(db), isolation_level=None, timeout=0.05)
                try:
                    with self.assertRaises(sqlite3.OperationalError):
                        conn.execute("BEGIN IMMEDIATE;")
                finally:
                    conn.close()
            finally:
                fuzzer.stop_wal_lock_holder(proc)

            self.assertFalse(pidfile.exists())
            conn2 = sqlite3.connect(str(db), isolation_level=None, timeout=1.0)
            try:
                conn2.execute("BEGIN IMMEDIATE;")
                conn2.execute("ROLLBACK;")
            finally:
                conn2.close()

    def test_proxy_ca_bundle_valid_der_and_deep_git_worktree_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ca = fuzzer.setup_scenario("proxy_ca_bundle", Path(td) / "ca", params={"cert_count": 2})
            pem_text = Path(ca["artifacts"]["ca_bundle"]).read_text(encoding="utf-8")
            self.assertEqual(pem_text.count("-----BEGIN CERTIFICATE-----"), 2)
            # Extract first cert and verify DER SEQUENCE tag (0x30)
            b64 = pem_text.split("-----BEGIN CERTIFICATE-----\n")[1].split("-----END CERTIFICATE-----")[0]
            der = base64.b64decode(b64)
            self.assertEqual(der[0], 0x30)
            self.assertGreater(len(der), 200)

            wt = fuzzer.setup_scenario("deep_git_worktree", Path(td) / "wt", params={"commits": 2})
            self.assertEqual(wt["workdir"], wt["artifacts"]["worktree"])
            self.assertTrue((Path(wt["workdir"]) / ".git").exists())

    def test_fuzz_run_sarif_reports_real_failures_and_fail_on_regression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sarif_path = Path(td) / "nested" / "fuzz.sarif"
            rc = cli.main(
                [
                    "fuzz",
                    "run",
                    "large_tree",
                    "--cmd",
                    f"{sys.executable} -c 'import sys; sys.exit(3)'",
                    "--runs",
                    "1",
                    "--sarif",
                    str(sarif_path),
                    "--fail-on-regression",
                ]
            )
            self.assertEqual(rc, 1)
            sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            run = sarif["runs"][0]
            self.assertGreaterEqual(len(run["tool"]["driver"]["rules"]), 2)
            self.assertEqual(len(run["results"]), 1)
            self.assertEqual(run["results"][0]["ruleId"], "FUZZ-NONZERO-EXIT")
            self.assertEqual(
                run["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"], 1
            )

    def test_fuzz_setup_json_and_default_cmd_from_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            setup_out = Path(td) / "setup.json"
            rc_setup = cli.main(
                ["fuzz", "setup", "symlink_maze", str(Path(td) / "maze"), "--json-out", str(setup_out)]
            )
            self.assertEqual(rc_setup, 0)
            sdata = json.loads(setup_out.read_text(encoding="utf-8"))
            self.assertEqual(sdata["schema_version"], "1.0")

            cfg_path = Path(td) / "perfgate.toml"
            cfg_path.write_text(
                f'[fuzzer]\ndefault_cmd = ["{sys.executable}", "-c", "print(1)"]\n',
                encoding="utf-8",
            )
            run_out = Path(td) / "run.json"
            rc_run = cli.main(
                ["fuzz", "run", "large_tree", "--config", str(cfg_path), "--runs", "1", "--json-out", str(run_out)]
            )
            self.assertEqual(rc_run, 0)
            rdata = json.loads(run_out.read_text(encoding="utf-8"))
            self.assertEqual(rdata["exit_codes"], [0])
            self.assertEqual(rdata["schema_version"], "1.0")

    def test_zero_hardcoded_paths_zero_codex_in_core_zero_z3_theater(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        pkg_dir = repo_root / "perfgate"

        # 1. Core Python modules: zero hardcoded personal paths, zero codex, zero Hegel, zero PROVEN_SAFE
        forbidden_core = (
            "/home/spark",
            "/working_dir",
            "/tmp/codex_bin",
            "scp_epem_sdk",
            "scp_v4_engine",
            "PROVEN_SAFE",
            "hegel",
            "codex",
        )
        for py_file in sorted(pkg_dir.glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            lower = text.lower()
            for needle in forbidden_core:
                if needle == "codex" and py_file.name == "cli.py":
                    # CLI help text mentions example `--preset codex`
                    continue
                self.assertNotIn(
                    needle.lower(),
                    lower,
                    f"Forbidden token `{needle}` found in {py_file.name}",
                )

        # 2. Zero Z3 theater: commute.py and cache_audit.py must NEVER import z3 or claim UNSAT
        for mod_name in ("commute.py", "cache_audit.py"):
            text = (pkg_dir / mod_name).read_text(encoding="utf-8")
            for needle in ("import z3", "from z3", "UNSAT", "PROVEN_SAFE"):
                self.assertNotIn(
                    needle.lower(),
                    text.lower(),
                    f"Z3 theater token `{needle}` found in {mod_name}",
                )

        # 3. Docs, README, and bundled skill: zero /home/spark, /working_dir, Hegel
        doc_files = [
            repo_root / "README.md",
            *sorted((repo_root / "docs").rglob("*.md")),
            *sorted((pkg_dir / "skill").rglob("*.md")),
        ]
        for md_file in doc_files:
            self.assertTrue(md_file.is_file(), f"Missing doc file {md_file}")
            lower = md_file.read_text(encoding="utf-8").lower()
            for needle in ("/home/spark", "/working_dir", "hegel"):
                self.assertNotIn(
                    needle,
                    lower,
                    f"Forbidden token `{needle}` found in {md_file.relative_to(repo_root)}",
                )


if __name__ == "__main__":
    unittest.main()
