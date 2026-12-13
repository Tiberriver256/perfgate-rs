"""Unit tests for Round 6 tooling gardening improvements."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from perfgate import cli, critical_path, hygiene
from perfgate.config import PerfGateConfig


class TestRound6Gardening(unittest.TestCase):
    def test_off_executor_closures_exempted_in_async_fn(self) -> None:
        src = """
use std::path::PathBuf;
use std::io;

pub(crate) async fn snapshot(path: PathBuf) -> io::Result<()> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("daemon-snapshot".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let _ = std::fs::remove_file(&path);
            let _ = tx.send(Ok(()));
        })?;
    let _ = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(1));
    });
    std::thread::scope(|s| {
        s.spawn(|| {
            let _ = std::fs::read_to_string("a.txt");
        });
    });
    tokio::task::block_in_place(|| {
        let _ = std::fs::metadata("b.txt");
    });
    rx.await.unwrap()
}
"""
        findings = hygiene.scan_rust_source(src, "src/daemon_thread_recovery.rs", PerfGateConfig())
        blocking = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(blocking, [])

    def test_tokio_spawn_still_flagged_in_async_fn(self) -> None:
        src = """
pub async fn bad() {
    tokio::spawn(async move {
        let _ = std::fs::read_to_string("blocking.txt");
    });
}
"""
        findings = hygiene.scan_rust_source(src, "src/bad.rs", PerfGateConfig())
        blocking = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(blocking), 1)

    def test_default_test_file_exclusion_and_opt_in(self) -> None:
        blocking_src = """
pub async fn f() {
    let _ = std::fs::read_to_string("x");
}
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = {
                "src/lib.rs": blocking_src,
                "src/app/tests.rs": blocking_src,
                "src/foo_test.rs": blocking_src,
                "src/foo_tests.rs": blocking_src,
                "tests/common/helper.rs": blocking_src,
                "benches/startup.rs": blocking_src,
                "examples/demo.rs": blocking_src,
            }
            for rel, content in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            # Default directory scan skips all test/bench/example files
            res_default = hygiene.run_hygiene(root)
            self.assertEqual(res_default["scanned_files"], 1)
            self.assertFalse(res_default["include_tests"])
            self.assertEqual([f["file"] for f in res_default["findings"]], ["src/lib.rs"])

            # Opt-in include_tests=True scans all 7 files
            res_all = hygiene.run_hygiene(root, include_tests=True)
            self.assertEqual(res_all["scanned_files"], 7)
            self.assertTrue(res_all["include_tests"])
            self.assertEqual(len(res_all["findings"]), 7)

            # Explicit single-file target named *_test.rs is still scanned by default
            res_single = hygiene.run_hygiene(root / "src/foo_test.rs")
            self.assertEqual(res_single["scanned_files"], 1)
            self.assertEqual(len(res_single["findings"]), 1)

            # CLI --include-tests round-trip
            json_out = root / "out.json"
            rc = cli.main(["hygiene", str(root), "--include-tests", "--json-out", str(json_out)])
            self.assertEqual(rc, 0)
            cli_data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(cli_data["scanned_files"], 7)
            self.assertTrue(cli_data["include_tests"])

    def test_prefer_epem_missing_binary_reports_fallback_reason(self) -> None:
        sample_strace = (
            "100 12:00:00.000000 openat(AT_FDCWD, \"/tmp/a\", O_RDONLY) = 3 <0.010000>\n"
            "100 12:00:00.015000 read(3, \"hi\", 2) = 2 <0.005000>\n"
        )
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "sample.strace"
            trace.write_text(sample_strace, encoding="utf-8")

            # Default (prefer_epem=False): no fallback reason
            res_default = critical_path.analyze_trace_file(trace, fmt="strace")
            self.assertEqual(res_default["parser_backend"], "python_fallback")
            self.assertNotIn("epem_fallback_reason", res_default)

            # Explicit prefer_epem=True with missing epem binary records fallback reason
            with patch("perfgate.critical_path.shutil.which", return_value=None):
                res_pref = critical_path.analyze_trace_file(trace, fmt="strace", prefer_epem=True)
                self.assertEqual(res_pref["parser_backend"], "python_fallback")
                self.assertEqual(
                    res_pref.get("epem_fallback_reason"),
                    "epem binary not found on PATH; fell back to python_fallback",
                )

                out_json = Path(td) / "cp.json"
                rc = cli.main(
                    ["critical-path", str(trace), "--format", "strace", "--prefer-epem", "--json-out", str(out_json)]
                )
                self.assertEqual(rc, 0)
                cli_res = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(
                    cli_res.get("epem_fallback_reason"),
                    "epem binary not found on PATH; fell back to python_fallback",
                )


if __name__ == "__main__":
    unittest.main()
