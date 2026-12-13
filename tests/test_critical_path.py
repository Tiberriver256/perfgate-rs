"""Unit tests for perfgate.critical_path (epem JSONL, strace, Chrome Trace, Procmon CSV)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from perfgate import critical_path


class TestCriticalPath(unittest.TestCase):
    def test_epem_jsonl_uses_injected_ms_directly_and_skips_malformed_lines(self) -> None:
        # `queue_wait_ms` must NOT be added on top of `injected_ms`
        records = [
            json.dumps({"t_ms": 0.0, "tid": 100, "process": "app", "event": "openat", "subsystem": "config", "injected_ms": 100.0, "queue_wait_ms": 25.0}),
            "{malformed json line",
            json.dumps({"t_ms": 100.0, "tid": 100, "process": "app", "event": "openat", "subsystem": "sqlite", "injected_ms": 100.0, "queue_wait_ms": 10.0}),
            json.dumps({"t_ms": 0.0, "tid": 101, "process": "app", "event": "openat", "subsystem": "tls_init", "injected_ms": 160.0, "queue_wait_ms": 0.0}),
        ]
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "epem.jsonl"
            fp.write_text("\n".join(records) + "\n", encoding="utf-8")
            res = critical_path.analyze_trace_file(fp, fmt="epem")
            self.assertEqual(res["schema_version"], "1.0")
            self.assertEqual(res["trace_format"], "epem_jsonl")
            self.assertEqual(res["skipped_malformed_lines"], 1)
            self.assertAlmostEqual(res["makespan_ms"], 200.0, places=2)
            by_cat = {c["category"]: c for c in res["categories"]}
            self.assertAlmostEqual(by_cat["config"]["max_recoverable_makespan_ms"], 40.0, places=2)
            self.assertAlmostEqual(by_cat["tls_init"]["max_recoverable_makespan_ms"], 0.0, places=2)
            self.assertTrue(len(res["modeling_caveats"]) >= 2)

    def test_nested_chrome_trace_spans_preserve_child_exclusive_time(self) -> None:
        # 80ms `db` nested inside 100ms `startup`:
        # exclusive(db) = 80ms -> max makespan reduction = 80ms (NEVER 0ms!)
        # exclusive(startup) = 20ms -> max makespan reduction = 20ms
        trace = {
            "traceEvents": [
                {"name": "startup", "cat": "startup", "ph": "X", "pid": "main", "tid": "worker-1", "ts": 0, "dur": 100000},
                {"name": "open_db", "cat": "db", "ph": "X", "pid": "main", "tid": "worker-1", "ts": 10000, "dur": 80000},
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "nested.json"
            fp.write_text(json.dumps(trace), encoding="utf-8")
            res = critical_path.analyze_trace_file(fp)
            self.assertEqual(res["trace_format"], "chrome_trace")
            self.assertAlmostEqual(res["makespan_ms"], 100.0, places=2)
            by_cat = {c["category"]: c for c in res["categories"]}
            self.assertAlmostEqual(by_cat["db"]["exclusive_span_ms"], 80.0, places=2)
            self.assertAlmostEqual(by_cat["db"]["max_recoverable_makespan_ms"], 80.0, places=2)
            self.assertAlmostEqual(by_cat["startup"]["exclusive_span_ms"], 20.0, places=2)
            self.assertAlmostEqual(by_cat["startup"]["max_recoverable_makespan_ms"], 20.0, places=2)

    def test_strace_unfinished_resumed_and_epoch_ttt(self) -> None:
        strace_log = (
            '1234 1700000000.000000 openat(AT_FDCWD, "/etc/hosts", O_RDONLY <unfinished ...>\n'
            '[pid 1235] 1700000000.005000 stat("/tmp/x", 0x7ff) = 0 <0.010000>\n'
            '1234 1700000000.025000 <... openat resumed>) = 3 <0.025000>\n'
        )
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "trace.strace"
            fp.write_text(strace_log, encoding="utf-8")
            res = critical_path.analyze_trace_file(fp)
            self.assertEqual(res["trace_format"], "strace")
            self.assertEqual(res["span_count"], 2)
            self.assertEqual(res["thread_count"], 2)
            self.assertAlmostEqual(res["makespan_ms"], 25.0, places=2)

    def test_procmon_csv_ingestion(self) -> None:
        csv_text = (
            "Time of Day,Process Name,PID,TID,Operation,Path,Result,Duration\n"
            "12:00:00.0000000 PM,app.exe,42,100,CreateFile,C:\\cfg.toml,SUCCESS,0.0300000\n"
            "12:00:00.0300000 PM,app.exe,42,100,ReadFile,C:\\cfg.toml,SUCCESS,0.0200000\n"
        )
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "procmon.csv"
            fp.write_text(csv_text, encoding="utf-8")
            res = critical_path.analyze_trace_file(fp, fmt="procmon")
            self.assertEqual(res["trace_format"], "procmon")
            self.assertEqual(res["span_count"], 2)
            self.assertAlmostEqual(res["makespan_ms"], 50.0, places=2)


if __name__ == "__main__":
    unittest.main()
