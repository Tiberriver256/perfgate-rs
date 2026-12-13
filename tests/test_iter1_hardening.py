"""Unit tests for Iteration 1 hardening: cfg_smt, hygiene precision/recall/PG006, config, and clippy tiers."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from perfgate import cfg_smt, config, hygiene
from perfgate.config import DEFAULT_IGNORE_GLOBS, PerfGateConfig


class TestIter1Hardening(unittest.TestCase):
    # --- 1. cfg_smt.py ---

    def test_cfg_smt_unix_target_os_includes_aix_and_haiku_and_vendor_env_axioms(self) -> None:
        if not cfg_smt.HAS_Z3:
            self.skipTest("z3-solver not installed")
        # aix and haiku must be SAT under unix (and not(macos))
        res_aix = cfg_smt.check_production_reachable(
            ['all(unix, not(target_os = "macos"), target_os = "aix")']
        )
        self.assertTrue(res_aix.satisfiable)
        self.assertEqual(res_aix.witness["target_os"], "aix")  # type: ignore[index]
        self.assertTrue(res_aix.witness["unix"])  # type: ignore[index]

        res_haiku = cfg_smt.check_production_reachable(['all(unix, target_os = "haiku")'])
        self.assertTrue(res_haiku.satisfiable)
        self.assertEqual(res_haiku.witness["target_os"], "haiku")  # type: ignore[index]

        # Sound vendor/env axioms
        self.assertFalse(cfg_smt.check_windows_reachable(['target_vendor = "apple"']).satisfiable)
        self.assertFalse(cfg_smt.check_windows_reachable(['target_env = "musl"']).satisfiable)
        res_msvc = cfg_smt.check_production_reachable(['all(target_env = "msvc", unix)'])
        self.assertFalse(res_msvc.satisfiable)

        # LRU cache hit check
        cfg_smt._solve_with_z3_cached.cache_clear()
        cfg_smt.check_windows_reachable(["all(unix,   not(windows))"])
        cfg_smt.check_windows_reachable(["all(unix, not(windows))"])
        info = cfg_smt._solve_with_z3_cached.cache_info()
        self.assertGreaterEqual(info.hits, 1)

    # --- 2. hygiene.py attribute span scoping ---

    def test_item_span_after_attr_respects_array_semicolon_and_enum_commas(self) -> None:
        src = """
#[cfg(unix)]
const BUF: [u8; 4] = [1, 2, 3, 4];

enum Platform {
    #[cfg(unix)]
    Unix(tokio::net::UnixStream),
    Windows(u32),
}

pub async fn after_enum() {
    let _ = std::fs::read_to_string("should_still_be_flagged.txt");
}
"""
        findings = hygiene.scan_rust_source(src, "src/lib.rs", PerfGateConfig())
        # UnixStream is inside #[cfg(unix)] variant only; `after_enum` must NOT be swallowed by #[cfg(unix)]
        win_unix = [f for f in findings if f.rule_id == hygiene.RULE_WINDOWS_UNIX_TOKIO]
        blocking = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(win_unix, [])
        self.assertEqual(len(blocking), 1)

    # --- 3. hygiene.py FP elimination ---

    def test_same_file_off_executor_wrapper_propagation_vs_sync_wrapper(self) -> None:
        src = """
async fn run_scan<F, T>(f: F) -> T
where
    F: FnOnce() -> T + Send + 'static,
{
    tokio::task::spawn_blocking(f).await.unwrap()
}

async fn with_session_index_lock<T>(op: impl FnOnce() -> T + Send + 'static) -> T {
    tokio::task::spawn_blocking(move || {
        op()
    }).await.unwrap()
}

fn sync_wrapper(op: impl FnOnce()) {
    op();
}

pub async fn caller() {
    let _ = run_scan(|| std::fs::read_to_string("ok1.txt")).await;
    let _ = with_session_index_lock(|| std::fs::read_to_string("ok2.txt")).await;
    sync_wrapper(|| {
        let _ = std::fs::read_to_string("still_blocking.txt");
    });
}
"""
        findings = hygiene.scan_rust_source(src, "src/wrapper.rs", PerfGateConfig())
        blocking = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(blocking), 1)
        self.assertIn("still_blocking.txt", blocking[0].snippet)

    def test_open_options_tokio_conversion_and_dev_null_allowlist(self) -> None:
        src = """
use std::fs::File;

pub async fn safe_patterns(path: &std::path::Path) {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    let _ = tokio::fs::OpenOptions::from(options).open(path).await;
    let _ = std::fs::File::open("/dev/null");
    let _ = File::open("NUL");
}

pub async fn unsafe_patterns(path: &std::path::Path) {
    let _ = std::fs::OpenOptions::new().read(true).open(path);
    let _ = File::open(path);
}
"""
        findings = hygiene.scan_rust_source(src, "src/io.rs", PerfGateConfig())
        blocking = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(blocking), 2)
        self.assertTrue(all(f.line >= 12 for f in blocking))

    def test_parent_cfg_test_mod_inheritance_and_test_support_exclusion(self) -> None:
        blocking_src = 'pub async fn f() { let _ = std::fs::read_to_string("x"); }\n'
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src").mkdir()
            (root / "src" / "bin").mkdir()
            (root / "src" / "lib.rs").write_text(
                "#[cfg(test)]\nmod test_helpers;\npub mod prod;\n", encoding="utf-8"
            )
            (root / "src" / "test_helpers.rs").write_text(blocking_src, encoding="utf-8")
            (root / "src" / "prod.rs").write_text(blocking_src, encoding="utf-8")
            (root / "src" / "test_support.rs").write_text(blocking_src, encoding="utf-8")
            (root / "src" / "bin" / "test_driver.rs").write_text(blocking_src, encoding="utf-8")

            res = hygiene.run_hygiene(root)
            self.assertEqual([f["file"] for f in res["findings"]], ["src/prod.rs"])

    # --- 4. hygiene.py FN recall expansion ---

    def test_recall_use_imports_path_methods_and_blocking_crates(self) -> None:
        src = """
use std::fs::{File, OpenOptions};
use std::process::Command;
use std::net::TcpStream;
use std::thread;

pub async fn recall_cases(p: &std::path::Path) {
    let _ = File::open(p);
    let _ = OpenOptions::new().read(true).open(p);
    let _ = Command::new("ls");
    let _ = TcpStream::connect("127.0.0.1:80");
    thread::sleep(std::time::Duration::from_millis(1));
    let _ = p.canonicalize();
    let _ = p.exists();
    let _ = p.symlink_metadata();
    let _ = p.exists().await; // async custom method -> must NOT trigger
    let _ = tempfile::NamedTempFile::new();
    let _ = fs_err::read_to_string(p);
    let _ = walkdir::WalkDir::new(p);
    let _ = ignore::WalkBuilder::new(p);
    let _ = reqwest::blocking::get("https://example.com");
    let _ = rusqlite::Connection::open(p);
}
"""
        findings = hygiene.scan_rust_source(src, "src/recall.rs", PerfGateConfig())
        blocking = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        # 14 blocking calls (line with `.exists().await` must be excluded)
        self.assertEqual(len(blocking), 14)
        self.assertFalse(any(".await" in f.snippet for f in blocking))

    # --- 5. PG006 (RUST-STAT-OPEN-DOUBLE-SCAN) + 3 FP guards ---

    def test_pg006_double_scan_tp_and_all_three_fp_guards(self) -> None:
        src = """
pub fn tp_double_scan(path: &std::path::Path) -> std::io::Result<String> {
    if path.exists() {
        return std::fs::read_to_string(path);
    }
    Ok(String::new())
}

pub fn fp_guard_early_exit(path: &std::path::Path) -> std::io::Result<String> {
    if path.exists() {
        return Ok(String::new());
    }
    std::fs::read_to_string(path)
}

pub fn fp_guard_intervening_mutation(path: &std::path::Path) -> std::io::Result<String> {
    if !path.exists() {
        std::fs::write(path, "init")?;
    }
    std::fs::read_to_string(path)
}

pub fn fp_guard_metadata_receiver(path: &std::path::Path) -> std::io::Result<String> {
    let meta = std::fs::metadata(path)?;
    if meta.is_file() {
        return std::fs::read_to_string(path);
    }
    Ok(String::new())
}
"""
        findings = hygiene.scan_rust_source(src, "src/toctou.rs", PerfGateConfig())
        pg006 = [f for f in findings if f.rule_id == hygiene.RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(len(pg006), 1)
        self.assertEqual(pg006[0].severity, "warning")
        self.assertEqual(pg006[0].line, 3)

    # --- 6. config.py ignore_globs union & clippy tiers ---

    def test_config_unions_default_ignore_globs_and_clippy_tiers_exist(self) -> None:
        cfg = config.load_config(preset="codex")
        for default_glob in DEFAULT_IGNORE_GLOBS:
            self.assertIn(default_glob, cfg.hygiene.ignore_globs)
        self.assertIn("app-server-daemon/**", cfg.hygiene.ignore_globs)
        self.assertIn("getconf", cfg.hygiene.disallowed_startup_spawns)

        root = Path(__file__).resolve().parent.parent
        self.assertTrue((root / "perfgate" / "clippy" / "startup-clippy-tier1.toml").is_file())
        self.assertTrue((root / "perfgate" / "clippy" / "startup-clippy-tier2.toml").is_file())


if __name__ == "__main__":
    unittest.main()
