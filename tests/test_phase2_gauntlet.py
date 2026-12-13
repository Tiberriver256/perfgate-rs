"""Phase 2 Gauntlet Hardening tests covering cross-codebase precision & recall upgrades."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from perfgate import cache_audit, cfg_smt, cli, commute, hygiene
from perfgate.config import PerfGateConfig
from perfgate.rust_syntax import INTERIOR_MUT_RE, VERDICT_NO_LOCAL_HAZARD


class TestPhase2Gauntlet(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = PerfGateConfig()

    # --- 1. PG001: Non-Tokio offload, GPUI/zero-await downgrade, Command::spawn, recall ---

    def test_pg001_non_tokio_off_executor_and_runtime_neutral_copy(self) -> None:
        src = """
async fn offload_variants(p: &std::path::Path) {
    let _ = smol::unblock(move || std::fs::read_to_string(p)).await;
    let _ = blocking::unblock(move || std::fs::read_to_string(p)).await;
    let _ = unblock(move || std::fs::read_to_string(p)).await;
    let _ = async_std::task::spawn_blocking(move || std::fs::read_to_string(p)).await;
    rayon::spawn(move || { let _ = std::fs::read_to_string(p); });
    rayon::join(|| std::fs::read_to_string(p), || std::fs::read_to_string(p));
    let _ = self.pool.run(move || std::fs::read_to_string(p)).await;
}

async fn real_blocking(p: &std::path::Path) {
    tokio::task::yield_now().await;
    let _ = std::fs::read_to_string(p);
}
"""
        findings = hygiene.scan_rust_source(src, "src/lib.rs", self.cfg)
        pg001 = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(pg001), 1, f"Expected 1 PG001, got: {pg001}")
        self.assertEqual(pg001[0].severity, "error")
        self.assertIn("smol::unblock", pg001[0].message)
        self.assertIn("spawn_blocking", pg001[0].message)

    def test_pg001_gpui_background_executor_and_zero_await_downgrade(self) -> None:
        src = """
fn launch_gpui(cx: &App) {
    cx.background_spawn(async move {
        tokio::task::yield_now().await;
        let _ = std::fs::read_to_string("a");
    });
    cx.background_executor().spawn(async move {
        tokio::task::yield_now().await;
        let _ = std::fs::read_to_string("b");
    });
}

async fn cmd_config_edit(path: &std::path::Path) {
    let _ = std::fs::read_to_string(path);
}
"""
        findings = hygiene.scan_rust_source(src, "src/gpui.rs", self.cfg)
        pg001 = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(pg001), 3, f"Expected 3 PG001 warnings, got: {pg001}")
        for f in pg001:
            self.assertEqual(f.severity, "warning", f"Expected warning severity: {f}")
        zero_await = [f for f in pg001 if "cmd_config_edit" in f.message]
        self.assertEqual(len(zero_await), 1)
        self.assertIn("(no .await in async fn", zero_await[0].message)

    def test_pg001_command_spawn_exempt_vs_output_status_flagged(self) -> None:
        src = """
use std::process::Command;

async fn launch_daemon(exe: &str) {
    tokio::task::yield_now().await;
    let mut service = Command::new(exe);
    service.args(["daemon", "start"]);
    let _ = service.spawn();

    let _ = std::process::Command::new(exe).arg("--bg").spawn();
}

async fn blocking_cmd(exe: &str) {
    tokio::task::yield_now().await;
    let _ = Command::new(exe).output();
    let _ = std::process::Command::new(exe).status();
}
"""
        findings = hygiene.scan_rust_source(src, "src/subproc.rs", self.cfg)
        pg001 = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(pg001), 2, f"Expected 2 blocking Command findings, got: {pg001}")
        self.assertTrue(all("blocking_cmd" in f.message for f in pg001))

    def test_pg001_recall_dunce_is_file_is_dir_and_allow_std_io(self) -> None:
        src = """
async fn recall_cases(path: &std::path::Path, meta: &std::fs::Metadata, file: std::fs::File) {
    tokio::task::yield_now().await;
    let _ = dunce::canonicalize(path);
    let _ = path.is_file();
    let _ = path.is_dir();
    let _ = AllowStdIo::new(file);
    // Metadata/FileType receivers must NOT trigger PG001
    let _ = meta.is_file();
    let _ = meta.is_dir();
}
"""
        findings = hygiene.scan_rust_source(src, "src/recall.rs", self.cfg)
        pg001 = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(pg001), 4, f"Expected 4 PG001 recall findings, got: {pg001}")
        labels = " ".join(f.message for f in pg001)
        for expected in ("dunce::canonicalize", "Path::is_file", "Path::is_dir", "AllowStdIo::new"):
            self.assertIn(expected, labels)

    # --- 2. PG006: Z3 joint cfg, get_metadata restriction, symlink_metadata, rebind, else, mtime, assert!, fs_err ---

    def test_pg006_z3_joint_cfg_eliminates_disjoint_unix_windows(self) -> None:
        self.assertFalse(cfg_smt.check_joint_satisfiable(["unix", "windows"]).satisfiable)
        self.assertTrue(cfg_smt.check_joint_satisfiable(["unix", 'target_os = "linux"']).satisfiable)

        src = """
fn file_identity(path: &std::path::Path) -> Option<u64> {
    #[cfg(unix)]
    {
        std::fs::metadata(path).ok().map(|_| 1)
    }
    #[cfg(windows)]
    {
        std::fs::File::open(path).ok().map(|_| 2)
    }
}
"""
        findings = hygiene.scan_rust_source(src, "src/session.rs", self.cfg)
        pg006 = [f for f in findings if f.rule_id == hygiene.RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(pg006, [], f"Disjoint #[cfg(unix)]/#[cfg(windows)] must not pair: {pg006}")

    def test_pg006_get_metadata_domain_filter_and_receiver_match(self) -> None:
        src = """
fn resolver_lookup(version_map: &VersionMap, version: &Version) {
    let _ = version_map.get_metadata(version);
    let _ = version_map.get_metadata(version);
}

fn diff_receivers(fs_a: &dyn Fs, fs_b: &dyn Fs, path: &Path) {
    let _ = fs_a.get_metadata(path);
    let _ = fs_b.get_metadata(path);
}

fn same_fs_receiver(fs: &dyn Fs, path: &Path) {
    let _ = fs.get_metadata(path);
    let _ = fs.get_metadata(path);
}
"""
        findings = hygiene.scan_rust_source(src, "src/resolver.rs", self.cfg)
        pg006 = [f for f in findings if f.rule_id == hygiene.RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(len(pg006), 1, f"Expected only same_fs_receiver PG006, got: {pg006}")
        self.assertIn("path", pg006[0].message)

    def test_pg006_symlink_rebind_await_mutation_else_mtime_assert_and_fs_err(self) -> None:
        src = """
async fn fp_cases(path: &std::path::Path, p: &std::path::Path, bad: &std::path::Path, tmp: &mut Temp) -> std::io::Result<()> {
    // 1. symlink_metadata -> is_symlink() -> metadata
    let sm = std::fs::symlink_metadata(path)?;
    if sm.file_type().is_symlink() {
        let _ = std::fs::metadata(path)?;
    }

    // 2. Variable shadowing + intervening .await
    let clang_path = get_env_path();
    let _ = std::fs::metadata(&clang_path);
    let clang_path = get_cache_path();
    update_sdk(&clang_path).await;
    let _ = std::fs::metadata(&clang_path);

    // 3. Mutation (set_permissions / sync_all) between metadata and read
    let perms = std::fs::metadata(path)?.permissions();
    tmp.set_permissions(perms)?;
    tmp.sync_all()?;
    let _ = std::fs::read(path)?;

    // 4. if/else opposite-branch dispatch
    if p.is_file() {
        handle_file(p);
    } else if !p.starts_with(bad) {
        let _ = std::fs::read_dir(p)?;
    }

    // 5. mtime cache early-return
    let meta = std::fs::metadata(bad)?;
    if meta.modified()? == cached_mtime {
        return Ok(());
    }
    let _ = std::fs::read(bad)?;

    // 6. assert! / debug_assert!
    assert!(p.exists());
    debug_assert!(p.is_file());
    let _ = std::fs::read(p)?;

    Ok(())
}

fn tp_fs_err(cfg_path: &std::path::Path) -> std::io::Result<String> {
    if cfg_path.exists() {
        return fs_err::read_to_string(cfg_path);
    }
    Ok(String::new())
}

async fn tp_fs_err_tokio(lock_path: &std::path::Path) -> std::io::Result<String> {
    if fs_err::tokio::try_exists(lock_path).await? {
        return fs_err::tokio::read_to_string(lock_path).await;
    }
    Ok(String::new())
}
"""
        findings = hygiene.scan_rust_source(src, "src/pg006_cases.rs", self.cfg)
        pg006 = [f for f in findings if f.rule_id == hygiene.RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(len(pg006), 2, f"Expected 2 fs_err PG006 TPs only, got: {pg006}")
        joined = " ".join(f.message for f in pg006)
        self.assertIn("cfg_path", joined)
        self.assertIn("lock_path", joined)

    # --- 3. PG007: suppress return Err(...) and yield/.push/.extend loops ---

    def test_pg007_suppresses_err_only_and_streaming_accumulating_loops(self) -> None:
        src = """
async fn expand_manifests(items: Vec<usize>) -> Result<Vec<usize>, ()> {
    let mut ids = Vec::new();
    let mut downloads = stream::iter(items)
        .map(|i| download_packed(i))
        .buffered(MAX_CONCURRENT_PACKFILE_TRANSFERS);
    while let Some(res) = downloads.next().await {
        match res {
            Ok(expanded) => ids.extend(expanded),
            Err(e) if is_perm(&e) => {}
            Err(_) => { return Err(()); }
        }
    }
    Ok(ids)
}

async fn stream_pages(chunks: Vec<usize>) {
    let mut fetches = stream::iter(chunks)
        .map(|p| fetch_page(p))
        .buffered(MAX_RECORDS_CONCURRENT_DOWNLOAD);
    while let Some(page) = fetches.next().await {
        if page.is_empty() { return; }
        yield page;
        if page.len() < 10 { break; }
    }
}

async fn first_match_tp(roots: Vec<PathBuf>) -> Option<PathBuf> {
    let mut probes = stream::iter(roots)
        .map(|p| probe_root(p))
        .buffered(MAX_CONCURRENT_PROBES);
    while let Some(hit) = probes.next().await {
        if let Some(found) = hit {
            return Some(found);
        }
    }
    None
}
"""
        findings = hygiene.scan_rust_source(src, "src/sync.rs", self.cfg)
        pg007 = [f for f in findings if f.rule_id == hygiene.RULE_SPECULATIVE_BUFFERED_FIRST_MATCH]
        self.assertEqual(len(pg007), 1, f"Expected only first_match_tp PG007, got: {pg007}")
        self.assertIn("MAX_CONCURRENT_PROBES", pg007[0].message)

    # --- 4. Default test / fixture / test-support exclusions ---

    def test_default_test_fixture_and_test_support_exclusions(self) -> None:
        for rel in (
            "crates/foo/testing/helpers.rs",
            "crates/foo/fixtures/sample.rs",
            "crates/foo/evals/run.rs",
            "crates/foo/rustc_fixtures/a.rs",
            "crates/foo/testutils/fs.rs",
            "crates/cargo-test-support/src/paths.rs",
            "crates/my-test-macro/src/lib.rs",
            "crates/foo-test/src/lib.rs",
            "crates/uv-test/src/lib.rs",
        ):
            self.assertTrue(
                hygiene._is_test_or_example_path(rel),
                f"Expected `{rel}` to be excluded by default",
            )

        self.assertFalse(hygiene._is_test_or_example_path("crates/uv-resolver/src/lib.rs"))

        src = """
#[cfg(any(test, feature = "test-support"))]
async fn helper_one(p: &std::path::Path) {
    tokio::task::yield_now().await;
    let _ = std::fs::read(p);
}

#[cfg(feature = "test_util")]
async fn helper_two(p: &std::path::Path) {
    tokio::task::yield_now().await;
    let _ = std::fs::read(p);
}
"""
        findings = hygiene.scan_rust_source(src, "src/lib.rs", self.cfg)
        self.assertEqual(findings, [], f"Expected test-support cfg fns excluded: {findings}")

    # --- 5. rust_syntax (.store), commute (cfg(test), vec!), cache_audit (disjoint if-let/match) ---

    def test_store_zero_arg_getter_vs_atomic_store_and_commute_vec_and_tests(self) -> None:
        self.assertIsNone(INTERIOR_MUT_RE.search("let s = mut_repo.store();"))
        self.assertIsNotNone(INTERIOR_MUT_RE.search("flag.store(true, Ordering::SeqCst);"))

        src = """
fn prod() {
    let a = vec![1, 2, 3];
    let b = vec![4, 5, 6];
    let _ = (a, b);
}

#[cfg(test)]
mod tests {
    #[test]
    fn inside_test() {
        let x = 1;
        let y = 2;
        let _ = (x, y);
    }
}
"""
        res_default = commute.analyze_rust_source(src, "src/lib.rs")
        fns_default = {c["function"] for c in res_default["candidates"]}
        self.assertEqual(fns_default, {"prod"})
        vec_pair = [c for c in res_default["candidates"] if "vec![1" in c["stmt_a"]][0]
        self.assertEqual(vec_pair["verdict"], VERDICT_NO_LOCAL_HAZARD, f"vec! should be pure: {vec_pair}")

        res_with_tests = commute.analyze_rust_source(src, "src/lib.rs", include_tests=True)
        fns_with_tests = {c["function"] for c in res_with_tests["candidates"]}
        self.assertIn("inside_test", fns_with_tests)

        # CLI --include-tests flag
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "sample.rs"
            fp.write_text(src, encoding="utf-8")
            rc = cli.main(["commute", str(fp), "--include-tests", "--json"])
            self.assertEqual(rc, 0)

    def test_cache_audit_disjoint_if_let_and_match_scopes(self) -> None:
        src = """
fn resolve_config(home_config_path: Option<PathBuf>, platform_config_dir: Option<PathBuf>) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(path) = home_config_path && path.exists() {
        paths.push(path);
    }
    if let Some(path) = platform_config_dir && path.exists() {
        paths.push(path);
    }
    paths
}

fn match_arms(x: Result<PathBuf, PathBuf>) -> bool {
    match x {
        Ok(path) => path.exists(),
        Err(path) => path.exists(),
    }
}

fn genuine_duplicate(path: &Path) -> bool {
    let a = path.exists();
    let b = path.exists();
    a && b
}
"""
        res = cache_audit.audit_rust_source(src, "cli/src/config.rs")
        fns = [c["function"] for c in res["candidates"]]
        self.assertNotIn("resolve_config", fns, f"Disjoint if-let path.exists() must not pair: {res['candidates']}")
        self.assertNotIn("match_arms", fns, f"Disjoint match-arm path.exists() must not pair: {res['candidates']}")
        self.assertIn("genuine_duplicate", fns)


if __name__ == "__main__":
    unittest.main()
