"""Regression tests for false-positive elimination and deeper static rules (PG008-PG010)."""

from __future__ import annotations

import unittest

from perfgate import hygiene
from perfgate.config import PerfGateConfig


class TestPrecisionAndDeeperRules(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = PerfGateConfig()

    # --- 1. PG001 false-positive eliminations ---

    def test_pg001_ignores_metadata_chain_is_file_and_is_dir(self) -> None:
        src = """
async fn check_creds(path: &std::path::Path, root: &std::path::Path) -> std::io::Result<bool> {
    if !tokio::fs::metadata(path).await?.is_file() {
        return Ok(false);
    }
    let multi = tokio::fs::metadata(root)
        .await?
        .is_dir();
    Ok(multi)
}
"""
        findings = hygiene.scan_rust_source(src, "src/creds.rs", self.cfg)
        pg001 = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(pg001, [], f"Metadata::is_file/is_dir must not trigger PG001: {pg001}")

    def test_pg001_downgrades_block_on_only_bootstrap_async_fn(self) -> None:
        # Modeled on zed#68211: private async fn only invoked synchronously via block_on
        src = """
fn main() {
    smol::block_on(spawn_server());
}

async fn spawn_server() {
    tokio::task::yield_now().await;
    std::thread::sleep(std::time::Duration::from_millis(50));
}

pub async fn shared_executor_handler() {
    tokio::task::yield_now().await;
    std::thread::sleep(std::time::Duration::from_millis(50));
}
"""
        findings = hygiene.scan_rust_source(src, "src/proxy.rs", self.cfg)
        pg001 = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(pg001), 2)
        by_fn = {("spawn_server" if "spawn_server" in f.message else "shared"): f for f in pg001}
        self.assertEqual(by_fn["spawn_server"].severity, "warning")
        self.assertIn("block_on", by_fn["spawn_server"].message)
        self.assertEqual(by_fn["shared"].severity, "error")

    def test_pg001_downgrades_single_client_stdio_non_loop_but_keeps_loop_error(self) -> None:
        # Modeled on atuin#4990: single-client MCP/stdio server vs blocking inside a loop
        src = """
use rmcp::transport::StdioTransport;

async fn handle_one_off(path: &std::path::Path) {
    tokio::task::yield_now().await;
    let _ = std::fs::read_to_string(path);
}

async fn handle_loop(paths: &[std::path::PathBuf]) {
    tokio::task::yield_now().await;
    for p in paths {
        let _ = std::fs::read_to_string(p);
    }
}
"""
        findings = hygiene.scan_rust_source(src, "src/mcp.rs", self.cfg)
        pg001 = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(pg001), 2)
        one_off = next(f for f in pg001 if "handle_one_off" in f.message)
        in_loop = next(f for f in pg001 if "handle_loop" in f.message)
        self.assertEqual(one_off.severity, "warning")
        self.assertIn("single-client stdio/startup", one_off.message)
        self.assertEqual(in_loop.severity, "error")

    # --- 2. PG006 false-positive eliminations & TOCTOU race labeling ---

    def test_pg006_skips_symlink_metadata_anti_follow_guard_and_while_let_shadowing(self) -> None:
        src = """
fn safe_symlink_checks(path: &std::path::Path, root: &std::path::Path, dirs: Vec<std::path::PathBuf>) -> std::io::Result<()> {
    // 1. symlink_metadata + is_file rejects symlinks (File::open would follow them)
    match std::fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() => return Ok(()),
        Ok(_) => {}
        Err(_) => return Ok(()),
    }
    let _ = std::fs::File::open(path)?;

    // 2. symlink_metadata + is_dir rejects symlinked directories
    if !std::fs::symlink_metadata(root)?.is_dir() {
        return Ok(());
    }
    let _ = std::fs::read_dir(root)?;

    // 3. `while let Some(directory)` shadows outer `directory`
    let mut pending = Vec::new();
    for directory in dirs {
        let meta = std::fs::metadata(&directory)?;
        if meta.is_dir() {
            pending.push(directory);
        }
    }
    while let Some(directory) = pending.pop() {
        let _ = std::fs::read_dir(&directory)?;
    }
    Ok(())
}
"""
        findings = hygiene.scan_rust_source(src, "src/safe_fs.rs", self.cfg)
        pg006 = [f for f in findings if f.rule_id == hygiene.RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(pg006, [], f"Anti-symlink guards and shadowed loop vars must not trigger PG006: {pg006}")

    def test_pg006_highlights_toctou_race_when_open_propagates_error(self) -> None:
        # Modeled on cargo#17904
        src = """
fn load_manifest(path: &std::path::Path) -> std::io::Result<Option<String>> {
    if path.exists() {
        return Ok(Some(std::fs::read_to_string(path)?));
    }
    Ok(None)
}
"""
        findings = hygiene.scan_rust_source(src, "src/compile.rs", self.cfg)
        pg006 = [f for f in findings if f.rule_id == hygiene.RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(len(pg006), 1)
        self.assertIn("TOCTOU race", pg006[0].message)
        self.assertIn("fails with NotFound", pg006[0].message)

    # --- 3. PG008: Unbuffered File I/O ---

    def test_pg008_detects_unbuffered_file_in_serde_and_loops_and_skips_bufwriter(self) -> None:
        src = """
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

fn bad_serde_write(path: &std::path::Path, data: &str) -> std::io::Result<()> {
    let mut file = File::create(path)?;
    serde_json::to_writer(&mut file, data).unwrap();
    Ok(())
}

fn bad_inline_reader(path: &std::path::Path) -> std::io::Result<String> {
    let v: String = serde_json::from_reader(File::open(path)?).unwrap();
    Ok(v)
}

fn bad_loop_write(path: &std::path::Path, rows: &[&str]) -> std::io::Result<()> {
    let mut out = File::create(path)?;
    for row in rows {
        writeln!(out, "{row}")?;
    }
    Ok(())
}

fn good_buffered_io(path: &std::path::Path, rows: &[&str], data: &str) -> std::io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, data).unwrap();
    for row in rows {
        writeln!(writer, "{row}")?;
    }
    let reader = BufReader::new(File::open(path)?);
    let _v: String = serde_json::from_reader(reader).unwrap();
    let mut buf = Vec::new();
    serde_json::to_writer(&mut buf, data).unwrap();
    Ok(())
}
"""
        findings = hygiene.scan_rust_source(src, "src/store.rs", self.cfg)
        pg008 = [f for f in findings if f.rule_id == hygiene.RULE_UNBUFFERED_FILE_IO]
        self.assertEqual(len(pg008), 3, f"Expected 3 PG008 findings, got: {pg008}")
        msgs = " ".join(f.message for f in pg008)
        self.assertIn("serde_json::to_writer", msgs)
        self.assertIn("serde_json::from_reader", msgs)
        self.assertIn("writeln!", msgs)

    # --- 4. PG009: Synchronous lock guard held across .await ---

    def test_pg009_detects_std_lock_across_await_and_skips_safe_patterns(self) -> None:
        src = """
use std::sync::Mutex;

async fn bad_held_guard(mu: &Mutex<Vec<u8>>) {
    let mut guard = mu.lock().unwrap();
    guard.push(1);
    do_io().await;
}

async fn bad_stdout_lock() {
    let mut stdout = std::io::stdout().lock();
    loop {
        do_io().await;
    }
}

async fn good_dropped_before_await(mu: &Mutex<Vec<u8>>) {
    let mut guard = mu.lock().unwrap();
    guard.push(1);
    drop(guard);
    do_io().await;
}

async fn good_scoped_block(mu: &Mutex<Vec<u8>>) {
    {
        let mut guard = mu.lock().unwrap();
        guard.push(1);
    }
    do_io().await;
}

async fn good_temp_extracted_value(mu: &Mutex<Vec<u8>>) {
    let snapshot = mu.lock().unwrap().clone();
    let taken = std::mem::take(&mut *mu.lock().unwrap());
    let _ = (snapshot, taken);
    do_io().await;
}

async fn good_tokio_async_lock(mu: &tokio::sync::Mutex<Vec<u8>>) {
    let mut guard = mu.lock().await;
    guard.push(1);
    do_io().await;
}
"""
        findings = hygiene.scan_rust_source(src, "src/async_lock.rs", self.cfg)
        pg009 = [f for f in findings if f.rule_id == hygiene.RULE_STD_LOCK_ACROSS_AWAIT]
        self.assertEqual(len(pg009), 2, f"Expected 2 PG009 findings, got: {pg009}")
        self.assertTrue(all(f.severity == "error" for f in pg009))
        msgs = " ".join(f.message for f in pg009)
        self.assertIn("bad_held_guard", msgs)
        self.assertIn("bad_stdout_lock", msgs)

    # --- 5. PG010: Loop-invariant Regex / reqwest::Client init ---

    def test_pg010_detects_regex_and_reqwest_in_loops_and_skips_cached_or_outside(self) -> None:
        src = """
use std::sync::OnceLock;

fn bad_regex_in_loop(lines: &[&str]) -> usize {
    let mut count = 0;
    for line in lines {
        let re = regex::Regex::new(r"^ERROR:\\s+\\d+").unwrap();
        if re.is_match(line) {
            count += 1;
        }
    }
    count
}

async fn bad_client_in_loop(urls: &[&str]) {
    for url in urls {
        let client = reqwest::Client::new();
        let _ = client.get(*url).send().await;
    }
}

fn good_cached_and_hoisted(lines: &[&str]) -> usize {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let hoisted = regex::Regex::new(r"^INFO:").unwrap();
    let mut count = 0;
    for line in lines {
        let re = RE.get_or_init(|| regex::Regex::new(r"^WARN:").unwrap());
        if re.is_match(line) || hoisted.is_match(line) {
            count += 1;
        }
    }
    count
}
"""
        findings = hygiene.scan_rust_source(src, "src/loops.rs", self.cfg)
        pg010 = [f for f in findings if f.rule_id == hygiene.RULE_LOOP_INVARIANT_EXPENSIVE_INIT]
        self.assertEqual(len(pg010), 2, f"Expected 2 PG010 findings, got: {pg010}")
        msgs = " ".join(f.message for f in pg010)
        self.assertIn("regex::Regex::new", msgs)
        self.assertIn("reqwest::Client::new", msgs)

    def test_sarif_metadata_includes_pg008_pg009_pg010(self) -> None:
        sarif = hygiene.to_sarif({"findings": []})
        rule_ids = {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
        self.assertIn(hygiene.RULE_UNBUFFERED_FILE_IO, rule_ids)
        self.assertIn(hygiene.RULE_STD_LOCK_ACROSS_AWAIT, rule_ids)
        self.assertIn(hygiene.RULE_LOOP_INVARIANT_EXPENSIVE_INIT, rule_ids)


    # --- 6. Round 2 (10-subagent refinement) precision & recall tests ---

    def test_pg001_local_meta_vars_allow_attr_inner_async_block_and_transitive_block_on(self) -> None:
        src = """
fn main() {
    smol::block_on(outer_bootstrap());
}

async fn outer_bootstrap() {
    inner_bootstrap().await;
}

async fn inner_bootstrap() {
    tokio::task::yield_now().await;
    std::thread::sleep(std::time::Duration::from_millis(10));
}

async fn local_meta_and_allow(entry: tokio::fs::DirEntry, parent: &std::path::Path) -> std::io::Result<()> {
    let kind = entry.file_type().await?;
    if kind.is_dir() {
        return Ok(());
    }
    let dir = tokio::fs::symlink_metadata(parent).await?;
    if !dir.is_dir() {
        return Ok(());
    }
    Ok(())
}

#[allow(clippy::disallowed_methods)]
async fn explicitly_allowed(path: &std::path::Path) {
    tokio::task::yield_now().await;
    let _ = std::fs::read_to_string(path);
}

async fn outer_with_zero_await_inner_block(path: &std::path::Path) {
    tokio::task::yield_now().await;
    let fut = async move {
        let _ = std::fs::read_to_string(path);
    };
    fut.await;
}

async unsafe fn unsafe_async_blocking(path: &std::path::Path) {
    tokio::task::yield_now().await;
    let _ = std::fs::read_to_string(path);
}
"""
        findings = hygiene.scan_rust_source(src, "src/pg001_refined.rs", self.cfg)
        pg001 = [f for f in findings if f.rule_id == hygiene.RULE_ASYNC_BLOCKING]
        self.assertEqual(len(pg001), 3, f"Expected 3 PG001 findings, got: {pg001}")
        by_key = {}
        for f in pg001:
            if "inner_bootstrap" in f.message:
                by_key["transitive"] = f
            elif "async block" in f.message:
                by_key["inner_block"] = f
            elif "unsafe_async_blocking" in f.message:
                by_key["unsafe_async"] = f
        self.assertEqual(by_key["transitive"].severity, "warning")
        self.assertIn("block_on", by_key["transitive"].message)
        self.assertEqual(by_key["inner_block"].severity, "warning")
        self.assertIn("no .await in async block", by_key["inner_block"].message)
        self.assertEqual(by_key["unsafe_async"].severity, "error")

    def test_pg006_multi_branch_match_else_branch_try_exists_parent_mkdir_and_hints(self) -> None:
        src = """
use std::fs as sfs;

fn safe_multi_branch_and_else(p: &std::path::Path, q: &std::path::Path) -> std::io::Result<()> {
    match std::fs::metadata(p) {
        Ok(m) if m.is_dir() => {
            let _ = std::fs::read_dir(p)?;
        }
        Ok(m) if m.is_file() => {
            let _ = std::fs::read_to_string(p)?;
        }
        _ => {}
    }
    if let Ok(m) = std::fs::metadata(q) {
        let _ = m.len();
    } else {
        let _ = std::fs::metadata(q)?;
    }
    Ok(())
}

fn tp_try_exists_and_parent_mkdir(
    compressed_path: &std::path::Path,
    parent: &std::path::Path,
    aliased_path: &std::path::Path,
    file_path: &std::path::Path,
) -> std::io::Result<()> {
    if compressed_path.try_exists()? {
        std::fs::create_dir_all(parent)?;
        let _ = std::fs::File::open(compressed_path).ok();
    }
    if aliased_path.exists() {
        let _ = sfs::read_to_string(aliased_path)?;
    }
    let _m = std::fs::metadata(file_path)?;
    let _f = std::fs::File::open(file_path)?;
    Ok(())
}
"""
        findings = hygiene.scan_rust_source(src, "src/pg006_refined.rs", self.cfg)
        pg006 = [f for f in findings if f.rule_id == hygiene.RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(len(pg006), 3, f"Expected 3 PG006 findings, got: {pg006}")
        msgs = " | ".join(f.message for f in pg006)
        self.assertIn("compressed_path", msgs)
        self.assertIn("aliased_path", msgs)
        self.assertIn("file.metadata() on the handle", msgs)

    def test_pg008_adapters_with_capacity_tokio_loop_and_byte_reads(self) -> None:
        src = """
use std::fs::File;
use std::io::{BufWriter, Read};

fn tp_adapters_and_byte_reads(path: &std::path::Path, out_path: &std::path::Path) -> std::io::Result<()> {
    let file = File::open(path)?;
    let _v: serde_json::Value = serde_json::from_reader(file.take(4096)).unwrap();

    let mut raw = File::open(path)?;
    let mut tiny = [0u8; 4];
    for _ in 0..10 {
        raw.read_exact(&mut tiny)?;
    }

    let raw2 = File::open(path)?;
    let _b = raw2.bytes();

    let good_cap = BufWriter::with_capacity(65536, File::create(out_path)?);
    serde_json::to_writer(good_cap, &1u8).unwrap();
    let _csv = csv::Writer::from_writer(File::create(out_path)?);
    Ok(())
}

async fn tp_tokio_file_in_loop(path: &std::path::Path, chunks: &[&[u8]]) -> std::io::Result<()> {
    let mut f = tokio::fs::File::create(path).await?;
    for c in chunks {
        f.write_all(c).await?;
    }
    Ok(())
}
"""
        findings = hygiene.scan_rust_source(src, "src/pg008_refined.rs", self.cfg)
        pg008 = [f for f in findings if f.rule_id == hygiene.RULE_UNBUFFERED_FILE_IO]
        self.assertEqual(len(pg008), 4, f"Expected 4 PG008 findings, got: {pg008}")
        msgs = " | ".join(f.message for f in pg008)
        self.assertIn("serde_json::from_reader", msgs)
        self.assertIn("read_exact", msgs)
        self.assertIn(".bytes()", msgs)
        self.assertIn("tokio::io::BufWriter::new", msgs)

    def test_pg009_path_aware_drop_prefix_ops_let_else_and_deferred_future(self) -> None:
        src = """
use std::sync::{Mutex, RwLock};

async fn safe_prefix_and_into_inner(mu: &Mutex<u32>, rw: &RwLock<u32>, async_mu: &tokio::sync::Mutex<u32>) {
    let v = *rw.read().unwrap();
    let inner = mu.lock().unwrap().into_inner();
    let fut = async_mu.lock();
    let _g = fut.await;
    let _ = (v, inner);
    do_io().await;
}

async fn bad_branch_only_drop_and_let_else(mu: &Mutex<Vec<u8>>, cond: bool) {
    let guard = mu.lock().unwrap();
    if cond {
        drop(guard);
        return;
    }
    do_io().await;
}

async fn bad_let_else_lock(mu: &Mutex<Vec<u8>>) {
    let Ok(guard) = mu.lock() else {
        return;
    };
    do_io().await;
    drop(guard);
}
"""
        findings = hygiene.scan_rust_source(src, "src/pg009_refined.rs", self.cfg)
        pg009 = [f for f in findings if f.rule_id == hygiene.RULE_STD_LOCK_ACROSS_AWAIT]
        self.assertEqual(len(pg009), 2, f"Expected 2 PG009 findings, got: {pg009}")
        msgs = " | ".join(f.message for f in pg009)
        self.assertIn("bad_branch_only_drop_and_let_else", msgs)
        self.assertIn("bad_let_else_lock", msgs)

    def test_pg010_regex_set_iter_closures_and_static_turbofish_exclusions(self) -> None:
        src = """
use reqwest::blocking::Client;
use std::sync::LazyLock;

fn tp_and_fp(items: &[&str], opt: Option<&str>) {
    let _matches: Vec<bool> = items
        .iter()
        .map(|s| regex::RegexSet::new([r"^foo", r"^bar"]).unwrap().is_match(s))
        .collect();
    for _ in items {
        let _c = Client::new();
    }
    // Safe: Option::map is not an iterator loop; LazyLock turbofish & thread_local are cached
    let _o = opt.map(|s| regex::Regex::new(r"^baz").unwrap().is_match(s));
    for _ in items {
        static RE: LazyLock<regex::Regex> = LazyLock::<regex::Regex>::new(|| regex::Regex::new(r"^ok").unwrap());
        let _ = &*RE;
    }
}
"""
        findings = hygiene.scan_rust_source(src, "src/pg010_refined.rs", self.cfg)
        pg010 = [f for f in findings if f.rule_id == hygiene.RULE_LOOP_INVARIANT_EXPENSIVE_INIT]
        self.assertEqual(len(pg010), 2, f"Expected 2 PG010 findings, got: {pg010}")
        msgs = " | ".join(f.message for f in pg010)
        self.assertIn("RegexSet::new", msgs)
        self.assertIn("Client::new", msgs)

    def test_pg011_loop_format_push_string_and_outside_loop_skip(self) -> None:
        src = """
fn build_report(items: &[&str]) -> String {
    let mut out = String::new();
    out.push_str(&format!("header: {}", items.len()));
    for item in items {
        out.push_str(&format!("- {item}\\n"));
        out += &format!("  len={}\\n", item.len());
    }
    out
}
"""
        findings = hygiene.scan_rust_source(src, "src/report.rs", self.cfg)
        pg011 = [f for f in findings if f.rule_id == hygiene.RULE_LOOP_FORMAT_PUSH_STRING]
        self.assertEqual(len(pg011), 2, f"Expected 2 PG011 findings, got: {pg011}")
        self.assertTrue(all(f.severity == "warning" for f in pg011))
        self.assertTrue(all("std::fmt::Write" in f.message for f in pg011))

    def test_pg012_quadratic_vec_contains_and_remove_zero(self) -> None:
        src = """
fn quadratic_cases(items: &[String], groups: &[Vec<String>], queue: &mut Vec<String>) {
    let mut seen: Vec<String> = Vec::new();
    for g in groups {
        for x in g {
            if !seen.contains(x) {
                seen.push(x.clone());
            }
        }
    }
    while !queue.is_empty() {
        let _ = queue.remove(0);
    }
    // Safe: single loop contains() and loop-local Vec::remove(0)
    for x in items {
        let _ = seen.contains(x);
        let mut local = vec![1, 2];
        let _ = local.remove(0);
    }
}
"""
        findings = hygiene.scan_rust_source(src, "src/quad.rs", self.cfg)
        pg012 = [f for f in findings if f.rule_id == hygiene.RULE_QUADRATIC_VEC_IN_LOOP]
        self.assertEqual(len(pg012), 2, f"Expected 2 PG012 findings, got: {pg012}")
        msgs = " | ".join(f.message for f in pg012)
        self.assertIn("seen.contains", msgs)
        self.assertIn("queue.remove(0)", msgs)

    def test_lexical_cfg_smt_and_syntax_hardening(self) -> None:
        from perfgate import cfg_smt, commute, rust_lex, rust_syntax

        # Byte char literal masked cleanly; .github glob preserved; const-generic brace skipped
        masked = rust_lex.mask_rust_comments_and_strings("let c = b'{'; fn f<const N: usize>() -> Foo<{ N < 4 }> { 1 }")
        self.assertNotIn("'{", masked)
        brace = rust_lex.find_fn_body_brace(masked, masked.index("fn f") + 4)
        self.assertEqual(masked[brace:], "{ 1 }")
        self.assertTrue(rust_lex.matches_any_glob(".github/workflows/ci.rs", (".github/**/*.rs",)))

        # CFG-SMT: comments, unknown call predicate version("1.70"), r#true, Emscripten unix+wasm
        self.assertFalse(cfg_smt.check_windows_reachable(['all(version("1.70"), unix)']).satisfiable)
        self.assertFalse(cfg_smt.check_windows_reachable(["// comment\nunix"]).satisfiable)
        self.assertTrue(
            cfg_smt.check_joint_satisfiable(['all(target_family = "unix", target_family = "wasm")']).satisfiable
        )
        self.assertIsInstance(cfg_smt.parse_cfg_expr("r#true"), cfg_smt.CfgAtom)

        # HRTB `for<'a>` and `impl Trait for Type` are not loops
        non_loops = "impl<'a> Foo for Bar where for<'b> &'b T: Send { fn f() { let _ = 1; } }"
        self.assertEqual(hygiene._collect_loop_spans(non_loops, 0, len(non_loops) - 1), [])

        # rust_syntax: destructuring `Foo { a: x }` keeps `x`, turbofish callees detected, reads exclude callees/fields
        reads, writes = rust_syntax.reads_and_writes("let Foo { a: x } = bar::<u32>(y.field);")
        self.assertIn("x", writes)
        self.assertIn("y", reads)
        self.assertNotIn("bar", reads)
        self.assertNotIn("field", reads)
        res = commute.assess_statement_pair("let a = parse::<u32>(x);", "let b = parse::<u32>(y);")
        self.assertEqual(res.verdict, rust_syntax.VERDICT_HAZARD)
        self.assertTrue(any("unanalyzed_callees" in h for h in res.hazards))

    def test_sarif_metadata_includes_pg011_and_pg012(self) -> None:
        sarif = hygiene.to_sarif({"findings": []})
        rule_ids = {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
        self.assertIn(hygiene.RULE_LOOP_FORMAT_PUSH_STRING, rule_ids)
        self.assertIn(hygiene.RULE_QUADRATIC_VEC_IN_LOOP, rule_ids)


if __name__ == "__main__":
    unittest.main()
