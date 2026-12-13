"""Iteration 3 unit tests: PG007 speculative buffered streams, expanded PG006, recall & fast-paths."""

from __future__ import annotations

import unittest

from perfgate.config import PerfGateConfig
from perfgate.hygiene import (
    RULE_ASYNC_BLOCKING,
    RULE_SPECULATIVE_BUFFERED_FIRST_MATCH,
    RULE_STAT_OPEN_DOUBLE_SCAN,
    RULE_TROJAN_SOURCE,
    scan_rust_source,
)


class Iter3MultipliersTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = PerfGateConfig()

    def test_pg007_catches_speculative_buffered_first_match_and_skips_drains(self) -> None:
        src = """
const MAX_CONCURRENT_PROBES: usize = 256;

async fn find_nearest_ancestor(fs: &dyn Fs, probes: Vec<String>) -> Option<String> {
    let mut results = futures::stream::iter(probes)
        .map(|p| async move {
            match fs.get_metadata(&p).await {
                Ok(_) => Ok(Some(p)),
                Err(_) => Ok(None),
            }
        })
        .buffered(MAX_CONCURRENT_PROBES);

    while let Some(result) = results.next().await {
        if let Some(found) = result.ok().flatten() {
            return Some(found);
        }
    }
    None
}

async fn find_first_unordered(urls: Vec<String>) -> Option<String> {
    let mut stream = futures::stream::iter(urls)
        .map(|u| async move { fetch_url(&u).await })
        .buffer_unordered(16);
    let mut hit = None;
    while let Some(item) = stream.next().await {
        if item.is_ok() {
            hit = item.ok();
            break;
        }
    }
    hit
}

async fn drain_all_collect(paths: Vec<String>) -> Vec<String> {
    futures::stream::iter(paths)
        .map(|p| async move { tokio::fs::read_to_string(&p).await.unwrap_or_default() })
        .buffered(MAX_CONCURRENT_PROBES)
        .collect::<Vec<_>>()
        .await
}

async fn drain_all_while_no_short_circuit(paths: Vec<String>) -> Vec<String> {
    let mut stream = futures::stream::iter(paths)
        .map(|p| async move { tokio::fs::read_to_string(&p).await.unwrap_or_default() })
        .buffered(32);
    let mut out = Vec::new();
    while let Some(content) = stream.next().await {
        out.push(content);
    }
    out
}
"""
        findings = scan_rust_source(src, "src/find_up.rs", self.cfg)
        pg007 = [f for f in findings if f.rule_id == RULE_SPECULATIVE_BUFFERED_FIRST_MATCH]
        self.assertEqual(len(pg007), 2, f"Expected 2 PG007 findings, got: {pg007}")
        self.assertEqual(pg007[0].severity, "warning")
        self.assertIn("MAX_CONCURRENT_PROBES", pg007[0].message)
        self.assertIn("buffer_unordered(16)", pg007[1].message)

    def test_pg006_expanded_get_metadata_double_stat(self) -> None:
        src = """
async fn resolve_root(fs: &dyn Fs, candidate: &Path) -> Option<bool> {
    let dot_git = candidate.join(".git");
    let metadata = fs
        .get_metadata(&dot_git.uri(), Default::default(), None)
        .await
        .ok()?;
    if !metadata.is_directory {
        return None;
    }
    let dot_git_uri = candidate.join(".git").uri();
    let dot_git_metadata = fs
        .get_metadata(&dot_git_uri, Default::default(), None)
        .await
        .ok()?;
    Some(dot_git_metadata.is_file)
}
"""
        findings = scan_rust_source(src, "src/trust.rs", self.cfg)
        pg006 = [f for f in findings if f.rule_id == RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(len(pg006), 1, f"Expected 1 PG006 double-stat finding, got: {pg006}")
        self.assertIn("double-stat", pg006[0].message)
        self.assertIn("dot_git", pg006[0].message)

    def test_pg006_expanded_metadata_to_read_and_size_symlink_guards(self) -> None:
        src = """
async fn load_unguarded(path: &Path) -> Option<Vec<u8>> {
    match tokio::fs::metadata(path.as_path()).await {
        Ok(metadata) if !metadata.is_file() => return None,
        Ok(_) => {}
        Err(_) => return None,
    }
    tokio::fs::read(path.as_path()).await.ok()
}

async fn load_with_size_cap(path: &Path) -> Option<Vec<u8>> {
    let meta = tokio::fs::metadata(path).await.ok()?;
    if meta.len() > 1024 * 1024 {
        return None;
    }
    tokio::fs::read(path).await.ok()
}

async fn load_with_symlink_guard(path: &Path) -> Option<Vec<u8>> {
    let meta = tokio::fs::symlink_metadata(path).await.ok()?;
    if meta.is_symlink() {
        return None;
    }
    tokio::fs::read(path).await.ok()
}

fn scan_dir(dir: &Path) -> std::io::Result<()> {
    if dir.is_dir() {
        let _ = std::fs::read_dir(dir)?;
    }
    Ok(())
}
"""
        findings = scan_rust_source(src, "src/instructions.rs", self.cfg)
        pg006 = [f for f in findings if f.rule_id == RULE_STAT_OPEN_DOUBLE_SCAN]
        self.assertEqual(len(pg006), 2, f"Expected 2 PG006 findings, got: {pg006}")
        self.assertIn("ErrorKind::NotFound | ErrorKind::IsADirectory", pg006[0].message)
        self.assertIn("ErrorKind::NotFound | ErrorKind::NotADirectory", pg006[1].message)

    def test_recall_path_try_exists_and_tempfile_builder(self) -> None:
        src = """
async fn probe_and_create(p: &std::path::Path, async_p: &AsyncPath) {
    let _ = p.try_exists();
    let _ = async_p.try_exists().await;
    let _ = tempfile::Builder::new().prefix("codex").tempfile();
}
"""
        findings = scan_rust_source(src, "src/recall.rs", self.cfg)
        blocking = [f for f in findings if f.rule_id == RULE_ASYNC_BLOCKING]
        self.assertEqual(len(blocking), 2, f"Expected 2 blocking findings, got: {blocking}")
        self.assertIn("Path::try_exists", blocking[0].message)
        self.assertIn("tempfile::Builder", blocking[1].message)

    def test_non_ascii_trojan_source_regex_fast_path(self) -> None:
        clean_utf8 = "// 日本語コメント — café 🚀\npub fn greet() -> &'static str { \"héllo\" }\n"
        self.assertEqual(scan_rust_source(clean_utf8, "src/utf8.rs", self.cfg), [])

        bidi_src = "fn check() {\n    // evil \u202e override\n}\n"
        findings = scan_rust_source(bidi_src, "src/bidi.rs", self.cfg)
        trojan = [f for f in findings if f.rule_id == RULE_TROJAN_SOURCE]
        self.assertEqual(len(trojan), 1)
        self.assertEqual(trojan[0].line, 2)
        self.assertIn("U+202E", trojan[0].message)


if __name__ == "__main__":
    unittest.main()
