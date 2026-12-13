"""Unit tests for perfgate.hygiene (lexical scanner, globs, git-diff, SARIF 2.1.0, config)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from perfgate import cli, hygiene
from perfgate.config import HygieneConfig, PerfGateConfig, load_config


class TestHygiene(unittest.TestCase):
    def test_comments_raw_strings_and_test_attrs_do_not_trigger_false_positives(self) -> None:
        src = r'''
pub async fn clean_async() {
    // std::fs::read_to_string("foo");
    /* nested /* std::thread::sleep(std::time::Duration::from_secs(1)); */ */
    let _s1 = "std::fs::read(\"x\")";
    let _s2 = r#"std::process::Command::new("git").output()"#;
    let _res = tokio::task::spawn_blocking(|| {
        std::fs::read_to_string("ok_inside_spawn_blocking.txt")
    }).await;
}

#[cfg(test)]
mod tests {
    pub async fn test_helper() {
        let _ = std::fs::read_to_string("ok_in_test.txt");
    }
}

#[tokio::test]
async fn async_tokio_test_is_exempt() {
    let _ = std::fs::read_to_string("ok_in_tokio_test.txt");
}

#[test]
fn sync_test_is_exempt() {
    let _ = std::process::Command::new("git").output();
}
'''
        cfg = PerfGateConfig(hygiene=HygieneConfig(disallowed_startup_spawns=("git",)))
        findings = hygiene.scan_rust_source(src, "src/lib.rs", cfg)
        self.assertEqual(findings, [])

    def test_detects_blocking_in_async_fn(self) -> None:
        src = """
pub async fn bad_startup() {
    let _ = std::fs::read_to_string("config.toml");
    std::thread::sleep(std::time::Duration::from_millis(10));
}
"""
        findings = hygiene.scan_rust_source(src, "src/main.rs", PerfGateConfig())
        rules = [f.rule_id for f in findings]
        self.assertEqual(rules.count(hygiene.RULE_ASYNC_BLOCKING), 2)
        self.assertEqual(findings[0].line, 3)
        self.assertEqual(findings[1].line, 4)

    def test_detects_unix_tokio_inside_cfg_windows_and_ignores_not_any_windows(self) -> None:
        src = """
#[cfg(windows)]
fn win_only() {
    let _ = tokio::net::UnixStream::connect("/tmp/sock");
}

#[cfg(not(windows))]
fn unix_only() {
    let _ = tokio::net::UnixStream::connect("/tmp/sock");
}

#[cfg(not(any(windows, target_os = "macos")))]
fn linux_only() {
    let _ = tokio::net::UnixStream::connect("/tmp/sock");
}
"""
        findings = hygiene.scan_rust_source(src, "src/ipc.rs", PerfGateConfig())
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule_id, hygiene.RULE_WINDOWS_UNIX_TOKIO)
        self.assertEqual(findings[0].line, 4)

    def test_recursive_double_star_glob_matches_zero_and_nested_dirs(self) -> None:
        self.assertTrue(hygiene._matches_any_glob("core/src/lib.rs", ("core/src/**/*.rs",)))
        self.assertTrue(hygiene._matches_any_glob("core/src/config/mod.rs", ("core/src/**/*.rs",)))
        self.assertFalse(hygiene._matches_any_glob("other/src/lib.rs", ("core/src/**/*.rs",)))

    def test_detects_trojan_source_even_in_comments_and_tests(self) -> None:
        src = "#[cfg(test)]\n// hidden \u202e bidi override\nfn t() {}\n"
        findings = hygiene.scan_rust_source(src, "src/lib.rs", PerfGateConfig())
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule_id, hygiene.RULE_TROJAN_SOURCE)
        self.assertEqual(findings[0].line, 2)

    def test_disallowed_spawn_is_config_driven_not_hardcoded(self) -> None:
        src = 'fn start() { let _ = std::process::Command::new("git").arg("status"); }\n'
        default_findings = hygiene.scan_rust_source(src, "core/src/lib.rs", PerfGateConfig())
        self.assertEqual(default_findings, [])

        cfg = PerfGateConfig(
            hygiene=HygieneConfig(
                disallowed_startup_spawns=("git",),
                startup_path_globs=("core/src/**/*.rs",),
            )
        )
        cfg_findings = hygiene.scan_rust_source(src, "core/src/lib.rs", cfg)
        self.assertEqual(len(cfg_findings), 1)
        self.assertEqual(cfg_findings[0].rule_id, hygiene.RULE_DISALLOWED_SPAWN)

    def test_sarif_2_1_0_validity_and_fail_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bad.rs").write_text(
                "pub async fn f() { let _ = std::fs::read(\"x\"); tokio::task::yield_now().await; }\n", encoding="utf-8"
            )
            sarif_path = root / "nested" / "out.sarif"
            rc = cli.main(["hygiene", str(root), "--sarif", str(sarif_path), "--fail-on-error"])
            self.assertEqual(rc, 1)
            sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertIn("sarif-2.1.0", sarif["$schema"])
            run = sarif["runs"][0]
            self.assertEqual(run["tool"]["driver"]["name"], "perfgate")
            self.assertGreaterEqual(len(run["tool"]["driver"]["rules"]), 5)
            self.assertEqual(len(run["results"]), 1)
            loc = run["results"][0]["locations"][0]["physicalLocation"]
            self.assertEqual(loc["artifactLocation"]["uri"], "bad.rs")
            self.assertEqual(loc["region"]["startLine"], 1)

    def test_git_diff_scoping_and_protected_guard_removal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            env = dict(os.environ)
            env.update(
                {
                    "GIT_AUTHOR_NAME": "test",
                    "GIT_AUTHOR_EMAIL": "test@example.invalid",
                    "GIT_COMMITTER_NAME": "test",
                    "GIT_COMMITTER_EMAIL": "test@example.invalid",
                }
            )
            subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
            rs_file = repo / "src.rs"
            rs_file.write_text(
                "pub async fn old_fn() {\n"
                "    let _ = std::fs::read(\"legacy\");\n"
                "    SandboxPolicy::new();\n"
                "}\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True, env=env)

            rs_file.write_text(
                "pub async fn old_fn() {\n"
                "    let _ = std::fs::read(\"legacy\");\n"
                "    println!(\"removed guard\");\n"
                "}\n",
                encoding="utf-8",
            )
            cfg = PerfGateConfig(
                hygiene=HygieneConfig(protected_security_guards=("SandboxPolicy",))
            )
            res = hygiene.run_hygiene(repo, config=cfg, git_diff=True)
            self.assertEqual(res["schema_version"], "1.0")
            rules = [f["rule_id"] for f in res["findings"]]
            self.assertNotIn(hygiene.RULE_ASYNC_BLOCKING, rules)
            self.assertIn(hygiene.RULE_DIFF_SECURITY_GUARD, rules)

    def test_codex_preset_loads_and_layers_and_rejects_unknown_keys(self) -> None:
        cfg = load_config(preset="codex")
        self.assertEqual(cfg.project_name, "codex-rs")
        self.assertIn("git", cfg.hygiene.disallowed_startup_spawns)
        self.assertIn("SandboxPolicy", cfg.hygiene.protected_security_guards)
        self.assertIn("core/src/**/*.rs", cfg.hygiene.startup_path_globs)

        with tempfile.TemporaryDirectory() as td:
            local_toml = Path(td) / "perfgate.toml"
            local_toml.write_text(
                '[hygiene]\ndisallowed_startup_spawns = ["git", "curl"]\n',
                encoding="utf-8",
            )
            layered = load_config(repo_root=td, preset="codex")
            self.assertEqual(layered.hygiene.disallowed_startup_spawns, ("git", "curl"))
            self.assertIn("SandboxPolicy", layered.hygiene.protected_security_guards)

            bad_toml = Path(td) / "bad.toml"
            bad_toml.write_text('[hygiene]\ntypo_key = true\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(config_path=bad_toml)

            # CLI returns exit code 2 on unknown config key
            rc = cli.main(["hygiene", td, "--config", str(bad_toml)])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
