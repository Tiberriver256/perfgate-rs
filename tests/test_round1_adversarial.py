"""Adversarial regression tests for Round-1 rubric fixes (Experts #1-#8)."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from perfgate import cache_audit, cli, commute, cone, critical_path, fuzzer, hygiene, patch_dp, read_rust
from perfgate.config import HygieneConfig, PerfGateConfig


class TestRound1Adversarial(unittest.TestCase):
    # --- Hygiene (Expert #1 Rust precision + git diff) ---

    def test_hygiene_ignores_std_fs_types_and_nested_sync_fn_and_tracks_use_and_async_blocks(self) -> None:
        src = """
use std::fs;
use std::thread::sleep;
use std::time::Duration;

pub async fn ok_types_and_nested_sync(meta: std::fs::Metadata) {
    let _ = meta;
    fn inner_sync_helper() {
        let _ = std::fs::read_to_string("sync_only.txt");
    }
    let _ = inner_sync_helper;
}

pub async fn uses_imported_fs_and_sleep() {
    let _ = fs::read_to_string("a.toml");
    sleep(Duration::from_millis(5));
}

pub fn spawns_async_move_block() {
    let _fut = async move {
        let _ = std::fs::read("inside_async_block.bin");
    };
}

#[cfg(all(test, unix))]
mod unix_tests {
    pub async fn test_fn() {
        let _ = std::fs::read("ok_in_all_test_unix.bin");
    }
}
"""
        findings = hygiene.scan_rust_source(src, "src/lib.rs", PerfGateConfig())
        lines = sorted(f.line for f in findings)
        self.assertEqual([f.rule_id for f in findings], [hygiene.RULE_ASYNC_BLOCKING] * 3)
        # Lines 15 (fs::read_to_string), 16 (sleep), 21 (std::fs::read in async move block)
        self.assertEqual(lines, [15, 16, 21])

    def test_hygiene_git_diff_from_subdirectory_with_merge_base(self) -> None:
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
            sub = repo / "crates" / "app" / "src"
            sub.mkdir(parents=True)
            rs = sub / "lib.rs"
            rs.write_text("pub async fn f() {\n    let _ = 1;\n}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True, env=env)

            # Commit a second change introducing blocking std::fs call
            rs.write_text(
                'pub async fn f() {\n    let _ = std::fs::read("x");\n    tokio::task::yield_now().await;\n}\n',
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "add-fs"], check=True, env=env)

            # Scan from subdirectory using --git-ref HEAD~1
            res = hygiene.run_hygiene(sub, git_diff=True, git_ref="HEAD~1")
            self.assertEqual(res["summary"]["errors"], 1)
            self.assertEqual(res["findings"][0]["rule_id"], hygiene.RULE_ASYNC_BLOCKING)

    # --- Cone & Read-Rust (Expert #1 syntax & optional/target deps) ---

    def test_cone_filters_optional_and_target_deps_and_honors_workspace_exclude(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Cargo.toml").write_text(
                '[workspace]\nmembers = ["app", "opt_dep", "win_dep", "excluded_crate"]\n'
                'exclude = ["excluded_crate"]\nresolver = "2"\n',
                encoding="utf-8",
            )
            for name, body in (
                (
                    "app",
                    '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n\n'
                    '[dependencies]\nopt_dep = { path = "../opt_dep", optional = true }\n\n'
                    "[target.'cfg(windows)'.dependencies]\nwin_dep = { path = \"../win_dep\" }\n",
                ),
                ("opt_dep", '[package]\nname = "opt_dep"\nversion = "0.1.0"\nedition = "2021"\n'),
                ("win_dep", '[package]\nname = "win_dep"\nversion = "0.1.0"\nedition = "2021"\n'),
                ("excluded_crate", '[package]\nname = "excluded_crate"\nversion = "0.1.0"\nedition = "2021"\n'),
            ):
                d = root / name
                (d / "src").mkdir(parents=True)
                (d / "Cargo.toml").write_text(body, encoding="utf-8")
                (d / "src" / "lib.rs").write_text("pub fn f() {}\n", encoding="utf-8")

            # Default: optional non-default & windows target deps excluded
            res_default = cone.map_workspace_cone(
                root, groups={"main": ("app",)}, force_tomllib=True
            )
            self.assertNotIn("excluded_crate", res_default["crates"])
            self.assertEqual(res_default["groups"]["main"]["reachable_crates"], ["app"])

            # With include_optional=True
            res_opt = cone.map_workspace_cone(
                root, groups={"main": ("app",)}, force_tomllib=True, include_optional=True
            )
            self.assertIn("opt_dep", res_opt["groups"]["main"]["reachable_crates"])
            self.assertNotIn("win_dep", res_opt["groups"]["main"]["reachable_crates"])

            # With target=x86_64-pc-windows-msvc
            res_win = cone.map_workspace_cone(
                root,
                groups={"main": ("app",)},
                force_tomllib=True,
                target="x86_64-pc-windows-msvc",
            )
            self.assertIn("win_dep", res_win["groups"]["main"]["reachable_crates"])

    def test_read_rust_macros_trait_sigs_attrs_and_fallback_modifiers(self) -> None:
        src = (
            "#[inline]\n"
            "pub const fn magic() -> usize { 42 }\n\n"
            'pub extern "C" fn c_entry() {}\n\n'
            "pub unsafe async fn raw_async() {}\n\n"
            "macro_rules! my_macro {\n"
            "    () => { 1 };\n"
            "}\n\n"
            "pub trait Runner {\n"
            "    fn run(&self) -> usize;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "items.rs"
            fp.write_text(src, encoding="utf-8")

            res_ts = read_rust.read_rust_file(fp)
            names_ts = {it["name"]: it for it in res_ts["items"]}
            self.assertIn("magic", names_ts)
            self.assertEqual(names_ts["magic"]["start_line"], 1)  # includes leading #[inline]
            self.assertIn("my_macro", names_ts)
            self.assertIn("run", names_ts)

            res_fb = read_rust.read_rust_file(fp, force_fallback=True)
            names_fb = {it["name"]: it for it in res_fb["items"]}
            self.assertTrue({"magic", "c_entry", "raw_async", "my_macro", "Runner"}.issubset(names_fb.keys()))
            self.assertEqual(names_fb["magic"]["start_line"], 1)

            res_lines = read_rust.read_rust_file(fp, line_range=(1, 2))
            self.assertNotIn("items", res_lines)
            self.assertIn("line_slice", res_lines)

    # --- Commute & Cache Audit ---

    def test_commute_division_modulo_move_overlap_and_index_lhs(self) -> None:
        div = commute.assess_statement_pair("let a = x / y;", "let b = z + 1;")
        self.assertEqual(div.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("arithmetic_panic_hazard" in h for h in div.hazards))

        mod = commute.assess_statement_pair("let a = x % y;", "let b = z + 1;")
        self.assertEqual(mod.verdict, commute.VERDICT_HAZARD)

        # Unborrowed shared identifier read -> potential move / use-after-move overlap
        mv = commute.assess_statement_pair("let a = s;", "let b = s;")
        self.assertEqual(mv.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("potential_move_overlap" in h for h in mv.hazards))

        # Index LHS write
        idx = commute.assess_statement_pair("let a = arr[0];", "arr[0] = 9;")
        self.assertEqual(idx.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("data_dependency_WAR" in h for h in idx.hazards))

    def test_cache_audit_flags_shadowing_unsafe_and_macros(self) -> None:
        src = """
fn shadow_case(x: i32) -> i32 {
    let a = x.abs();
    let x = 99;
    let b = x.abs();
    a + b
}

fn unsafe_case(x: i32) -> i32 {
    let a = x.abs();
    unsafe { core::hint::black_box(x); }
    let b = x.abs();
    a + b
}

fn macro_case(x: i32) -> i32 {
    let a = x.abs();
    println!("{}", x);
    let b = x.abs();
    a + b
}
"""
        res = cache_audit.audit_rust_source(src, include_all_calls=True)
        by_fn = {c["function"]: c for c in res["candidates"]}
        self.assertEqual(by_fn["shadow_case"]["verdict"], cache_audit.VERDICT_HAZARD)
        self.assertEqual(by_fn["unsafe_case"]["verdict"], cache_audit.VERDICT_HAZARD)
        self.assertEqual(by_fn["macro_case"]["verdict"], cache_audit.VERDICT_HAZARD)

    # --- Patch DP ---

    def test_patch_dp_rejects_inf_synergy_and_negative_risk_and_cli_schema(self) -> None:
        with self.assertRaises(ValueError):
            patch_dp.solve_patch_dp(
                patch_dp.PatchProblem(patches=(patch_dp.Patch("a", 1.0, risk=-1),))
            )
        with self.assertRaises(ValueError):
            patch_dp.solve_patch_dp(
                patch_dp.PatchProblem(
                    patches=(patch_dp.Patch("a", 1.0), patch_dp.Patch("b", 1.0)),
                    synergies=(patch_dp.Synergy("a", "b", bonus=float("inf")),),
                )
            )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prob.json"
            p.write_text(
                json.dumps(
                    {
                        "patches": [{"id": "p1", "gain": 5.0, "cost": 1, "risk": 0}],
                        "conflicts": [],
                        "synergies": [],
                        "max_cost": 2,
                    }
                ),
                encoding="utf-8",
            )
            out = Path(td) / "sol.json"
            rc = cli.main(["select-patches", str(p), "--json-out", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], "1.0")
            self.assertTrue(data["verification"]["verified_optimal"])

    # --- Fuzzer, CLI errors, Action & Single-Source-of-Truth Packaging ---

    def test_fuzzer_openssl_cert_validation_custom_sqlite_and_honest_cache_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ca = fuzzer.setup_scenario("proxy_ca_bundle", Path(td) / "ca", params={"cert_count": 1})
            pem_path = ca["artifacts"]["ca_bundle"]
            if shutil.which("openssl"):
                proc = subprocess.run(
                    ["openssl", "x509", "-in", pem_path, "-noout", "-subject"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("subject=", proc.stdout)

            # Custom SQLite db_path and db_env_var
            custom_db = str(Path(td) / "custom_dir" / "app.db")
            wal = fuzzer.setup_scenario(
                "contended_sqlite_wal",
                Path(td) / "wal",
                params={"db_path": custom_db, "db_env_var": "MY_APP_DB"},
            )
            self.assertEqual(wal["artifacts"]["sqlite_db"], custom_db)
            self.assertEqual(wal["env"]["MY_APP_DB"], custom_db)

            # fresh_copy_per_run on contended_sqlite_wal must honestly report cache_state == "warm"
            res = fuzzer.run_fuzz_benchmark(
                "contended_sqlite_wal",
                [sys.executable, "-c", "print(1)"],
                runs=1,
                cache_mode="fresh_copy_per_run",
            )
            self.assertEqual(res["cache_state"], "warm")
            self.assertEqual(res["schema_version"], "1.0")

    def test_cli_hidden_hold_wal_lock_and_exit_2_on_missing_file_json(self) -> None:
        # hold-wal-lock must be suppressed from `fuzz --help`
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["fuzz", "--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertNotIn("hold-wal-lock", buf.getvalue())

        # Missing file returns exit 2 and clean JSON error when --json is passed
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(err_buf):
            rc = cli.main(["read-rust", "/nonexistent/does_not_exist.rs", "--json"])
        self.assertEqual(rc, 2)
        payload = json.loads(err_buf.getvalue())
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertIn("error", payload)

    def test_single_source_packaged_assets_and_action_yml_is_sha_pinned_and_safe(self) -> None:
        root = Path(__file__).resolve().parent.parent
        # Single source of truth under perfgate/{presets,clippy,skill}; no top-level duplicates
        for pkg_rel, top_dir in (
            (root / "perfgate" / "presets" / "codex.toml", root / "presets"),
            (root / "perfgate" / "clippy" / "startup-clippy.toml", root / "clippy"),
            (root / "perfgate" / "skill" / "SKILL.md", root / "skill"),
        ):
            self.assertTrue(pkg_rel.is_file(), f"Missing packaged asset {pkg_rel}")
            self.assertFalse(top_dir.exists(), f"Duplicate top-level directory should be removed: {top_dir}")

        action_text = (root / ".github" / "actions" / "perfgate" / "action.yml").read_text(encoding="utf-8")
        # All external `uses:` must be pinned to 40-char commit SHAs
        uses_refs = re.findall(r"uses:\s+([^\s]+)", action_text)
        self.assertGreaterEqual(len(uses_refs), 2)
        for ref in uses_refs:
            self.assertRegex(ref, r"@[0-9a-f]{40}$", f"Unpinned action reference: {ref}")
        # Zero `${{ inputs.` inside any `run:` block
        in_run = False
        for line in action_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("run:"):
                in_run = True
                self.assertNotIn("${{ inputs.", stripped)
            elif in_run and line and not line.startswith(" " * 8) and not line.startswith("\t"):
                in_run = False
            elif in_run:
                self.assertNotIn("${{ inputs.", line, f"Unsafe input interpolation in run: {line}")


if __name__ == "__main__":
    unittest.main()
