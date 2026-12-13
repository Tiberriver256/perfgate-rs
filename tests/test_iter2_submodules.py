"""Unit tests for Iteration 2 deep submodule hardening across all 7 perfgate-rs modules."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from perfgate import cache_audit, cli, commute, cone, critical_path, fuzzer, patch_dp, read_rust


class TestIter2Submodules(unittest.TestCase):
    # 1. critical_path.py: execve attribution, parent_tid, makespan_boundary_chain, subprocess CoZ
    def test_critical_path_execve_attribution_and_subprocess_coz(self) -> None:
        trace_lines = [
            '100 10:00:00.000000 execve("/usr/bin/app", ["app", "start"], 0x0) = 0 <0.001000>',
            '100 10:00:00.010000 clone(child_stack=NULL) = 200 <0.001000>',
            '200 10:00:00.012000 execve("/usr/bin/git", ["git", "ls-remote", "origin"], 0x0) = 0 <0.002000>',
            '200 10:00:00.020000 clone(child_stack=NULL) = 300 <0.001000>',
            '300 10:00:00.022000 execve("/usr/lib/git-core/git-remote-https", ["git-remote-https", "origin"], 0x0) = 0 <0.002000>',
            '300 10:00:00.025000 poll([{fd=3}], 1, 1000) = 1 <0.500000>',
            '200 10:00:00.025000 read(4, "refs\\n", 4096) = 5 <0.505000>',
            '200 10:00:00.530000 wait4(300, NULL, 0, NULL) = 300 <0.005000>',
            '100 10:00:00.015000 read(5, "refs\\n", 4096) = 5 <0.525000>',
            '100 10:00:00.540000 wait4(200, NULL, 0, NULL) = 200 <0.005000>',
            '100 10:00:00.545000 write(1, "done\\n", 5) = 5 <0.055000>',
        ]
        spans, skipped = critical_path.parse_strace_lines(trace_lines)
        self.assertEqual(skipped, 0)
        res = critical_path.analyze_spans(spans, trace_format="strace")

        by_tid = {t["tid"]: t for t in res["threads"]}
        self.assertEqual(by_tid[100]["cmdline"], "app start")
        self.assertIsNone(by_tid[100]["parent_tid"])
        self.assertEqual(by_tid[200]["cmdline"], "git ls-remote origin")
        self.assertEqual(by_tid[200]["parent_tid"], 100)
        self.assertEqual(by_tid[300]["cmdline"], "git-remote-https origin")
        self.assertEqual(by_tid[300]["parent_tid"], 200)

        self.assertTrue(res["makespan_boundary_chain"])
        self.assertEqual(res["makespan_boundary_chain"][0]["tid"], 100)

        subprocs = {sp["root_tid"]: sp for sp in res["subprocesses"]}
        self.assertIn(200, subprocs)
        git_sp = subprocs[200]
        self.assertEqual(git_sp["cmdline"], "git ls-remote origin")
        self.assertEqual(git_sp["subtree_tids"], [200, 300])
        # Virtually speeding up git subtree collapses the ~500ms pipe read + wait4 deadlock
        self.assertGreater(git_sp["max_recoverable_makespan_ms"], 450.0)
        self.assertGreater(git_sp["max_recoverable_makespan_pct"], 70.0)

    # 2. commute.py & rust_syntax.py: self tracking, tail return, &T Copy params, async_block, 3-tier await-only
    def test_commute_self_tail_immut_ref_async_block_and_await_only(self) -> None:
        src = """
struct State { count: usize }

impl State {
    fn mutate_and_return(mut self) -> Self {
        const TAG: usize = 1;
        self.count = TAG;
        self
    }
}

fn spawn_async(config: &Config, cwd: &Path) -> impl Future<Output = Result<(String, String), Error>> {
    async move {
        let a = load_alpha(config, cwd).await?;
        let b = load_beta(config, cwd).await?;
        let c = fetch_one(cwd).await;
        let d = fetch_two(cwd).await;
        let e = traced_a(cwd).await;
        let f = info!("hi").await;
        let g = dep_first(cwd).await;
        let h = dep_second(g).await;
        Ok((a, b))
    }
}
"""
        # Default mode: mutate_and_return has NO swap pairs (const skipped, tail `self` skipped)
        res_default = commute.analyze_rust_source(src)
        mut_pairs = [c for c in res_default["candidates"] if c["function"] == "mutate_and_return"]
        self.assertEqual(mut_pairs, [])

        # Direct self write/read check
        self_pair = commute.assess_statement_pair("self.count = 1;", "let x = self.count;")
        self.assertEqual(self_pair.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("data_dependency_RAW" in h for h in self_pair.hazards))

        # --await-only mode discovers async_block and emits 3-tier verdicts
        res_await = commute.analyze_rust_source(src, await_only=True)
        async_cands = [c for c in res_await["candidates"] if "async_block" in c["function"]]
        self.assertGreaterEqual(len(async_cands), 4)

        by_a = {c["stmt_a"]: c for c in async_cands}
        # Immutable `&Config` and `&Path` params must NOT trigger potential_move_overlap
        self.assertEqual(by_a["let a = load_alpha(config, cwd).await?;"]["verdict"], commute.VERDICT_TRY_JOIN_CANDIDATE)
        self.assertEqual(by_a["let c = fetch_one(cwd).await;"]["verdict"], commute.VERDICT_JOIN_CANDIDATE)
        self.assertEqual(by_a["let e = traced_a(cwd).await;"]["verdict"], commute.VERDICT_NEEDS_EFFECT_REVIEW)
        self.assertEqual(by_a["let g = dep_first(cwd).await;"]["verdict"], commute.VERDICT_HAZARD)

        # --await-only requires BOTH statements to contain `.await`
        mixed_src = """
async fn mixed(cwd: &Path) {
    let a = load_alpha(cwd).await;
    let b = 42;
}
"""
        self.assertEqual(commute.analyze_rust_source(mixed_src, await_only=True)["candidates"], [])

    # 3. cache_audit.py: tree-sitter I/O sinks, #[cfg(test)] skip, trivial filter, no unanalyzed_target_callee
    def test_cache_audit_io_sinks_and_test_exclusion(self) -> None:
        src = r'''
#[cfg(unix)]
#[serde(rename_all = "camelCase")]
fn load_twice(path: &Path) -> usize {
    let x = Some(1);
    let y = Some(1);
    let a = std::fs::read_to_string(path);
    let b = std::fs::read_to_string(path);
    a.len() + b.len() + x.unwrap() + y.unwrap()
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_duplicate_io(path: &Path) {
        let a = std::fs::read_to_string(path);
        let b = std::fs::read_to_string(path);
    }
}
'''
        res = cache_audit.audit_rust_source(src)
        # Only `std::fs::read_to_string(path)` in `load_twice` (not `Some(1)`, not `#[cfg(test)]`)
        self.assertEqual(len(res["candidates"]), 1)
        cand = res["candidates"][0]
        self.assertEqual(cand["function"], "load_twice")
        self.assertEqual(cand["expression"], "std::fs::read_to_string(path)")
        self.assertEqual(cand["occurrence_lines"], [7, 8])
        # Target sink is NOT disqualified by unanalyzed_target_callee
        self.assertEqual(cand["verdict"], cache_audit.VERDICT_NO_LOCAL_HAZARD)
        self.assertEqual(cand["hazards"], [])

        # Including tests surfaces the test function too
        res_with_tests = cache_audit.audit_rust_source(src, include_tests=True)
        self.assertEqual(len(res_with_tests["candidates"]), 2)

    # 4. patch_dp.py & cli.py: minimal UNSAT core + human-mode --explain-required fix
    @unittest.skipUnless(patch_dp._HAS_Z3, "requires optional smt extra (z3-solver)")
    def test_patch_dp_minimal_unsat_core_and_cli_human_explain_required(self) -> None:
        prob_dict = {
            "patches": [
                {"id": "p1", "gain": 10.0, "cost": 1, "risk": 1},
                {"id": "p2", "gain": 12.0, "cost": 1, "risk": 1},
                {"id": "p3", "gain": 5.0, "cost": 1, "risk": 1},
                {"id": "p4", "gain": 5.0, "cost": 1, "risk": 1},
            ],
            "conflicts": [["p1", "p2"], ["p3", "p4"]],
            "synergies": [],
            "max_cost": 10,
            "max_risk": 10,
        }
        prob = patch_dp.problem_from_dict(prob_dict)
        expl = patch_dp.explain_infeasibility_z3(prob, ["p1", "p2"])
        self.assertFalse(expl["feasible"])
        self.assertEqual(expl["required_patches"], ["p1", "p2"])
        self.assertEqual(set(expl["unsat_core"]), {"require:p1", "require:p2", "conflict:p1:p2"})

        with tempfile.TemporaryDirectory() as td:
            pjson = Path(td) / "prob.json"
            pjson.write_text(json.dumps(prob_dict), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["patch-dp", str(pjson), "--explain-required", "p1,p2"])
            self.assertEqual(rc, 0)
            out_txt = buf.getvalue()
            self.assertIn("explain_required(['p1', 'p2'])", out_txt)
            self.assertIn("conflict:p1:p2", out_txt)

    # 5. cone.py: compound cfg(...), implicit workspace members, weak dep?/feat
    def test_cone_compound_cfg_implicit_members_and_weak_features(self) -> None:
        self.assertTrue(cone._target_matches("cfg(any(unix, windows))", "x86_64-unknown-linux-gnu"))
        self.assertTrue(cone._target_matches("cfg(any(unix, windows))", "aarch64-apple-darwin"))
        self.assertTrue(cone._target_matches("cfg(any(unix, windows))", "x86_64-pc-windows-msvc"))
        self.assertFalse(cone._target_matches("cfg(any(unix, windows))", "wasm32-unknown-unknown"))
        self.assertTrue(
            cone._target_matches('cfg(all(unix, not(target_os = "macos")))', "x86_64-unknown-linux-gnu")
        )
        self.assertFalse(
            cone._target_matches('cfg(all(unix, not(target_os = "macos")))', "aarch64-apple-darwin")
        )

        # Weak dependency feature `opt_dep?/feat` must NOT activate optional `opt_dep`
        enabled = cone._default_enabled_optional_deps({"default": ["opt_dep?/serde", "real_dep/json"]})
        self.assertNotIn("opt_dep", enabled)
        self.assertIn("real_dep", enabled)

        # Implicit workspace member from `[workspace.dependencies]` `path = "..."`
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Cargo.toml").write_text(
                '[workspace]\nmembers = ["app"]\n\n'
                '[workspace.dependencies]\n'
                'implicit_lib = { path = "crates/implicit_lib" }\n',
                encoding="utf-8",
            )
            (root / "app" / "src").mkdir(parents=True)
            (root / "app" / "Cargo.toml").write_text(
                '[package]\nname = "app"\nversion = "0.1.0"\n\n'
                '[dependencies]\nimplicit_lib = { workspace = true }\n',
                encoding="utf-8",
            )
            (root / "app" / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            (root / "crates" / "implicit_lib" / "src").mkdir(parents=True)
            (root / "crates" / "implicit_lib" / "Cargo.toml").write_text(
                '[package]\nname = "implicit_lib"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )
            (root / "crates" / "implicit_lib" / "src" / "lib.rs").write_text("pub fn x() {}\n", encoding="utf-8")

            res = cone.map_workspace_cone(root, groups={"app": ("app",)}, force_tomllib=True)
            self.assertEqual(res["total_workspace_crates"], 2)
            self.assertIn("implicit_lib", res["crates"])
            self.assertIn("implicit_lib", res["groups"]["app"]["reachable_crates"])

    # 6. read_rust.py: outer attrs above doc comments, #[cfg] visibility, [T; N] fix, lean JSON
    def test_read_rust_attrs_cfg_array_return_and_lean_json(self) -> None:
        src = (
            "#[cfg(unix)]\n"
            "/// Doc comment between cfg and fn.\n"
            "pub fn digest() -> [u8; 32] {\n"
            "    [0u8; 32]\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "digest.rs"
            fp.write_text(src, encoding="utf-8")

            for fb in (False, True):
                res = read_rust.read_rust_file(fp, force_fallback=fb)
                self.assertEqual(len(res["items"]), 1)
                it = res["items"][0]
                self.assertEqual(it["start_line"], 1)
                self.assertEqual(it["end_line"], 5)
                self.assertEqual(it["cfg_attrs"], ["#[cfg(unix)]"])
                self.assertIn("[u8; 32]", it["signature"])
                self.assertIn("#[cfg(unix)]", read_rust.format_human(res))

            sym = read_rust.read_rust_file(fp, symbol="digest")
            code = sym["symbol_matches"][0]["code"]
            self.assertTrue(code.startswith("L1: #[cfg(unix)]"))
            self.assertNotIn(str(fp), code)

    # 7. fuzzer.py: legacy aliases, relative symlinks, deterministic CA cert & git dates
    def test_fuzzer_aliases_determinism_and_relative_symlinks(self) -> None:
        self.assertEqual(fuzzer.resolve_scenario_name("large_skills_tree"), "large_tree")
        self.assertEqual(fuzzer.resolve_scenario_name("enterprise_proxy_ca"), "proxy_ca_bundle")
        self.assertEqual(fuzzer.resolve_scenario_name("unc_and_symlink_maze"), "symlink_maze")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Relative symlinks via legacy alias
            maze = fuzzer.setup_scenario("unc_and_symlink_maze", root / "maze", params={"depth": 3})
            self.assertEqual(maze["scenario"], "symlink_maze")
            link0 = Path(maze["artifacts"]["maze_root"]) / "level_0" / "back_0"
            self.assertTrue(link0.is_symlink())
            self.assertEqual(os.readlink(link0), "..")

            # Deterministic CA bundle by default via legacy alias
            ca1 = fuzzer.setup_scenario("enterprise_proxy_ca", root / "ca1", params={"cert_count": 2})
            ca2 = fuzzer.setup_scenario("proxy_ca_bundle", root / "ca2", params={"cert_count": 2})
            self.assertEqual(
                Path(ca1["artifacts"]["ca_bundle"]).read_text(encoding="utf-8"),
                Path(ca2["artifacts"]["ca_bundle"]).read_text(encoding="utf-8"),
            )

            # Deterministic git commit hashes
            g1 = fuzzer.setup_scenario("deep_git_worktree", root / "g1", params={"commits": 2})
            g2 = fuzzer.setup_scenario("deep_git_worktree", root / "g2", params={"commits": 2})
            h1 = subprocess.check_output(["git", "-C", g1["artifacts"]["repo"], "rev-parse", "HEAD"], text=True).strip()
            h2 = subprocess.check_output(["git", "-C", g2["artifacts"]["repo"], "rev-parse", "HEAD"], text=True).strip()
            self.assertEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
