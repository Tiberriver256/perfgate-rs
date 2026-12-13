"""Unit tests for perfgate.cone and perfgate.read_rust."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from perfgate import cli, cone, read_rust


class TestConeAndReader(unittest.TestCase):
    def _create_temp_workspace(self, root: Path) -> None:
        (root / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["shared", "cli_app", "server_app", "unused_crate"]\nresolver = "2"\n',
            encoding="utf-8",
        )
        for name, deps, is_bin in (
            ("shared", "", False),
            ("cli_app", 'my_shared = { package = "shared", path = "../shared" }\n', True),
            ("server_app", 'shared = { path = "../shared", optional = true }\n', True),
            ("unused_crate", "", False),
        ):
            cdir = root / name
            (cdir / "src").mkdir(parents=True, exist_ok=True)
            features = '\n[features]\ndefault = ["shared"]\n' if name == "server_app" else ""
            (cdir / "Cargo.toml").write_text(
                f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n{deps}{features}',
                encoding="utf-8",
            )
            if is_bin:
                (cdir / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
            else:
                (cdir / "src" / "lib.rs").write_text("pub fn hello() {}\n", encoding="utf-8")

    def test_cone_via_cargo_metadata_and_summary_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_temp_workspace(root)
            res = cone.map_workspace_cone(
                root,
                groups={"cli": ("cli_app",), "server": ("server_app",)},
                summary_only=True,
            )
            self.assertEqual(res["schema_version"], "1.0")
            self.assertEqual(res["resolver"], "cargo_metadata")
            self.assertEqual(res["shared_crates"], ["shared"])
            self.assertNotIn("crates", res)

    def test_cone_tomllib_fallback_reports_resolver_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_temp_workspace(root)
            res = cone.map_workspace_cone(
                root,
                groups={"cli": ("cli_app",), "server": ("server_app",)},
                force_tomllib=True,
            )
            self.assertEqual(res["resolver"], "tomllib_fallback")
            self.assertEqual(res["shared_crates"], ["shared"])
            self.assertIn("crates", res)

    def test_read_rust_compact_symbol_json_and_exit_1_on_missing_symbol(self) -> None:
        src = (
            "pub struct Engine {\n"
            "    pub threads: usize,\n"
            "}\n\n"
            "impl Engine {\n"
            "    pub async fn start(&self) -> usize {\n"
            "        self.threads\n"
            "    }\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "engine.rs"
            fp.write_text(src, encoding="utf-8")

            res_ts = read_rust.read_rust_file(fp, symbol="start")
            self.assertEqual(res_ts["schema_version"], "1.0")
            self.assertNotIn("items", res_ts)
            self.assertEqual(len(res_ts["symbol_matches"]), 1)
            self.assertEqual(res_ts["symbol_matches"][0]["item"]["start_line"], 6)
            self.assertIn("L6:", read_rust.format_human(res_ts))
            self.assertIn("L6:     pub async fn start", res_ts["symbol_matches"][0]["code"])
            self.assertNotIn(str(fp), res_ts["symbol_matches"][0]["code"])

            res_with_skel = read_rust.read_rust_file(fp, symbol="start", include_skeleton=True)
            self.assertIn("items", res_with_skel)

            # Missing symbol returns exit code 1 from CLI
            rc = cli.main(["read-rust", str(fp), "--symbol", "does_not_exist", "--json"])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
