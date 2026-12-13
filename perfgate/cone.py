"""Shared Cargo workspace crate cone mapper.

Uses `cargo metadata --format-version 1 --no-deps` as the primary resolver
(accurately handling workspace inheritance, renamed dependencies, target-specific
dependencies, and optional feature dependencies), falling back to `tomllib`
only if `cargo` is unavailable. Explicitly reports `"resolver": "cargo_metadata"`
or `"tomllib_fallback"`.

Zero repository-specific hardcoding: crate groups come from CLI flags
(`--group name=crate1,crate2`) or `perfgate.toml` / `--preset`.
"""

from __future__ import annotations

from collections import deque
import fnmatch
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from typing import Any

from perfgate import __version__
from perfgate.config import PerfGateConfig, load_config

SCHEMA_VERSION = "1.0"


def _default_enabled_optional_deps(features: dict[str, list[str]] | None) -> set[str]:
    """Return dependency names transitively activated by the `default` feature."""
    if not features or "default" not in features:
        return set()
    enabled: set[str] = set()
    seen_feats: set[str] = set()
    queue: deque[str] = deque(["default"])
    while queue:
        feat = queue.popleft()
        if feat in seen_feats:
            continue
        seen_feats.add(feat)
        for item in features.get(feat, []) or []:
            s = str(item)
            if s.startswith("dep:"):
                enabled.add(s[4:])
            elif "/" in s:
                dep_part = s.split("/", 1)[0].rstrip("?")
                enabled.add(dep_part)
            else:
                enabled.add(s)
                if s in features and s not in seen_feats:
                    queue.append(s)
    return enabled


def _target_matches(dep_target: str | None, requested_target: str | None) -> bool:
    """Return True if a dependency's `target` cfg matches `requested_target`."""
    if not dep_target:
        return True
    if not requested_target:
        return False
    dt = dep_target.strip()
    rt = requested_target.strip().lower()
    if dt.lower() == rt:
        return True
    is_win = "windows" in rt
    is_linux = "linux" in rt
    is_mac = "darwin" in rt or "macos" in rt or "apple" in rt
    is_unix = is_linux or is_mac or "bsd" in rt or "unix" in rt
    if re.search(r'\bnot\s*\(\s*(?:windows|target_os\s*=\s*"windows")\s*\)', dt):
        return not is_win
    if re.search(r'\bnot\s*\(\s*(?:unix|target_family\s*=\s*"unix")\s*\)', dt):
        return not is_unix
    if re.search(r'(?:\bwindows\b|target_os\s*=\s*"windows")', dt):
        return is_win
    if re.search(r'(?:\bunix\b|target_family\s*=\s*"unix")', dt):
        return is_unix
    if re.search(r'target_os\s*=\s*"linux"', dt):
        return is_linux
    if re.search(r'target_os\s*=\s*"macos"', dt):
        return is_mac
    return rt in dt.lower()


def _detect_installed_rustup_env() -> dict[str, str] | None:
    """Return env overrides (RUSTUP_HOME / RUSTUP_TOOLCHAIN) for an installed toolchain."""
    base_env = dict(os.environ)

    def _first_tc(env: dict[str, str]) -> str | None:
        proc = subprocess.run(
            ["rustup", "toolchain", "list"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            tok = line.strip().split()[0] if line.strip() else ""
            if tok and tok != "no":
                return tok
        return None

    tc = _first_tc(base_env)
    if tc:
        base_env["RUSTUP_TOOLCHAIN"] = tc
        return base_env

    # Standard container layout: <prefix>/cargo/bin/rustup alongside <prefix>/rustup/toolchains
    if not base_env.get("RUSTUP_HOME"):
        rustup_bin = shutil.which("rustup")
        if rustup_bin:
            candidate_home = Path(rustup_bin).resolve().parent.parent.parent / "rustup"
            if (candidate_home / "toolchains").is_dir():
                alt_env = dict(base_env)
                alt_env["RUSTUP_HOME"] = str(candidate_home)
                tc2 = _first_tc(alt_env)
                if tc2:
                    alt_env["RUSTUP_TOOLCHAIN"] = tc2
                    return alt_env
    return None


def _resolve_via_cargo_metadata(repo_root: Path) -> dict[str, Any]:
    manifest = repo_root / "Cargo.toml"
    if not manifest.is_file():
        raise FileNotFoundError(f"Cargo.toml not found at {manifest}")
    cmd = [
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--no-deps",
        "--manifest-path",
        str(manifest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and (
        "rustup could not choose a version" in proc.stderr
        or "no default is configured" in proc.stderr
    ):
        alt_env = _detect_installed_rustup_env()
        if alt_env is not None:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=alt_env)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"cargo metadata exited {proc.returncode}")

    meta = json.loads(proc.stdout)
    packages_raw = meta.get("packages", [])
    ws_member_ids = set(meta.get("workspace_members", []))

    ws_packages: dict[str, dict[str, Any]] = {}
    for pkg in packages_raw:
        if ws_member_ids and pkg.get("id") not in ws_member_ids:
            continue
        name = pkg["name"]
        targets = pkg.get("targets", [])
        kinds = sorted({k for t in targets for k in t.get("kind", [])})
        features_map = pkg.get("features") or {}
        ws_packages[name] = {
            "name": name,
            "version": pkg.get("version", ""),
            "manifest_path": pkg.get("manifest_path", ""),
            "kinds": kinds,
            "features": sorted(features_map.keys()),
            "default_enabled": _default_enabled_optional_deps(features_map),
            "raw_deps": pkg.get("dependencies", []),
        }

    ws_names = set(ws_packages.keys())
    crates: dict[str, dict[str, Any]] = {}
    for name, info in sorted(ws_packages.items()):
        normal_deps: list[dict[str, Any]] = []
        dev_deps: list[dict[str, Any]] = []
        build_deps: list[dict[str, Any]] = []
        default_enabled = info["default_enabled"]
        for dep in info["raw_deps"]:
            dep_name = dep.get("name", "")
            if dep_name not in ws_names:
                continue
            rename = dep.get("rename")
            alias_key = rename or dep_name
            is_opt = bool(dep.get("optional", False))
            entry = {
                "crate": dep_name,
                "rename": rename,
                "optional": is_opt,
                "enabled_by_default": (not is_opt) or (alias_key in default_enabled) or (dep_name in default_enabled),
                "target": dep.get("target"),
            }
            kind = dep.get("kind")
            if kind is None:
                normal_deps.append(entry)
            elif kind == "dev":
                dev_deps.append(entry)
            elif kind == "build":
                build_deps.append(entry)

        crates[name] = {
            "name": name,
            "version": info["version"],
            "manifest_path": info["manifest_path"],
            "kinds": info["kinds"],
            "features": info["features"],
            "dependencies": normal_deps,
            "build_dependencies": build_deps,
            "dev_dependencies": dev_deps,
        }

    return {
        "resolver": "cargo_metadata",
        "workspace_root": meta.get("workspace_root", str(repo_root)),
        "crates": crates,
    }


def _resolve_via_tomllib(repo_root: Path) -> dict[str, Any]:
    root_manifest = repo_root / "Cargo.toml"
    if not root_manifest.is_file():
        raise FileNotFoundError(f"Cargo.toml not found at {root_manifest}")

    with root_manifest.open("rb") as fh:
        root_data = tomllib.load(fh)

    ws_section = root_data.get("workspace", {}) or {}
    ws_members = ws_section.get("members", []) or []
    ws_exclude = [str(e).strip("/") for e in (ws_section.get("exclude", []) or [])]

    def _is_excluded(rel_dir: str) -> bool:
        norm = rel_dir.replace("\\", "/").strip("/")
        for ex in ws_exclude:
            if norm == ex or norm.startswith(ex + "/") or fnmatch.fnmatch(norm, ex):
                return True
        return False

    member_manifests: list[Path] = []
    seen_manifests: set[Path] = set()
    if ws_members:
        for pat in ws_members:
            if "*" in pat or "?" in pat:
                for p in sorted(repo_root.glob(pat)):
                    if not p.is_dir():
                        continue
                    rel = str(p.relative_to(repo_root))
                    if _is_excluded(rel):
                        continue
                    m = (p / "Cargo.toml").resolve()
                    if m.is_file() and m not in seen_manifests:
                        seen_manifests.add(m)
                        member_manifests.append(m)
            else:
                if _is_excluded(pat):
                    continue
                m = (repo_root / pat / "Cargo.toml").resolve()
                if m.is_file() and m not in seen_manifests:
                    seen_manifests.add(m)
                    member_manifests.append(m)
    if "package" in root_data and root_manifest.resolve() not in seen_manifests:
        member_manifests.insert(0, root_manifest.resolve())

    parsed: dict[str, dict[str, Any]] = {}
    for mf in member_manifests:
        with mf.open("rb") as fh:
            d = tomllib.load(fh)
        pkg = d.get("package")
        if not pkg or "name" not in pkg:
            continue
        name = str(pkg["name"])
        kinds: list[str] = []
        if (mf.parent / "src" / "main.rs").is_file() or d.get("bin"):
            kinds.append("bin")
        if (mf.parent / "src" / "lib.rs").is_file() or d.get("lib"):
            kinds.append("lib")
        features_map = d.get("features") or {}
        parsed[name] = {
            "name": name,
            "version": str(pkg.get("version", "")),
            "manifest_path": str(mf.resolve()),
            "kinds": kinds or ["lib"],
            "features": sorted(features_map.keys()),
            "default_enabled": _default_enabled_optional_deps(features_map),
            "raw_deps": d.get("dependencies") or {},
            "raw_build_deps": d.get("build-dependencies") or {},
            "raw_dev_deps": d.get("dev-dependencies") or {},
            "raw_target": d.get("target") or {},
        }

    ws_names = set(parsed.keys())

    def _extract_dep_list(
        raw: dict[str, Any],
        default_enabled: set[str],
        target_spec: str | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for alias, spec in raw.items():
            pkg_name = alias
            rename = None
            optional = False
            if isinstance(spec, dict):
                if "package" in spec:
                    pkg_name = str(spec["package"])
                    rename = alias
                optional = bool(spec.get("optional", False))
            if pkg_name in ws_names:
                out.append(
                    {
                        "crate": pkg_name,
                        "rename": rename,
                        "optional": optional,
                        "enabled_by_default": (not optional) or (alias in default_enabled) or (pkg_name in default_enabled),
                        "target": target_spec,
                    }
                )
        return out

    crates: dict[str, dict[str, Any]] = {}
    for name, info in sorted(parsed.items()):
        de = info["default_enabled"]
        normal = _extract_dep_list(info["raw_deps"], de, None)
        build = _extract_dep_list(info["raw_build_deps"], de, None)
        dev = _extract_dep_list(info["raw_dev_deps"], de, None)
        for target_cfg, t_tbl in (info["raw_target"] or {}).items():
            if not isinstance(t_tbl, dict):
                continue
            normal.extend(_extract_dep_list(t_tbl.get("dependencies") or {}, de, str(target_cfg)))
            build.extend(_extract_dep_list(t_tbl.get("build-dependencies") or {}, de, str(target_cfg)))
            dev.extend(_extract_dep_list(t_tbl.get("dev-dependencies") or {}, de, str(target_cfg)))

        crates[name] = {
            "name": name,
            "version": info["version"],
            "manifest_path": info["manifest_path"],
            "kinds": info["kinds"],
            "features": info["features"],
            "dependencies": normal,
            "build_dependencies": build,
            "dev_dependencies": dev,
        }

    return {
        "resolver": "tomllib_fallback",
        "workspace_root": str(repo_root.resolve()),
        "crates": crates,
    }


def _match_root_crates(roots: tuple[str, ...], crates: dict[str, dict[str, Any]]) -> list[str]:
    matched: list[str] = []
    sorted_names = sorted(crates.keys())
    for root in roots:
        if root in crates:
            matched.append(root)
            continue
        for cname in sorted_names:
            mp = Path(crates[cname]["manifest_path"])
            if mp.parent.name == root or cname.endswith(f"-{root}"):
                matched.append(cname)
                break
    return sorted(set(matched))


def _reachable_cone(
    start_crates: list[str],
    crates: dict[str, dict[str, Any]],
    *,
    include_build: bool = False,
    include_optional: bool = False,
    target: str | None = None,
) -> list[str]:
    visited: set[str] = set()
    q: deque[str] = deque(c for c in start_crates if c in crates)
    while q:
        cur = q.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        info = crates[cur]
        deps = list(info["dependencies"])
        if include_build:
            deps.extend(info["build_dependencies"])
        for dep in deps:
            if dep.get("optional") and not include_optional and not dep.get("enabled_by_default", False):
                continue
            if not _target_matches(dep.get("target"), target):
                continue
            nxt = dep["crate"]
            if nxt in crates and nxt not in visited:
                q.append(nxt)
    return sorted(visited)


def map_workspace_cone(
    repo_root: str | Path,
    groups: dict[str, tuple[str, ...]] | None = None,
    config: PerfGateConfig | None = None,
    force_tomllib: bool = False,
    include_build_deps: bool = False,
    include_optional: bool = False,
    target: str | None = None,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Compute workspace crate dependency cones and their exact intersection."""
    root = Path(repo_root).resolve()
    cfg = config if config is not None else load_config(repo_root=root)

    if force_tomllib:
        ws = _resolve_via_tomllib(root)
    else:
        try:
            ws = _resolve_via_cargo_metadata(root)
        except Exception:
            ws = _resolve_via_tomllib(root)

    crates: dict[str, dict[str, Any]] = ws["crates"]
    effective_groups = groups if groups else cfg.cone.groups

    if not effective_groups:
        bin_crates = sorted(c for c, info in crates.items() if "bin" in info["kinds"])
        if bin_crates:
            effective_groups = {c: (c,) for c in bin_crates}
        else:
            effective_groups = {"workspace": tuple(sorted(crates.keys()))}

    group_cones: dict[str, dict[str, Any]] = {}
    cone_sets: list[set[str]] = []
    for gname, raw_roots in effective_groups.items():
        resolved_roots = _match_root_crates(raw_roots, crates)
        reachable = _reachable_cone(
            resolved_roots,
            crates,
            include_build=include_build_deps,
            include_optional=include_optional,
            target=target,
        )
        group_cones[gname] = {
            "requested_roots": list(raw_roots),
            "resolved_roots": resolved_roots,
            "reachable_crates": reachable,
            "count": len(reachable),
        }
        cone_sets.append(set(reachable))

    if cone_sets:
        shared = sorted(set.intersection(*cone_sets))
        union_all = set.union(*cone_sets)
    else:
        shared = []
        union_all = set()

    exclusive: dict[str, list[str]] = {}
    for gname, ginfo in group_cones.items():
        others = set()
        for other_name, other_info in group_cones.items():
            if other_name != gname:
                others.update(other_info["reachable_crates"])
        exclusive[gname] = sorted(set(ginfo["reachable_crates"]) - others)

    unreachable = sorted(set(crates.keys()) - union_all)

    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "perfgate-cone",
        "version": __version__,
        "resolver": ws["resolver"],
        "workspace_root": ws["workspace_root"],
        "config_source": cfg.source_path,
        "include_optional": include_optional,
        "target": target,
        "total_workspace_crates": len(crates),
        "groups": group_cones,
        "shared_crates": shared,
        "exclusive_crates": exclusive,
        "unreachable_crates": unreachable,
    }
    if not summary_only:
        out["crates"] = crates
    return out


def format_human(result: dict[str, Any]) -> str:
    lines = [
        f"perfgate cone ({result['resolver']}): {result['total_workspace_crates']} workspace crate(s)"
    ]
    for gname, ginfo in result["groups"].items():
        lines.append(
            f"  group `{gname}`: roots={ginfo['resolved_roots']} -> {ginfo['count']} reachable crate(s)"
        )
    lines.append(f"  shared_crates ({len(result['shared_crates'])}): {result['shared_crates']}")
    if result["unreachable_crates"]:
        lines.append(
            f"  unreachable_crates ({len(result['unreachable_crates'])}): {result['unreachable_crates']}"
        )
    return "\n".join(lines)
