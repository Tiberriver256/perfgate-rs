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
import shutil
import subprocess
import tomllib
from typing import Any

from perfgate import __version__
from perfgate.cfg_smt import (
    APPLE_TARGET_OS,
    CfgAll,
    CfgAny,
    CfgAtom,
    CfgFalse,
    CfgKeyValue,
    CfgNode,
    CfgNot,
    CfgTrue,
    KNOWN_TARGET_OS,
    UNIX_TARGET_OS,
    parse_cfg_expr,
)
from perfgate.config import PerfGateConfig, load_config

SCHEMA_VERSION = "1.0"


def _default_enabled_optional_deps(features: dict[str, list[str]] | None) -> set[str]:
    """Return dependency names transitively activated by the `default` feature.

    Weak dependency features (`dep?/feat`) do NOT activate optional `dep`.
    """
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
            elif "?/" in s:
                # Weak dependency feature (`dep?/feat`) never activates optional `dep`.
                continue
            elif "/" in s:
                dep_part = s.split("/", 1)[0]
                enabled.add(dep_part)
            else:
                enabled.add(s)
                if s in features and s not in seen_feats:
                    queue.append(s)
    return enabled


def _target_triple_props(triple: str) -> dict[str, Any]:
    """Derive Rust `cfg(...)` target properties from a target triple string."""
    rt = triple.strip().lower()
    parts = [p for p in rt.split("-") if p]

    # Architecture
    raw_arch = parts[0] if parts else ""
    if raw_arch in ("i386", "i586", "i686"):
        target_arch = "x86"
    elif raw_arch == "arm64":
        target_arch = "aarch64"
    else:
        target_arch = raw_arch

    # OS
    target_os = ""
    if "windows" in rt:
        target_os = "windows"
    elif "darwin" in rt or "macos" in rt:
        target_os = "macos"
    elif "tvos" in rt:
        target_os = "tvos"
    elif "watchos" in rt:
        target_os = "watchos"
    elif "visionos" in rt:
        target_os = "visionos"
    elif "ios" in parts:
        target_os = "ios"
    elif "android" in rt:
        target_os = "android"
    elif "linux" in rt:
        target_os = "linux"
    else:
        for known_os in KNOWN_TARGET_OS:
            if known_os in parts:
                target_os = known_os
                break

    # Family
    families: set[str] = set()
    if target_os == "windows":
        families.add("windows")
    elif target_os in UNIX_TARGET_OS or "unix" in parts:
        families.add("unix")
    if "wasm" in rt:
        families.add("wasm")

    # Vendor
    if target_os in APPLE_TARGET_OS or "apple" in parts or "darwin" in rt:
        target_vendor = "apple"
    elif "pc" in parts:
        target_vendor = "pc"
    elif "sun" in parts:
        target_vendor = "sun"
    elif "uwp" in parts:
        target_vendor = "uwp"
    elif "fortanix" in parts:
        target_vendor = "fortanix"
    else:
        target_vendor = "unknown"

    # Env
    if "msvc" in parts:
        target_env = "msvc"
    elif "musl" in parts or "musleabi" in rt or "musleabihf" in rt:
        target_env = "musl"
    elif "gnu" in parts or "gnueabi" in rt or "gnueabihf" in rt or "gnuabi64" in rt:
        target_env = "gnu"
    elif "sgx" in parts:
        target_env = "sgx"
    elif "uclibc" in parts:
        target_env = "uclibc"
    elif "ohos" in parts:
        target_env = "ohos"
    elif "newlib" in parts:
        target_env = "newlib"
    else:
        target_env = ""

    return {
        "triple": rt,
        "target_os": target_os,
        "target_family": families,
        "target_arch": target_arch,
        "target_vendor": target_vendor,
        "target_env": target_env,
        "unix": "unix" in families,
        "windows": "windows" in families,
    }


def _eval_cfg_node(node: CfgNode, props: dict[str, Any]) -> bool:
    if isinstance(node, CfgTrue):
        return True
    if isinstance(node, CfgFalse):
        return False
    if isinstance(node, CfgNot):
        return not _eval_cfg_node(node.child, props)
    if isinstance(node, CfgAll):
        return all(_eval_cfg_node(c, props) for c in node.children)
    if isinstance(node, CfgAny):
        return any(_eval_cfg_node(c, props) for c in node.children)
    if isinstance(node, CfgAtom):
        if node.name == "unix":
            return bool(props["unix"])
        if node.name == "windows":
            return bool(props["windows"])
        return False
    if isinstance(node, CfgKeyValue):
        if node.key == "target_os":
            return node.value == props["target_os"]
        if node.key == "target_family":
            return node.value in props["target_family"]
        if node.key == "target_arch":
            return node.value == props["target_arch"]
        if node.key == "target_vendor":
            return node.value == props["target_vendor"]
        if node.key == "target_env":
            return node.value == props["target_env"]
        return False
    return False


def _target_matches(dep_target: str | None, requested_target: str | None) -> bool:
    """Return True if a dependency's `target` cfg or triple matches `requested_target`."""
    if not dep_target:
        return True
    if not requested_target:
        return False
    dt = dep_target.strip()
    rt = requested_target.strip().lower()
    if dt.lower() == rt:
        return True
    if dt.startswith("cfg(") and dt.endswith(")"):
        inner = dt[4:-1].strip()
        ast = parse_cfg_expr(inner)
        props = _target_triple_props(rt)
        return _eval_cfg_node(ast, props)
    return False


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
    ws_deps = ws_section.get("dependencies") or {}

    def _is_excluded(rel_dir: str) -> bool:
        norm = rel_dir.replace("\\", "/").strip("/")
        for ex in ws_exclude:
            if norm == ex or norm.startswith(ex + "/") or fnmatch.fnmatch(norm, ex):
                return True
        return False

    member_manifests: list[Path] = []
    seen_manifests: set[Path] = set()
    resolved_root = repo_root.resolve()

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

    # Discover implicit workspace members from `[workspace.dependencies]` `path = "..."` entries
    if isinstance(ws_deps, dict):
        for spec in ws_deps.values():
            if not isinstance(spec, dict):
                continue
            rel_path = spec.get("path")
            if not isinstance(rel_path, str) or not rel_path.strip():
                continue
            m = (repo_root / rel_path.strip() / "Cargo.toml").resolve()
            if not m.is_file() or m in seen_manifests:
                continue
            try:
                rel_dir = str(m.parent.relative_to(resolved_root))
            except ValueError:
                rel_dir = rel_path.strip()
            if _is_excluded(rel_dir):
                continue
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
                elif spec.get("workspace") and isinstance(ws_deps, dict):
                    ws_spec = ws_deps.get(alias)
                    if isinstance(ws_spec, dict) and "package" in ws_spec:
                        pkg_name = str(ws_spec["package"])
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
        "workspace_root": str(resolved_root),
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
