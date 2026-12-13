"""Configuration loader for repo-local `perfgate.toml` and layered `--preset` files.

Core modules contain zero repository-specific hardcoding; any project-specific
crate groups, disallowed startup spawns, or protected security guards are loaded
from TOML configuration. Built-in presets are resolved via `importlib.resources`
so `--preset <name>` works cleanly from installed wheels and `uvx`.

Unknown TOML keys are rejected with `ValueError` so typos fail fast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
import tomllib
from typing import Any


DEFAULT_IGNORE_GLOBS: tuple[str, ...] = (
    "target/**",
    "**/target/**",
    ".git/**",
    "**/.git/**",
    "vendor/**",
    "**/vendor/**",
)

_ALLOWED_TOP_KEYS: frozenset[str] = frozenset({"project", "hygiene", "cone", "fuzzer"})
_ALLOWED_PROJECT_KEYS: frozenset[str] = frozenset({"name"})
_ALLOWED_HYGIENE_KEYS: frozenset[str] = frozenset(
    {
        "disallowed_startup_spawns",
        "protected_security_guards",
        "startup_path_globs",
        "ignore_globs",
        "allow_in_cfg_test",
    }
)
_ALLOWED_CONE_KEYS: frozenset[str] = frozenset({"groups"})
_ALLOWED_FUZZER_KEYS: frozenset[str] = frozenset({"default_cmd", "scenarios"})


@dataclass(frozen=True)
class HygieneConfig:
    disallowed_startup_spawns: tuple[str, ...] = ()
    protected_security_guards: tuple[str, ...] = ()
    startup_path_globs: tuple[str, ...] = ()
    ignore_globs: tuple[str, ...] = DEFAULT_IGNORE_GLOBS
    allow_in_cfg_test: bool = True


@dataclass(frozen=True)
class ConeConfig:
    groups: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class FuzzerConfig:
    default_cmd: tuple[str, ...] = ()
    scenarios: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class PerfGateConfig:
    source_path: str | None = None
    project_name: str = ""
    hygiene: HygieneConfig = field(default_factory=HygieneConfig)
    cone: ConeConfig = field(default_factory=ConeConfig)
    fuzzer: FuzzerConfig = field(default_factory=FuzzerConfig)


def _as_str_tuple(value: Any, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(str(v) for v in value)
    return default


def _validate_keys(section: str, data: dict[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown config key(s) in [{section}]: {', '.join(unknown)}. "
            f"Allowed: {', '.join(sorted(allowed))}"
        )


def _validate_toml_dict(data: dict[str, Any]) -> None:
    _validate_keys("root", data, _ALLOWED_TOP_KEYS)
    if "project" in data:
        if not isinstance(data["project"], dict):
            raise ValueError("[project] must be a TOML table")
        _validate_keys("project", data["project"], _ALLOWED_PROJECT_KEYS)
    if "hygiene" in data:
        if not isinstance(data["hygiene"], dict):
            raise ValueError("[hygiene] must be a TOML table")
        _validate_keys("hygiene", data["hygiene"], _ALLOWED_HYGIENE_KEYS)
    if "cone" in data:
        if not isinstance(data["cone"], dict):
            raise ValueError("[cone] must be a TOML table")
        _validate_keys("cone", data["cone"], _ALLOWED_CONE_KEYS)
        if "groups" in data["cone"] and not isinstance(data["cone"]["groups"], dict):
            raise ValueError("[cone.groups] must be a TOML table")
    if "fuzzer" in data:
        if not isinstance(data["fuzzer"], dict):
            raise ValueError("[fuzzer] must be a TOML table")
        _validate_keys("fuzzer", data["fuzzer"], _ALLOWED_FUZZER_KEYS)
        if "scenarios" in data["fuzzer"] and not isinstance(data["fuzzer"]["scenarios"], dict):
            raise ValueError("[fuzzer.scenarios] must be a TOML table")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _parse_config_dict(data: dict[str, Any], source_path: str | None) -> PerfGateConfig:
    _validate_toml_dict(data)

    project_name = str(data.get("project", {}).get("name", ""))

    h_raw = data.get("hygiene", {}) or {}
    custom_ignores = _as_str_tuple(h_raw.get("ignore_globs"))
    merged_ignores = tuple(dict.fromkeys(DEFAULT_IGNORE_GLOBS + custom_ignores))
    hygiene = HygieneConfig(
        disallowed_startup_spawns=_as_str_tuple(h_raw.get("disallowed_startup_spawns")),
        protected_security_guards=_as_str_tuple(h_raw.get("protected_security_guards")),
        startup_path_globs=_as_str_tuple(h_raw.get("startup_path_globs")),
        ignore_globs=merged_ignores,
        allow_in_cfg_test=bool(h_raw.get("allow_in_cfg_test", True)),
    )

    c_raw = data.get("cone", {}) or {}
    raw_groups = c_raw.get("groups", {}) or {}
    groups: dict[str, tuple[str, ...]] = {
        str(k): _as_str_tuple(v) for k, v in raw_groups.items()
    }
    cone = ConeConfig(groups=groups)

    f_raw = data.get("fuzzer", {}) or {}
    raw_scenarios = f_raw.get("scenarios", {}) or {}
    scenarios = {
        str(k): dict(v) for k, v in raw_scenarios.items() if isinstance(v, dict)
    }
    fuzzer = FuzzerConfig(
        default_cmd=_as_str_tuple(f_raw.get("default_cmd")),
        scenarios=scenarios,
    )

    return PerfGateConfig(
        source_path=source_path,
        project_name=project_name,
        hygiene=hygiene,
        cone=cone,
        fuzzer=fuzzer,
    )


def _load_preset_toml(preset: str) -> tuple[dict[str, Any], str]:
    """Resolve and load a `--preset` from filesystem path or bundled package data."""
    candidate = Path(preset)
    if candidate.is_file():
        resolved = candidate.resolve()
        with resolved.open("rb") as fh:
            return tomllib.load(fh), str(resolved)

    # Check bundled package data via importlib.resources (works from wheels / uvx)
    stem = Path(preset).name
    names_to_try = [stem] if stem.endswith(".toml") else [f"{stem}.toml", stem]
    try:
        preset_pkg = resources.files("perfgate.presets")
        for fname in names_to_try:
            res = preset_pkg.joinpath(fname)
            if res.is_file():
                raw_bytes = res.read_bytes()
                return tomllib.loads(raw_bytes.decode("utf-8")), f"package:perfgate.presets/{fname}"
    except Exception:
        pass

    # Fallback: source-tree top-level `presets/` directory
    pkg_root = Path(__file__).resolve().parent.parent
    for rel in (Path(preset), Path("presets") / preset, Path("presets") / f"{preset}.toml"):
        p = pkg_root / rel
        if p.is_file():
            resolved = p.resolve()
            with resolved.open("rb") as fh:
                return tomllib.load(fh), str(resolved)

    raise FileNotFoundError(f"Preset config not found: {preset}")


def load_config(
    repo_root: str | Path | None = None,
    config_path: str | Path | None = None,
    preset: str | None = None,
) -> PerfGateConfig:
    """Load `PerfGateConfig`, layering `--preset` (base) with `--config` / repo `perfgate.toml`."""
    merged_data: dict[str, Any] = {}
    sources: list[str] = []

    if preset is not None:
        preset_data, preset_src = _load_preset_toml(preset)
        _validate_toml_dict(preset_data)
        merged_data = _deep_merge(merged_data, preset_data)
        sources.append(preset_src)

    override_path: Path | None = None
    if config_path is not None:
        override_path = Path(config_path).resolve()
        if not override_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
    elif repo_root is not None:
        local = Path(repo_root).resolve() / "perfgate.toml"
        if local.is_file():
            override_path = local

    if override_path is not None:
        with override_path.open("rb") as fh:
            override_data = tomllib.load(fh)
        _validate_toml_dict(override_data)
        merged_data = _deep_merge(merged_data, override_data)
        sources.append(str(override_path))

    if not sources:
        return PerfGateConfig()

    return _parse_config_dict(merged_data, " + ".join(sources))
