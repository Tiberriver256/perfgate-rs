"""Declarative TOML-driven adversarial startup environment fuzzer.

Supported scenarios:
  - `large_tree` (alias: `large_skills_tree`): Deep/wide directory tree with realistic config/source files
  - `deep_git_worktree`: Git repository with nested worktrees and deterministic commits/files
  - `proxy_ca_bundle` (alias: `enterprise_proxy_ca`): Valid self-signed X.509 PEM CA bundle + `SSL_CERT_FILE` env var
  - `contended_sqlite_wal`: SQLite database in WAL mode with a PERSISTENT
    background lock-holder process (`perfgate fuzz hold-wal-lock <db> --pidfile <path>`)
    that holds `BEGIN IMMEDIATE` throughout the benchmark and cleans up cleanly
    on SIGTERM/SIGINT
  - `symlink_maze` (alias: `unc_and_symlink_maze`): Nested relative symlinks (including safe cycles) to stress path resolution

Key guarantees:
  1. Persistent WAL lock-holder stays alive during benchmark execution and
     supports configurable SQLite DB path and environment variable names.
  2. Parameterized `--cmd` (or `fuzzer.default_cmd` from config); never
     hardcodes fake `--version`/`--help` flags.
  3. Honest cache labeling: `"warm"` vs `"fresh_copy_per_run"` vs
     `"os_cache_dropped"` (ONLY when dropping OS page caches actually succeeds
     before each run, or fresh copies are actually materialized per run).
  4. Direct composition with `epem` (honoring `--runs`, persisting trace/report
     artifacts, cleaning up auto-created temp dirs, and invoking
     `epem analyze --baseline --fail-on-regression`) and `hyperfine`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

from perfgate import __version__
from perfgate.config import PerfGateConfig, load_config

SCHEMA_VERSION = "1.0"

ALL_SCENARIOS: tuple[str, ...] = (
    "large_tree",
    "deep_git_worktree",
    "proxy_ca_bundle",
    "contended_sqlite_wal",
    "symlink_maze",
)

SCENARIO_ALIASES: dict[str, str] = {
    "large_skills_tree": "large_tree",
    "enterprise_proxy_ca": "proxy_ca_bundle",
    "unc_and_symlink_maze": "symlink_maze",
}

VALID_SCENARIO_CHOICES: tuple[str, ...] = ALL_SCENARIOS + tuple(SCENARIO_ALIASES.keys())


def resolve_scenario_name(scenario: str) -> str:
    """Resolve a canonical scenario name or legacy alias."""
    canonical = SCENARIO_ALIASES.get(scenario, scenario)
    if canonical not in ALL_SCENARIOS:
        raise ValueError(
            f"Unknown scenario `{scenario}`. Valid: {', '.join(ALL_SCENARIOS)} "
            f"(aliases: {', '.join(sorted(SCENARIO_ALIASES.keys()))})"
        )
    return canonical


# Genuine, valid DER-encoded self-signed X.509 CA certificate (CN=perfgate-fuzz-ca.invalid),
# parseable by OpenSSL and rustls-pemfile/webpki. Used by default for deterministic fixtures.
_FALLBACK_VALID_X509_PEM = (
    "-----BEGIN CERTIFICATE-----\n"
    "MIIDJzCCAg+gAwIBAgIUaly8AK8cZ1zDqCoD1SpYqzDSsjUwDQYJKoZIhvcNAQEL\n"
    "BQAwIzEhMB8GA1UEAwwYcGVyZmdhdGUtZnV6ei1jYS5pbnZhbGlkMB4XDTI2MTIx\n"
    "MzE3MzQ1NFoXDTM2MTIxMDE3MzQ1NFowIzEhMB8GA1UEAwwYcGVyZmdhdGUtZnV6\n"
    "ei1jYS5pbnZhbGlkMIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAtIu2\n"
    "+rIJtnmxJ1lN9chDTXFgf4yLDIwMa52f7j76i5apiJEYp8khX9L+bVdqMJeaDo+f\n"
    "CDjcDqErMFq5DQGZGq+g9uqHKbS/kPldtmjeIuZljREC49qRJULL42rEBZkWy5tf\n"
    "hk89OSaTPI/uM6Oo4j2JIu+P1Yd+0Y+nPPlbDFweRHOD7AGDAWkarCIK3Y64uPXN\n"
    "hrDmtcK8BohAZLU35rdwbjmL3a3yfwbS6/9zLbet3KB1EmUWmzdU8WL6L7a2gX8W\n"
    "sRVgayuobYo2/VeI8fpUyD9Eo0tUiDP8J7zpIkzX9gLgu2yh40P4oziFiMo8KF+C\n"
    "g9ZVZkn6tXu1tTBoBwIDAQABo1MwUTAdBgNVHQ4EFgQU724j4I6T2W94oVHrwbZs\n"
    "utbuhGYwHwYDVR0jBBgwFoAU724j4I6T2W94oVHrwbZsutbuhGYwDwYDVR0TAQH/\n"
    "BAUwAwEB/zANBgkqhkiG9w0BAQsFAAOCAQEAeZl/jir0L2vfTXa05A7TeXvd4L53\n"
    "K5Waxthaj0BiYQXETDemPXY0lR1G45RcwhTxbAasUs/rs8J5lCqbK6prvdP88EQG\n"
    "jTETVNchxQ0o2HNXRn+yEy//WwX3nIYmjhK2Ri9bGdZOyCXsHrXwNZVDXnDbPjdC\n"
    "zxu18gEbstashL/KbI0XcMQuQZsWckjtYALwH8lQH0ZbX+EtBcXW/ky/ic64Qov+\n"
    "u48XKZCIjRhmSLYj+7wuoneg8Om2vrX+oN8/zS2lslVVu9DY4tkakAuh0QQBMt6z\n"
    "2M3obuC5Ci/hjgCU1HhHdWGxn3ba92dLX3JVBE3lRBj8HPk98b78uvC7Gw==\n"
    "-----END CERTIFICATE-----\n"
)


def _generate_valid_self_signed_pem(*, fresh_openssl: bool = False) -> str:
    """Return a valid self-signed X.509 PEM certificate.

    Defaults to the deterministic embedded DER certificate `_FALLBACK_VALID_X509_PEM`
    for reproducible, zero-overhead fixture generation. Pass `fresh_openssl=True`
    to generate a fresh RSA-2048 cert via `openssl` when installed.
    """
    if not fresh_openssl:
        return _FALLBACK_VALID_X509_PEM
    openssl_bin = shutil.which("openssl")
    if openssl_bin:
        with tempfile.TemporaryDirectory(prefix="perfgate_cert_") as td:
            key_path = Path(td) / "ca.key"
            cert_path = Path(td) / "ca.pem"
            proc = subprocess.run(
                [
                    openssl_bin,
                    "req",
                    "-x509",
                    "-newkey",
                    "rsa:2048",
                    "-keyout",
                    str(key_path),
                    "-out",
                    str(cert_path),
                    "-days",
                    "365",
                    "-nodes",
                    "-subj",
                    "/CN=perfgate-fuzz-ca.invalid",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and cert_path.is_file():
                pem = cert_path.read_text(encoding="utf-8")
                if "-----BEGIN CERTIFICATE-----" in pem:
                    return pem
    return _FALLBACK_VALID_X509_PEM


def hold_wal_lock(
    db_path: str | Path,
    pidfile: str | Path,
    ready_file: str | Path | None = None,
    timeout_sec: float | None = None,
) -> int:
    """Hold a persistent SQLite WAL `BEGIN IMMEDIATE` write lock until SIGTERM/SIGINT."""
    db = Path(db_path).resolve()
    pid_path = Path(pidfile).resolve()
    ready_path = Path(ready_file).resolve() if ready_file else None

    db.parent.mkdir(parents=True, exist_ok=True)
    pid_path.parent.mkdir(parents=True, exist_ok=True)

    stop = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    conn = sqlite3.connect(str(db), isolation_level=None, timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS perfgate_fuzz_wal (id INTEGER PRIMARY KEY, payload TEXT);"
        )
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute("INSERT INTO perfgate_fuzz_wal(payload) VALUES ('active_wal_lock');")

        pid_path.write_text(str(os.getpid()), encoding="utf-8")
        if ready_path is not None:
            ready_path.parent.mkdir(parents=True, exist_ok=True)
            ready_path.write_text("locked\n", encoding="utf-8")

        deadline = (time.monotonic() + timeout_sec) if timeout_sec is not None else None
        while not stop:
            if deadline is not None and time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    finally:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
        try:
            if pid_path.exists():
                pid_path.unlink()
        except Exception:
            pass
        if ready_path is not None:
            try:
                if ready_path.exists():
                    ready_path.unlink()
            except Exception:
                pass
    return 0


def _try_drop_os_caches() -> bool:
    """Attempt to drop OS page caches; returns True ONLY if it actually succeeded."""
    drop_path = Path("/proc/sys/vm/drop_caches")
    if not drop_path.exists():
        return False
    try:
        os.sync()
        drop_path.write_text("3\n", encoding="utf-8")
        return True
    except OSError:
        return False


def setup_scenario(
    scenario: str,
    dest_dir: str | Path,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Materialize a single adversarial startup fixture directory."""
    scenario = resolve_scenario_name(scenario)

    p = params or {}
    root = Path(dest_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    effective_workdir = root
    env_overrides: dict[str, str] = {}
    artifacts: dict[str, str] = {}

    if scenario == "large_tree":
        dirs = int(p.get("dirs", 25))
        files_per_dir = int(p.get("files_per_dir", 20))
        for d in range(dirs):
            sub = root / f"pkg_{d:03d}" / "src"
            sub.mkdir(parents=True, exist_ok=True)
            for f in range(files_per_dir):
                (sub / f"mod_{f:03d}.rs").write_text(
                    f"pub fn item_{d}_{f}() -> usize {{ {d + f} }}\n", encoding="utf-8"
                )
        artifacts["tree_root"] = str(root)

    elif scenario == "deep_git_worktree":
        main_repo = root / "repo"
        main_repo.mkdir(parents=True, exist_ok=True)
        base_date = "2026-01-01T00:00:00Z"
        git_env = dict(os.environ)
        git_env.update(
            {
                "GIT_AUTHOR_NAME": "perfgate",
                "GIT_AUTHOR_EMAIL": "perfgate@example.invalid",
                "GIT_COMMITTER_NAME": "perfgate",
                "GIT_COMMITTER_EMAIL": "perfgate@example.invalid",
                "GIT_AUTHOR_DATE": base_date,
                "GIT_COMMITTER_DATE": base_date,
            }
        )
        subprocess.run(["git", "init", "-q", str(main_repo)], check=True, env=git_env)
        commits = int(p.get("commits", 5))
        for i in range(commits):
            commit_date = f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z"
            commit_env = dict(git_env)
            commit_env["GIT_AUTHOR_DATE"] = commit_date
            commit_env["GIT_COMMITTER_DATE"] = commit_date
            (main_repo / f"file_{i}.txt").write_text(f"commit {i}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(main_repo), "add", "."], check=True, env=commit_env)
            subprocess.run(
                ["git", "-C", str(main_repo), "commit", "-q", "-m", f"c{i}"],
                check=True,
                env=commit_env,
            )
        wt_dir = root / "nested" / "deep" / "worktree"
        wt_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "-C", str(main_repo), "worktree", "add", "-q", "-b", "fuzz-wt", str(wt_dir)],
            check=True,
            env=git_env,
        )
        artifacts["repo"] = str(main_repo)
        artifacts["worktree"] = str(wt_dir)
        effective_workdir = wt_dir

    elif scenario == "proxy_ca_bundle":
        cert_count = int(p.get("cert_count", 150))
        fresh_openssl = bool(p.get("fresh_openssl", False))
        bundle = root / "ca-bundle.pem"
        pem_cert = _generate_valid_self_signed_pem(fresh_openssl=fresh_openssl)
        bundle.write_text(pem_cert * cert_count, encoding="utf-8")
        env_overrides["SSL_CERT_FILE"] = str(bundle)
        env_overrides["REQUESTS_CA_BUNDLE"] = str(bundle)
        artifacts["ca_bundle"] = str(bundle)

    elif scenario == "contended_sqlite_wal":
        custom_db = p.get("db_path")
        db_file = Path(str(custom_db)).resolve() if custom_db else (root / "state.sqlite")
        db_file.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_file))
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS perfgate_fuzz_wal (id INTEGER PRIMARY KEY, payload TEXT);"
            )
            conn.commit()
        finally:
            conn.close()
        env_var = str(p.get("db_env_var") or "PERFGATE_SQLITE_DB")
        artifacts["sqlite_db"] = str(db_file)
        artifacts["pidfile"] = str(root / "wal_lock.pid")
        artifacts["ready_file"] = str(root / "wal_lock.ready")
        env_overrides[env_var] = str(db_file)
        if env_var != "PERFGATE_SQLITE_DB":
            env_overrides["PERFGATE_SQLITE_DB"] = str(db_file)

    elif scenario == "symlink_maze":
        depth = int(p.get("depth", 12))
        cur = root / "maze"
        cur.mkdir(parents=True, exist_ok=True)
        prev = cur
        for i in range(depth):
            nxt = prev / f"level_{i}"
            nxt.mkdir(parents=True, exist_ok=True)
            link = nxt / f"back_{i}"
            if not link.exists() and not link.is_symlink():
                # Relative ".." symlink keeps copied fixtures self-contained
                os.symlink("..", link)
            prev = nxt
        (prev / "leaf.txt").write_text("leaf\n", encoding="utf-8")
        artifacts["maze_root"] = str(cur)

    return {
        "schema_version": SCHEMA_VERSION,
        "scenario": scenario,
        "workdir": str(effective_workdir),
        "fixture_root": str(root),
        "env": env_overrides,
        "artifacts": artifacts,
    }


def start_wal_lock_holder(
    db_path: str | Path,
    pidfile: str | Path,
    ready_file: str | Path,
    wait_timeout_sec: float = 10.0,
) -> subprocess.Popen[str]:
    """Spawn persistent `perfgate fuzz hold-wal-lock` subprocess and wait until lock is active."""
    ready = Path(ready_file)
    if ready.exists():
        ready.unlink()

    pkg_root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "perfgate",
            "fuzz",
            "hold-wal-lock",
            str(db_path),
            "--pidfile",
            str(pidfile),
            "--ready-file",
            str(ready_file),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    deadline = time.monotonic() + wait_timeout_sec
    while time.monotonic() < deadline:
        if ready.is_file():
            return proc
        if proc.poll() is not None:
            _, err = proc.communicate()
            raise RuntimeError(f"WAL lock-holder exited early ({proc.returncode}): {err.strip()}")
        time.sleep(0.02)

    proc.terminate()
    raise TimeoutError(f"Timed out waiting for WAL lock-holder ready file: {ready_file}")


def stop_wal_lock_holder(proc: subprocess.Popen[str], wait_timeout_sec: float = 5.0) -> None:
    """Cleanly terminate the WAL lock-holder process."""
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=wait_timeout_sec)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
    finally:
        for stream in (proc.stdout, proc.stderr, proc.stdin):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


def run_fuzz_benchmark(
    scenario: str,
    cmd: list[str],
    *,
    runs: int = 3,
    runner: str = "direct",
    cache_mode: str = "warm",  # "warm" | "fresh_copy_per_run" | "try_drop_os_cache"
    workdir: str | Path | None = None,
    epem_bin: str = "epem",
    epem_scenario: str | None = None,
    baseline_json: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    sqlite_db_path: str | Path | None = None,
    sqlite_db_env_var: str | None = None,
    fresh_openssl: bool = False,
    config: PerfGateConfig | None = None,
) -> dict[str, Any]:
    """Run a parameterized command inside an adversarial scenario fixture."""
    scenario = resolve_scenario_name(scenario)
    if not cmd:
        raise ValueError("`--cmd` is required; perfgate fuzzer never hardcodes fake init flags.")
    if runs < 1:
        raise ValueError("`--runs` must be >= 1")

    cfg = config if config is not None else load_config()
    scenario_params = dict(cfg.fuzzer.scenarios.get(scenario, {}))
    if sqlite_db_path is not None:
        scenario_params["db_path"] = str(sqlite_db_path)
    if sqlite_db_env_var is not None:
        scenario_params["db_env_var"] = sqlite_db_env_var
    if fresh_openssl:
        scenario_params["fresh_openssl"] = True

    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"perfgate_fuzz_{scenario}_") if workdir is None else None
    base_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(workdir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    lock_proc: subprocess.Popen[str] | None = None
    epem_tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        fixture = setup_scenario(scenario, base_dir / "fixture", params=scenario_params)
        run_env = dict(os.environ)
        run_env.update(fixture["env"])

        wal_lock_active = False
        if scenario == "contended_sqlite_wal":
            lock_proc = start_wal_lock_holder(
                fixture["artifacts"]["sqlite_db"],
                fixture["artifacts"]["pidfile"],
                fixture["artifacts"]["ready_file"],
            )
            wal_lock_active = lock_proc.poll() is None

        timings_ms: list[float] = []
        exit_codes: list[int] = []
        runner_details: dict[str, Any] = {}
        actual_cache_state = "warm"
        epem_regression_failed = False

        if runner == "hyperfine":
            hf_path = shutil.which("hyperfine")
            if not hf_path:
                raise FileNotFoundError("`hyperfine` binary not found on PATH")
            hf_json = base_dir / "hyperfine.json"
            cmd_str = " ".join(shlex.quote(c) for c in cmd)
            hf_args = [hf_path, "--runs", str(runs), "--export-json", str(hf_json)]
            if cache_mode == "fresh_copy_per_run" and scenario != "contended_sqlite_wal":
                prep_dir = base_dir / "hf_run_copy"
                prep_cmd = (
                    f"rm -rf {shlex.quote(str(prep_dir))} && "
                    f"cp -a {shlex.quote(fixture['workdir'])} {shlex.quote(str(prep_dir))}"
                )
                hf_args.extend(["--prepare", prep_cmd])
                actual_cache_state = "fresh_copy_per_run"
                # Keep hyperfine's own cwd on stable parent `base_dir` so `--prepare`'s
                # `rm -rf prep_dir` never unlinks hyperfine's CWD inode.
                run_cwd = str(base_dir)
                bench_cmd_str = f"cd {shlex.quote(str(prep_dir))} && {cmd_str}"
            else:
                run_cwd = fixture["workdir"]
                bench_cmd_str = cmd_str
                if cache_mode == "try_drop_os_cache" and _try_drop_os_caches():
                    hf_args.extend(["--prepare", "sync && echo 3 > /proc/sys/vm/drop_caches"])
                    actual_cache_state = "os_cache_dropped"
            hf_args.append(bench_cmd_str)
            proc = subprocess.run(
                hf_args,
                cwd=run_cwd,
                env=run_env,
                capture_output=True,
                text=True,
                check=False,
            )
            exit_codes.append(proc.returncode)
            if hf_json.is_file():
                hf_data = json.loads(hf_json.read_text(encoding="utf-8"))
                runner_details["hyperfine"] = hf_data
                if hf_data.get("results"):
                    timings_ms = [t * 1000.0 for t in hf_data["results"][0].get("times", [])]

        elif runner == "epem":
            epem_exe = shutil.which(epem_bin) or (epem_bin if Path(epem_bin).is_file() else None)
            if not epem_exe:
                raise FileNotFoundError(f"`{epem_bin}` binary not found")

            if artifact_dir:
                persist_dir = Path(artifact_dir).resolve()
            elif workdir:
                persist_dir = Path(workdir).resolve()
            else:
                epem_tmp_ctx = tempfile.TemporaryDirectory(prefix=f"perfgate_epem_{scenario}_")
                persist_dir = Path(epem_tmp_ctx.name)
            persist_dir.mkdir(parents=True, exist_ok=True)
            epem_reports: list[dict[str, Any]] = []
            epem_trace_paths: list[str] = []
            dropped_all = cache_mode == "try_drop_os_cache"
            used_fresh = False

            for r in range(runs):
                run_cwd = fixture["workdir"]
                if cache_mode == "fresh_copy_per_run" and scenario != "contended_sqlite_wal":
                    copy_dir = base_dir / f"epem_run_{r}"
                    shutil.copytree(fixture["workdir"], copy_dir, symlinks=True)
                    run_cwd = str(copy_dir)
                    used_fresh = True
                elif cache_mode == "try_drop_os_cache":
                    if not _try_drop_os_caches():
                        dropped_all = False

                epem_report = base_dir / f"epem_report_{r}.json"
                epem_trace = base_dir / f"epem_trace_{r}.jsonl"
                epem_cmd = [epem_exe, "--report", str(epem_report), "--trace", str(epem_trace)]
                if epem_scenario:
                    epem_cmd.extend(["--scenario", epem_scenario])
                else:
                    epem_cmd.extend(["--profile", "observe"])
                epem_cmd.append("--")
                epem_cmd.extend(cmd)
                t0 = time.perf_counter()
                proc = subprocess.run(
                    epem_cmd,
                    cwd=run_cwd,
                    env=run_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                timings_ms.append((time.perf_counter() - t0) * 1000.0)
                exit_codes.append(proc.returncode)

                if epem_report.is_file():
                    dest_rep = persist_dir / f"epem_report_{r}.json"
                    shutil.copy2(epem_report, dest_rep)
                    epem_reports.append(json.loads(dest_rep.read_text(encoding="utf-8")))
                if epem_trace.is_file():
                    dest_tr = persist_dir / f"epem_trace_{r}.jsonl"
                    shutil.copy2(epem_trace, dest_tr)
                    epem_trace_paths.append(str(dest_tr))

            if used_fresh:
                actual_cache_state = "fresh_copy_per_run"
            elif cache_mode == "try_drop_os_cache" and dropped_all:
                actual_cache_state = "os_cache_dropped"
            else:
                actual_cache_state = "warm"

            if epem_reports:
                runner_details["epem_report"] = epem_reports[-1]
                runner_details["epem_reports_count"] = len(epem_reports)
            if epem_trace_paths:
                runner_details["epem_trace_path"] = epem_trace_paths[-1]
                runner_details["epem_trace_paths"] = epem_trace_paths

            # Deterministic `epem analyze --baseline --fail-on-regression` gate when baseline is given
            if baseline_json is not None and Path(baseline_json).is_file() and epem_trace_paths:
                an_proc = subprocess.run(
                    [
                        epem_exe,
                        "analyze",
                        epem_trace_paths[-1],
                        "--baseline",
                        str(baseline_json),
                        "--fail-on-regression",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                runner_details["epem_analyze_exit_code"] = an_proc.returncode
                if an_proc.stdout.strip().startswith("{"):
                    try:
                        runner_details["epem_analyze"] = json.loads(an_proc.stdout)
                    except json.JSONDecodeError:
                        pass
                if an_proc.returncode == 1:
                    epem_regression_failed = True

        else:
            dropped_all = cache_mode == "try_drop_os_cache"
            used_fresh = False
            for r in range(runs):
                run_cwd = fixture["workdir"]
                if cache_mode == "fresh_copy_per_run" and scenario != "contended_sqlite_wal":
                    copy_dir = base_dir / f"run_{r}"
                    shutil.copytree(fixture["workdir"], copy_dir, symlinks=True)
                    run_cwd = str(copy_dir)
                    used_fresh = True
                elif cache_mode == "try_drop_os_cache":
                    if not _try_drop_os_caches():
                        dropped_all = False

                t0 = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    cwd=run_cwd,
                    env=run_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                timings_ms.append((time.perf_counter() - t0) * 1000.0)
                exit_codes.append(proc.returncode)

            if used_fresh:
                actual_cache_state = "fresh_copy_per_run"
            elif cache_mode == "try_drop_os_cache" and dropped_all:
                actual_cache_state = "os_cache_dropped"
            else:
                actual_cache_state = "warm"

        if lock_proc is not None:
            wal_lock_active = lock_proc.poll() is None

        median_ms = round(statistics.median(timings_ms), 4) if timings_ms else 0.0
        mean_ms = round(statistics.mean(timings_ms), 4) if timings_ms else 0.0

        baseline_delta: dict[str, Any] | None = None
        if baseline_json is not None and Path(baseline_json).is_file():
            base_data = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
            base_med = float(base_data.get("summary", {}).get("median_ms", 0.0) or 0.0)
            if base_med > 0:
                delta_ms = round(median_ms - base_med, 4)
                delta_pct = round((delta_ms / base_med) * 100.0, 2)
                baseline_delta = {
                    "baseline_median_ms": base_med,
                    "delta_ms": delta_ms,
                    "delta_pct": delta_pct,
                    "regressed": delta_pct > 10.0,
                }

        has_regression = epem_regression_failed or bool(
            baseline_delta and baseline_delta.get("regressed")
        )

        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "perfgate-fuzz",
            "version": __version__,
            "scenario": scenario,
            "runner": runner,
            "cmd": cmd,
            "runs": runs,
            "cache_state": actual_cache_state,
            "wal_lock_held_during_run": wal_lock_active if scenario == "contended_sqlite_wal" else None,
            "exit_codes": exit_codes,
            "timings_ms": [round(t, 4) for t in timings_ms],
            "summary": {
                "median_ms": median_ms,
                "mean_ms": mean_ms,
                "min_ms": round(min(timings_ms), 4) if timings_ms else 0.0,
                "max_ms": round(max(timings_ms), 4) if timings_ms else 0.0,
            },
            "baseline_comparison": baseline_delta,
            "regression_detected": has_regression,
            "runner_details": runner_details,
        }
    finally:
        if lock_proc is not None:
            stop_wal_lock_holder(lock_proc)
        if epem_tmp_ctx is not None:
            epem_tmp_ctx.cleanup()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
