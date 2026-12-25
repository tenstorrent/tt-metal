from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys

# Set to 1 to forbid ensure_system_tool / ensure_venv_tool from installing anything (it then only reports presence).
NO_SYSTEM_INSTALL_ENV = "TT_HW_PLANNER_NO_SYSTEM_INSTALL"


def have_pip() -> bool:
    return importlib.util.find_spec("pip") is not None


def pip_cmd(args: list[str]) -> list[str]:
    if have_pip():
        return [sys.executable, "-m", "pip", *args]
    return ["uv", "pip", args[0], "--python", sys.executable, *args[1:]]


def run_pip(args: list[str], timeout_s: int = 600, check: bool = False):
    return subprocess.run(pip_cmd(args), capture_output=True, text=True, timeout=timeout_s, check=check)


def installer_hint() -> str:
    return "pip install" if have_pip() else "uv pip install"


# The install command, as config: set it to the host's own ("<command> <package>" is run). Unset, the
# first package manager of _PACKAGE_MANAGERS present on PATH is used.
SYSTEM_INSTALL_CMD_ENV = "TT_HW_PLANNER_SYSTEM_INSTALL_CMD"
# Known package managers, in order of preference: (executable, non-interactive install arguments).
_PACKAGE_MANAGERS = (
    ("apt-get", ("install", "-y", "-q")),
    ("dnf", ("install", "-y")),
    ("yum", ("install", "-y")),
    ("zypper", ("--non-interactive", "install")),
)
# How a non-root process elevates without ever blocking on a password prompt.
_ELEVATE = ("sudo", "-n")
_NONINTERACTIVE_ENV = {"DEBIAN_FRONTEND": "noninteractive"}

_SYSTEM_TOOL_TRIED: dict = {}


def _install_command(package: str) -> list | None:
    """The command that installs `package` on this host, or None when there is no way to."""
    configured = os.environ.get(SYSTEM_INSTALL_CMD_ENV, "").split()
    if configured:
        cmd = [*configured, package]
    else:
        found = next(((shutil.which(pm), args) for pm, args in _PACKAGE_MANAGERS if shutil.which(pm)), None)
        if found is None:
            return None
        cmd = [found[0], *found[1], package]
    if os.geteuid() != 0:
        elevate = shutil.which(_ELEVATE[0])
        if not elevate:
            return None
        cmd = [elevate, *_ELEVATE[1:], *cmd]
    return cmd


def venv_tool(name: str) -> str | None:
    """Absolute path of a console script the agent depends on (`tt-perf-report`), or None.

    Looked up beside THIS interpreter first, then on PATH. A venv's console scripts are installed
    next to its python, so a launcher that never activated the venv -- the dashboard's optimize
    button, a cron entry, a bare `bash -c` -- still finds what the venv holds; on PATH alone the
    tool's own preflight refused to start (19 tests, `FileNotFoundError: 'tt-perf-report'`) from
    exactly those launchers, 2026-10-06 and 2026-10-08, while the same command worked from a shell
    with the venv active. The lookup still goes through shutil.which, so a test that stubs it out
    to simulate the missing tool keeps simulating it."""
    # The venv's bin, UNRESOLVED: python_env/bin/python is a symlink to the interpreter the venv was
    # made from (a uv-managed CPython here), and the console scripts live beside the link, not beside
    # its target. sys.prefix/bin is the same directory under a venv and the install prefix otherwise.
    venv_bins = [os.path.dirname(os.path.abspath(sys.executable)), os.path.join(sys.prefix, "bin")]
    return shutil.which(name, path=os.pathsep.join([*venv_bins, os.environ.get("PATH", "")]))


def ensure_system_tool(binary: str, package: str | None = None, timeout_s: int = 600) -> bool:
    """True when `binary` is on PATH, installing its distro package first when it is missing.

    The system-package counterpart of the tt-lang auto-install: a host tool the run depends on is
    installed rather than reported. NON-INTERACTIVE only (see _ELEVATE, _NONINTERACTIVE_ENV), so it
    never waits on a password prompt; a host with no known package manager (and no
    SYSTEM_INSTALL_CMD_ENV) or no passwordless elevation just gets False and the caller carries on.
    Tried at most once per process per binary, so a host where the install cannot work is not asked
    again on every reset. NO_SYSTEM_INSTALL_ENV=1 turns it off.
    """
    if shutil.which(binary):
        return True

    def _install() -> bool:
        cmd = _install_command(package or binary)
        if cmd is None:
            return False
        subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, **_NONINTERACTIVE_ENV},
        )
        return shutil.which(binary) is not None

    return _install_once(binary, _install)


def ensure_venv_tool(name: str, package: str | None = None, timeout_s: int = 600) -> str | None:
    """venv_tool(name), pip-installing `package` (default `name`) into this interpreter's env first when
    it is missing. None when it is still absent.

    The venv counterpart of ensure_system_tool, for a console script the run depends on that no
    requirements file carries. Same rules: at most one attempt per process, never interactive, and
    NO_SYSTEM_INSTALL_ENV=1 turns installing off (then this only reports presence)."""
    found = venv_tool(name)
    if found:
        return found
    _install_once(
        ("venv", name), lambda: run_pip(["install", package or name, "--quiet"], timeout_s=timeout_s).returncode == 0
    )
    return venv_tool(name)


def _install_once(key, install) -> bool:
    """`install()` (True = it worked), run at most once per process per `key` and never when
    NO_SYSTEM_INSTALL_ENV forbids installing. An install that raises is reported as failed, not raised."""
    if os.environ.get(NO_SYSTEM_INSTALL_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    if key in _SYSTEM_TOOL_TRIED:
        return _SYSTEM_TOOL_TRIED[key]
    _SYSTEM_TOOL_TRIED[key] = False
    try:
        _SYSTEM_TOOL_TRIED[key] = bool(install())
    except Exception:  # noqa: BLE001 -- an install that cannot run is reported as absent, never raised
        pass
    return _SYSTEM_TOOL_TRIED[key]
