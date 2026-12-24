# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What this user may run as root: the one ``sudo -n -l`` listing of the process, and commands built to match it."""
from __future__ import annotations

import fnmatch
import functools
import itertools
import os
import re
import shutil
import subprocess


@functools.cache
def sudo_rules() -> tuple[tuple[bool, str, tuple[str, ...]], ...]:
    """What ``sudo -n -l`` (no arguments, run once per process) lets this user run as root without a password, as
    (allowed, program, argument patterns) in sudoers order: `ALL` is ("", ()), `!cmd` is not allowed. A failed listing
    or a line this does not read gives no rule, so the command counts as not listed."""
    try:
        out = subprocess.run(["sudo", "-n", "-l"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return ()
    rules = []
    # sudo wraps a long rule line at the terminal width: the continuation lines are indented 8, the rules 4.
    for line in out.stdout.replace("\n        ", " ").splitlines() if out.returncode == 0 else []:
        if not (m := re.match(r"\s*\(([^)]*)\)\s*(.*)", line)):
            continue
        if not {u.strip() for u in m[1].split(":")[0].split(",")} & {"ALL", "root"}:
            continue
        nopasswd = False
        for item in re.split(r"(?<!\\),", m[2]):
            while t := re.match(r"\s*([A-Z_]+):\s*", item):
                nopasswd = t[1] == "NOPASSWD" if t[1] in ("NOPASSWD", "PASSWD") else nopasswd
                item = item[t.end() :]
            allowed = not item.strip().startswith("!")
            words = re.sub(r"\\(.)", r"\1", item.strip().lstrip("!")).split()  # sudoers quoting is not the shell's
            if nopasswd and words:
                rules.append((allowed, "" if words[0] == "ALL" else words[0], tuple(words[1:])))
    return tuple(rules)


@functools.cache
def raw_argv(*args: int) -> tuple[str, ...]:
    """The bytes of one ``ipmitool raw`` call as hex words, spelled as ``sudo -n -l`` lists that call: sudo matches
    arguments case-sensitively and the nodes' sudoers mix cases (bus 0x0d with code 0x7C), while ipmitool reads either.
    Lower case for root or a call that no spelling of which is listed."""
    lo = tuple(f"{a:#04x}" for a in args)
    if os.geteuid() == 0:
        return lo
    for words in itertools.product(*(dict.fromkeys((w, w[:2] + w[2:].upper())) for w in lo)):
        if sudo_allows(["ipmitool", "raw", *words]):
            return words
    return lo


def sudo_allows(cmd: list[str]) -> bool:
    """Whether sudo_rules lets *cmd* run as root; the last rule that matches decides, as in sudoers."""
    path, args = shutil.which(cmd[0]) or cmd[0], " ".join(cmd[1:])
    ok = False
    for allowed, prog, pats in sudo_rules():
        if prog in ("", path) or fnmatch.fnmatchcase(path, prog) or os.path.realpath(path) == os.path.realpath(prog):
            if not pats or (pats == ('""',) and not args) or fnmatch.fnmatchcase(args, " ".join(pats)):
                ok = allowed
    return ok


def sudo_allows_ipmi_reset_step() -> bool:
    """Whether a sudo rule lets this user run ``ipmitool raw 0x30 0x8B`` (the step tt-smi's galaxy reset issues), with
    any trailing arguments and in any letter case."""
    return any(
        ok and prog.endswith("ipmitool") and " ".join(args).lower().startswith("raw 0x30 0x8b")
        for ok, prog, args in sudo_rules()
    )


def root_cmd(cmd: list[str]) -> tuple[list[str] | None, str]:
    """*cmd* run as root: as is for root, under sudo -n when the one ``sudo -n -l`` listing allows it; else None and why not."""
    if os.geteuid() == 0:
        return cmd, ""
    return (
        (["sudo", "-n", *cmd], "")
        if sudo_allows(cmd)
        else (None, f"not root, and sudo -n -l does not list {' '.join(cmd)}")
    )
