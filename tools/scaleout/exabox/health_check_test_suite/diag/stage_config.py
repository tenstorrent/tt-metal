# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""--stage-config: a caller's knobs as one JSON object, checked before any stage runs (HEALTH_CHECK.md, "Stage
config")."""
from __future__ import annotations

import json
from pathlib import Path

from .busbar import LOADS, hook_load, part_ok
from .busbar_plan import BUSBAR_STEPS, Step, busbar_plan
from .links import CABLE_PORTS, FAMILY_PORTS

STAGE_CONFIG_KEYS = (
    "busbar_steps",
    "busbar_extra",
    "load_mode",
    "pair_s",
    "sweep_s",
    "cable_layouts",
    "end_delay_s",
    "end_dbi_wall_s",
    "end_noc_wall_s",
    "known_dropped_tray",
    "i2c_lock",
    "start_clear_faults",
    "hang_guard",
    "cpld_dump",
    "ipmitool",
    "galaxy_dir",
    "smoke",
)


def _cable_layouts_ok(v) -> bool:
    """cable_layouts: a list of {"name": str, "cables": {port: [[tray, tray], ...]}, optional "ring": [port, ...], optional
    "confirmed": bool, optional "family": {port: [[tray, tray], ...]} of ports 1-6}; each pair lower tray first."""
    pair = lambda p: p in [[a, b] for a in range(1, 5) for b in range(a + 1, 5)]  # noqa: E731
    cabled = lambda c, ports: isinstance(c, dict) and all(  # noqa: E731
        isinstance(p, str) and p.isdigit() and int(p) in ports and isinstance(ps, list) and all(map(pair, ps))
        for p, ps in c.items()
    )
    return isinstance(v, list) and all(
        isinstance(x, dict)
        and isinstance(x.get("name"), str)
        and cabled(x.get("cables"), CABLE_PORTS)
        and cabled(x.get("family", {}), FAMILY_PORTS)
        and isinstance(x.get("ring", []), list)
        and all(r in CABLE_PORTS for r in x.get("ring", []))
        and isinstance(x.get("confirmed", True), bool)
        for x in v
    )


def _busbar_steps(cfg: dict, key: str, gdir, num) -> list[str]:
    """Stage config *key* (busbar_steps or busbar_extra) as Steps in place; what is wrong with them."""
    if not cfg[key] or not isinstance(cfg[key], list):
        raise ValueError(f"--stage-config {key}: not a non-empty list of steps")
    try:
        cfg[key] = tuple(Step(**{**d, "argv": tuple(d.get("argv", ()))}) for d in cfg[key])
    except (TypeError, AttributeError) as e:
        raise ValueError(f"--stage-config {key}: {e}") from None
    bad = []
    for st in cfg[key]:
        if not (isinstance(st.name, str) and isinstance(st.load, str) and (st.load in LOADS or hook_load(st.load))):
            bad.append(f"{key} name/load {st[:3]!r}")
        if (st.load == "part") != bool(st.argv) or not part_ok(st.argv, gdir):
            bad.append(f"{key} {st.name} argv (a galaxy_dir program and its args, for the part load only)")
        if not (num(st.quiet_s) and num(st.load_s)):
            bad.append(f"{key} {st.name} times (numbers >= 0)")
        env = st.env or {}
        if not (isinstance(env, dict) and all(isinstance(x, str) for kv in env.items() for x in kv)):
            bad.append(f"{key} {st.name} env (str to str)")
    return bad


def with_trays(path: Path | None, trays: str | None) -> str:
    """The stage config text at *path* (none: {}) with --trays *trays* added to the argv of each of the caller's
    "part" steps (a part program that loads chosen trays takes --trays). It needs busbar_steps or busbar_extra with a
    part step; the in-tree loads use every tray."""
    cfg = json.loads(path.read_text()) if path else {}
    if trays is not None:
        if not all(t in ("1", "2", "3", "4") for t in trays.split(",")):
            raise ValueError(f"--trays: tray numbers 1-4, comma-separated (got {trays!r})")
        steps = [*(cfg.get("busbar_steps") or ()), *(cfg.get("busbar_extra") or ())]
        parts = [s for s in steps if isinstance(s, dict) and s.get("load") == "part"]
        if not parts:
            raise ValueError("--trays: need a stage config whose busbar_steps or busbar_extra has a part step")
        for s in parts:
            s["argv"] = [*(s.get("argv") or ()), "--trays", trays]
    return json.dumps(cfg)


def stage_config(text: str) -> dict:
    """--stage-config's JSON object: a caller's knobs as data, each key optional (HEALTH_CHECK.md, "Stage config").
    busbar_steps (a list of Step fields) replaces the tier's bus-bar steps; a step of load "part" runs its argv, a
    program in galaxy_dir and its args; galaxy_dir (a directory) holds the caller's part programs in place of galaxy/.
    busbar_extra (the same fields) adds steps after the tier's own, or after busbar_steps.
    load_mode (a key of BUSBAR_STEPS) runs the bus-bar steps of that length in place of the tier's own.
    smoke (true or false) is the smoke knob: run_diag then takes the tier through
    smoke_cut(), caps each bus-bar quiet at SMOKE_S, and runs the links stage's tests for their first round only.
    A key or value it does not know is a ValueError, so a typo stops the run before any stage."""
    cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise ValueError("--stage-config: not a JSON object")
    bad = [k for k in cfg if k not in STAGE_CONFIG_KEYS]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0  # noqa: E731
    gdir = cfg.get("galaxy_dir")
    if gdir is not None:
        if isinstance(gdir, str) and Path(gdir).is_dir():  # absolute: the parts run from here
            gdir = cfg["galaxy_dir"] = str(Path(gdir).resolve())
        else:
            bad.append("galaxy_dir (a directory of the part programs)")
            gdir = None
    lm = cfg.get("load_mode", "smoke")
    bad += [] if isinstance(lm, str) and lm in BUSBAR_STEPS else [f"load_mode (one of {', '.join(BUSBAR_STEPS)})"]
    for key in ("busbar_steps", "busbar_extra"):
        if key in cfg:
            bad += _busbar_steps(cfg, key, gdir, num)
    for mode in BUSBAR_STEPS if not bad else ():  # full has names weekly lacks
        names = [str(st.name) for st in busbar_plan(mode, cfg, mode == "smoke")]
        if len(set(names)) < len(names):
            bad.append(f"busbar_steps/busbar_extra names repeat in {mode}: {names}")
            break
    bad += [] if cfg.get("known_dropped_tray") in (None, 1, 2, 3, 4) else ["known_dropped_tray (1-4)"]
    for k in ("pair_s", "sweep_s"):
        bad += [] if num(cfg.get(k, 0)) else [f"{k} (a number >= 0)"]
    bad += [] if _cable_layouts_ok(cfg.get("cable_layouts", [])) else ["cable_layouts (HEALTH_CHECK.md)"]
    bad += [] if num(cfg.get("end_delay_s", 0)) else ["end_delay_s (a number >= 0)"]
    for k in ("end_dbi_wall_s", "end_noc_wall_s"):
        bad += [] if num(cfg.get(k, 0)) else [f"{k} (a number >= 0)"]
    bad += [] if isinstance(cfg.get("i2c_lock", ""), str) else ["i2c_lock (a path)"]
    bad += [] if isinstance(cfg.get("start_clear_faults", False), bool) else ["start_clear_faults (true or false)"]
    bad += [] if isinstance(cfg.get("hang_guard", True), bool) else ["hang_guard (true or false)"]
    bad += [] if isinstance(cfg.get("cpld_dump", ""), str) else ["cpld_dump (a path)"]
    bad += [] if isinstance(cfg.get("ipmitool", ""), str) else ["ipmitool (a command)"]
    bad += [] if isinstance(cfg.get("smoke", False), bool) else ["smoke (true or false)"]
    if bad:
        raise ValueError(f"--stage-config: {'; '.join(map(str, bad))}")
    return cfg
