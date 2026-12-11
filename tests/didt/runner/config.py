# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""didt_runner config: load and strictly validate, all errors at once, before any device work."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

# each_chip: the step's ids once per chip, all chips at once, each process seeing only its own chip.
# gtest: ids are "<binary>::<gtest filter>"; the binary runs once with that filter.
RUNNERS = ("pytest", "each_chip", "gtest")
# mla_determinism: test_mla_chunked_prefill's determinism soak; it passes only on its pass line with the step's
# --mla-determinism-reps eager runs.
CHECKS = ("nd_report", "run_to_run", "core_sweep", "gtest", "mla_determinism")
MLA_REPS_OPT = "--mla-determinism-reps"
TOP_FIELDS = ("version", "hang_secs", "reset", "smi", "collect", "fallbacks", "steps")
STEP_FIELDS = ("key", "runner", "ids", "opts", "env", "timeout", "check", "fallbacks", "note")
# chip_id: the step's one-chip test, run with TT_VISIBLE_DEVICES=<dev> by the chip fallback.
STEP_OPTIONAL = ("pin_id", "chip_id")
FALLBACK_FIELDS = ("env", "opts")
# on: first-attempt statuses that run the fallback; default both.
FALLBACK_OPTIONAL = ("kind", "on")
FALLBACK_ON = ("FAIL", "HANG")
# pin_core reruns the step's per-chip test (pin_id) on each failing device of the first attempt. Not for each_chip:
# its first attempt already runs every chip in its own process.
PIN_CORE_FIELDS = ("kind", "hang_reset")
# chip: each hung device of the first attempt alone, all at once, with env. vf_sweep: the step's own full-mesh run
# again, swept over freqs with AICLK/VDD forced on the devices with ND in the first attempt or a fallback before it
# (force "failing", the default) or on every device ("all"); clocks that fail get VDD margin. A chip is swept once per
# run; budget_s: seconds of sweeping in the whole run (null: no limit). No pass starts with less than
# steps.MIN_SWEEP_PASS_S of it left, and a pass's timeout is cut to what is left. A step with a vf_sweep has one id.
CHIP_FIELDS = ("kind", "env", "on")
VF_SWEEP_FIELDS = ("kind", "freqs", "sweep_iterations", "margin", "timeout")
VF_SWEEP_OPTIONAL = ("force", "budget_s")
VF_FORCE = ("failing", "all")
FALLBACK_KINDS = ("env", "pin_core", "chip", "vf_sweep")
COMMAND_FIELDS = {"reset": ("cmd", "tries", "timeout"), "smi": ("cmd", "timeout"), "collect": ("cmd", "timeout")}


def opt_value(opts: list[str], name: str) -> str | None:
    """The value of --name=V or --name V in opts (the last one wins, as in argparse), or None."""
    value = None
    for i, o in enumerate(opts):
        if o.startswith(name + "="):
            value = o.split("=", 1)[1]
        elif o == name and i + 1 < len(opts):
            value = opts[i + 1]
    return value


# Selection flags pick by substring (`iter2` matches `iter25`); exact node ids only.
BANNED_OPTS = ("-k", "-m")


class ConfigError(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("\n".join(errors))
        self.errors = errors


@dataclass
class Fallback:
    name: str
    env: dict[str, str]
    opts: list[str]
    kind: str = "env"
    hang_reset: dict | None = None
    on: tuple[str, ...] = FALLBACK_ON
    freqs: tuple[int, ...] = ()
    sweep_iterations: int | None = None
    margin: bool = False
    timeout: float | None = None
    force: str = "failing"
    budget_s: float | None = None


@dataclass
class StepCfg:
    key: str
    runner: str
    ids: list[str]
    opts: list[str]
    env: dict[str, str]
    timeout: float | None
    check: str
    fallbacks: list[Fallback]
    note: str
    pin_id: str | None = None
    chip_id: str | None = None


@dataclass
class Config:
    path: Path
    sha256: str
    hang_secs: int
    reset: dict
    smi: dict
    collect: dict
    steps: list[StepCfg]


def _fields(where: str, obj, required: tuple, optional: tuple = ()) -> list[str]:
    if not isinstance(obj, dict):
        return [f"{where}: must be an object"]
    errors = [f"{where}: unknown field {k!r}" for k in obj if k not in required + optional]
    return errors + [f"{where}: missing field {k!r}" for k in required if k not in obj]


def _env(where: str, env) -> list[str]:
    if not isinstance(env, dict):
        return [f"{where}: env must be an object"]
    return [f"{where}: env {k!r} must be a string" for k, v in env.items() if not isinstance(v, str)]


def _opts(where: str, opts) -> list[str]:
    if not isinstance(opts, list) or not all(isinstance(o, str) for o in opts):
        return [f"{where}: opts must be a list of strings"]
    return [f"{where}: {o.split('=')[0]!r} in opts" for o in opts if o.split("=")[0] in BANNED_OPTS]


def _check_step(where: str, s: dict, fallback_names) -> list[str]:
    errors = _fields(where, s, STEP_FIELDS, STEP_OPTIONAL)
    if s.get("runner", "pytest") not in RUNNERS:
        errors.append(f"{where}: unknown runner {s['runner']!r}")
    if s.get("check", "nd_report") not in CHECKS:
        errors.append(f"{where}: unknown check {s['check']!r}")
    if s.get("runner") == "gtest":
        if s.get("check") not in ("gtest", "nd_report"):
            errors.append(f"{where}: gtest runner needs check 'gtest' or 'nd_report'")
        for k in ("pin_id", "chip_id"):
            if k in s:
                errors.append(f"{where}: {k!r} is for the pytest runner")
    elif s.get("check") == "gtest":
        errors.append(f"{where}: check 'gtest' needs the gtest runner")
    if s.get("check") == "mla_determinism":
        if s.get("runner") != "pytest":
            errors.append(f"{where}: check 'mla_determinism' needs the pytest runner")
        reps = opt_value(s.get("opts", []), MLA_REPS_OPT) if isinstance(s.get("opts"), list) else None
        if reps is None or not reps.isdigit() or int(reps) < 2:
            errors.append(f"{where}: check 'mla_determinism' needs {MLA_REPS_OPT}=<runs >= 2> in opts")
        # A sweep or a pinned rerun needs OpTestBase's ND lines; this test has none.
        if s.get("fallbacks") or "pin_id" in s or "chip_id" in s:
            errors.append(f"{where}: check 'mla_determinism' is a gate step: no fallbacks, pin_id or chip_id")
    if s.get("runner") == "each_chip":
        if "pin_id" in s or "chip_id" in s:
            k = "pin_id" if "pin_id" in s else "chip_id"
            errors.append(f"{where}: {k!r} is for the pytest runner; each_chip reruns its own ids on the chip")
        if s.get("check") != "nd_report":
            errors.append(f"{where}: each_chip runner needs check 'nd_report'")
    ids = s.get("ids", [])
    if not isinstance(ids, list) or not ids:
        errors.append(f"{where}: ids must be a non-empty list")
    else:
        errors += [f"{where}: id without '::': {i!r}" for i in ids if "::" not in str(i)]
    for k in ("pin_id", "chip_id"):
        if k in s and "::" not in str(s[k]):
            errors.append(f"{where}: {k} without '::': {s[k]!r}")
    errors += _opts(where, s.get("opts", []))
    errors += _env(where, s.get("env", {}))
    t = s.get("timeout")
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0):
        errors.append(f"{where}: timeout must be seconds > 0 or null")
    errors += [f"{where}: unknown fallback {f!r}" for f in s.get("fallbacks", []) if f not in fallback_names]
    for f in s.get("fallbacks", []):
        kind = fallback_names[f].get("kind", "env") if isinstance(fallback_names.get(f), dict) else "env"
        if kind == "chip" and "chip_id" not in s:
            errors.append(f"{where}: fallback {f!r} ({kind}) needs the step's 'chip_id'")
        if kind == "vf_sweep" and s.get("runner") not in ("pytest", "gtest"):
            errors.append(
                f"{where}: fallback {f!r} (vf_sweep) reruns the step's full-mesh ids; not for {s.get('runner')!r}"
            )
        if kind == "vf_sweep" and isinstance(s.get("ids"), list) and len(s["ids"]) != 1:
            errors.append(f"{where}: fallback {f!r} (vf_sweep) needs exactly one id: one sweep summary per run")
    if s.get("runner") == "each_chip":
        errors += [
            f"{where}: fallback {f!r} is pin_core, for the pytest runner; each_chip already runs each chip alone"
            for f in s.get("fallbacks", [])
            if isinstance(fallback_names.get(f), dict) and fallback_names[f].get("kind") == "pin_core"
        ]
    return errors


def _validate(raw) -> list[str]:
    errors = _fields("config", raw, TOP_FIELDS)
    if not isinstance(raw, dict):
        return errors
    if raw.get("version", 1) != 1:
        errors.append(f"config: version {raw['version']!r}, need 1")
    for name, fields in COMMAND_FIELDS.items():
        if name in raw:
            errors += _fields(name, raw[name], fields)
    fallbacks = raw.get("fallbacks", {})
    for name, fb in fallbacks.items():
        kind = fb.get("kind", "env") if isinstance(fb, dict) else "env"
        if kind not in FALLBACK_KINDS:
            errors.append(f"fallback {name}: unknown kind {kind!r}")
            continue
        if kind == "pin_core":
            errors += _fields(f"fallback {name}", fb, PIN_CORE_FIELDS)
            if isinstance(fb.get("hang_reset"), dict):
                errors += _fields(f"fallback {name} hang_reset", fb["hang_reset"], ("cmd", "timeout"))
            continue
        if kind == "chip":
            errors += _fields(f"fallback {name}", fb, CHIP_FIELDS)
            errors += _env(f"fallback {name}", fb.get("env", {}))
            on = fb.get("on")
            if not isinstance(on, list) or not on or not all(o in FALLBACK_ON for o in on):
                errors.append(f"fallback {name}: on must be a non-empty list of {', '.join(FALLBACK_ON)}")
            continue
        if kind == "vf_sweep":
            errors += _fields(f"fallback {name}", fb, VF_SWEEP_FIELDS, VF_SWEEP_OPTIONAL)
            if fb.get("force", "failing") not in VF_FORCE:
                errors.append(f"fallback {name}: force must be one of {', '.join(VF_FORCE)}")
            b = fb.get("budget_s")
            if b is not None and (isinstance(b, bool) or not isinstance(b, (int, float)) or b <= 0):
                errors.append(f"fallback {name}: budget_s must be seconds > 0 or null")
            freqs = fb.get("freqs")
            if not isinstance(freqs, list) or not freqs or not all(type(f) is int and f > 0 for f in freqs):
                errors.append(f"fallback {name}: freqs must be a non-empty list of MHz")
            n = fb.get("sweep_iterations")
            if n is not None and (type(n) is not int or n <= 0):
                errors.append(f"fallback {name}: sweep_iterations must be a positive integer or null")
            if not isinstance(fb.get("margin"), bool):
                errors.append(f"fallback {name}: margin must be true or false")
            t = fb.get("timeout")
            if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0):
                errors.append(f"fallback {name}: timeout must be seconds > 0 or null")
            continue
        errors += _fields(f"fallback {name}", fb, FALLBACK_FIELDS, FALLBACK_OPTIONAL)
        if isinstance(fb, dict):
            errors += _env(f"fallback {name}", fb.get("env", {})) + _opts(f"fallback {name}", fb.get("opts", []))
            on = fb.get("on", list(FALLBACK_ON))
            if not isinstance(on, list) or not on or not all(o in FALLBACK_ON for o in on):
                errors.append(f"fallback {name}: on must be a non-empty list of {', '.join(FALLBACK_ON)}")
    seen = set()
    for i, s in enumerate(raw.get("steps", [])):
        key = s.get("key") if isinstance(s, dict) else None
        if key in seen:
            errors.append(f"steps[{i}]: duplicate key {key!r}")
        seen.add(key)
        errors += _check_step(key or f"steps[{i}]", s, fallbacks)
    return errors


def load(path: Path) -> Config:
    path = Path(path)
    data = path.read_bytes()
    try:
        raw = json.loads(data)
    except json.JSONDecodeError as e:
        raise ConfigError([f"{path}: {e}"]) from e
    errors = _validate(raw)
    if errors:
        raise ConfigError(errors)

    def fallback(n: str, f: dict) -> Fallback:
        kind = f.get("kind", "env")
        if kind == "pin_core":
            return Fallback(n, {}, [], "pin_core", dict(f["hang_reset"]))
        if kind == "chip":
            return Fallback(n, dict(f["env"]), [], "chip", on=tuple(f["on"]))
        if kind == "vf_sweep":
            return Fallback(
                n,
                {},
                [],
                "vf_sweep",
                freqs=tuple(f["freqs"]),
                sweep_iterations=f["sweep_iterations"],
                margin=f["margin"],
                timeout=f["timeout"],
                force=f.get("force", "failing"),
                budget_s=f.get("budget_s"),
            )
        return Fallback(n, dict(f["env"]), list(f["opts"]), on=tuple(f.get("on", FALLBACK_ON)))

    fallbacks = {n: fallback(n, f) for n, f in raw["fallbacks"].items()}
    steps = [
        StepCfg(
            key=s["key"],
            runner=s["runner"],
            ids=list(s["ids"]),
            opts=list(s["opts"]),
            env=dict(s["env"]),
            timeout=s["timeout"],
            check=s["check"],
            fallbacks=[fallbacks[f] for f in s["fallbacks"]],
            note=s["note"],
            pin_id=s.get("pin_id"),
            chip_id=s.get("chip_id"),
        )
        for s in raw["steps"]
    ]
    return Config(
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
        hang_secs=raw["hang_secs"],
        reset=raw["reset"],
        smi=raw["smi"],
        collect=raw["collect"],
        steps=steps,
    )
