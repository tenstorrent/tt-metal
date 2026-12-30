# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the FDC model-tier layer tests on one Blackhole galaxy and write status.json naming every failing chip.

Settings come from config.json next to this file; the plan and pass criteria are in PLAN.md. Run from the repo root
with python_env active, on the galaxy itself (never on a login node):

  python tests/fdc/model_tier/fdc_model_runner.py                  collect gate, then 3 smoke steps, average, 8x4
  python tests/fdc/model_tier/fdc_model_runner.py --mode soak --load hot-chip --hot-chip 1,0
  python tests/fdc/model_tier/fdc_model_runner.py --only kimi-k3.1-l1:smoke --stage 4x4-subtorus
  python tests/fdc/model_tier/fdc_model_runner.py --co             collect gate only, no device opened

The collect step of every test with a selected step always runs: no device step starts on an id that does not
collect. Step 0, before the first device step: the fabric probe, then the chip map of the stage's process (the first
selected test opens the mesh and writes it). A physical hot target resolves to mesh coords from that map, and every
step's own chip map must equal it.

Exit codes: 0 every selected step PASS or WARN; 1 any step FAIL or HANG; 2 config/usage error or chip snapshot
failed.
"""

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.didt.runner.chips import Chip, by_dev, snapshot
from tests.didt.runner.checks import Status, collected_node_ids, missing_node_ids, read_tail
from tests.didt.runner.steps import REPO, TIMEOUT_RC, base_env, host, repo_commit, sh, triage_env
from tests.fdc.model_tier.config import HALVES, Config, ConfigError, load
from tests.fdc.model_tier.load_plan import STAGES, LoadPlanError, check_target, placement_rule, plan, resolve_hot
from tests.fdc.model_tier.status import Attempt, StepState, write
from tests.fdc.model_tier.verdict import Limits, classify

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.json"
DEFAULT_OUT = REPO / "generated" / "fdc_model"
MODES = ("collect", "smoke", "soak")
COLLECT_CMD = "pytest --collect-only -q -p no:benchmark"
GALAXY_CHIPS = 32
# SUBTORUS_4X4_ENV of models/demos/deepseek_v3_d_p/tests/attn_res/model/harness.py, copied: that module imports
# ttnn, and the runner must not. tests/test_runner.py fails when the two drift apart.
SUBTORUS_DEVICES = (2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31)
SUBTORUS_MGD = (
    "models/demos/deepseek_v3_d_p/experimental_descriptors/single_bh_galaxy_subtorus_xy4_graph_descriptor.textproto"
)
# As models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh: the half -> devices map is per galaxy, read from a
# binding the generator writes on an idle galaxy; top = rank 0, bottom = rank 1.
BINDING_CMD = "python3 models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4 --out"
BINDING_TIMEOUT_S = 600
FABRIC_TEST = "models/demos/deepseek_v3_d_p/tests/utils/test_fabric_availability.py::test_fabric_opens"
# Most to least wrapped: the first fabric the galaxy opens at 8x4 is the one its 8x4 steps run on.
FABRIC_ORDER = (
    ("xy", "FABRIC_2D_TORUS_XY"),
    ("x", "FABRIC_2D_TORUS_X"),
    ("y", "FABRIC_2D_TORUS_Y"),
    ("2d", "FABRIC_2D"),
)
FABRIC_TIMEOUT_S = 900
CHIP_MAP_TIMEOUT_S = 900
TRAY_HALF_MGD = "models/demos/common/prefill/runners/topology_configuration/single_4x4_sp1_mgd.textproto"


class UsageError(Exception):
    pass


@dataclass
class Load:
    pattern: str
    stage: str
    hot_bias: float
    seed: int
    half: str | None = None
    hot_chip: tuple | None = None
    hot_ubb: int | None = None
    hot_asic: tuple | None = None
    hot_tray: int | None = None
    hot_from: str | None = None
    # A physical target's mesh coords come from the step 0 chip map: the map of the process that opens the mesh.
    hot_mesh: list | None = None

    def header(self) -> dict:
        stage = STAGES[self.stage]
        out = {"pattern": self.pattern, "stage": self.stage, "sp_axis": stage.sp_axis}
        if self.half:
            out["half"] = self.half
        out["placement"] = placement_rule(stage)
        if self.hot_from:
            out["hot_from"] = self.hot_from
        for k in ("hot_chip", "hot_ubb", "hot_asic", "hot_tray"):
            if (v := getattr(self, k)) is not None:
                out[k] = list(v) if isinstance(v, tuple) else v
        if self.hot_mesh:
            out["hot_mesh"] = [list(m) for m in self.hot_mesh]
        return out

    def env(self) -> dict[str, str]:
        out = {"FDC_LOAD": self.pattern, "FDC_STAGE": self.stage, "FDC_HOT_BIAS": f"{self.hot_bias:g}"}
        out["FDC_SEED"] = str(self.seed)
        for k in ("hot_chip", "hot_ubb", "hot_asic", "hot_tray"):
            if (v := getattr(self, k)) is not None:
                out[f"FDC_{k.upper()}"] = ",".join(map(str, v)) if isinstance(v, tuple) else str(v)
        return out


def _keys(text: str) -> set[str]:
    return {k.strip() for k in text.split(",") if k.strip()}


def _pair(text: str) -> tuple[int, int]:
    try:
        a, b = (int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected two integers A,B, got {text!r}")
    return a, b


def step_keys(cfg: Config) -> list[str]:
    return [f"{t}:{m}" for m in MODES for t in cfg.data["tests"]]


def stage_devices(stage: str, half_devices: tuple[int, ...] | None = None) -> tuple[int, ...] | None:
    """Host device ids the stage's process opens, in its own device order; None: every chip. The tray half's come
    from the binding."""
    if stage == "4x4-subtorus":
        return SUBTORUS_DEVICES
    return tuple(sorted(half_devices)) if stage == "4x4" and half_devices else None


def stage_env(stage: str, half_devices: tuple[int, ...] | None = None) -> dict[str, str]:
    if stage == "4x4-subtorus":
        return {
            "TT_VISIBLE_DEVICES": ",".join(map(str, SUBTORUS_DEVICES)),
            "TT_MESH_GRAPH_DESC_PATH": str(REPO / SUBTORUS_MGD),
        }
    if stage == "4x4":
        return {
            "TT_VISIBLE_DEVICES": ",".join(map(str, half_devices)),
            "TT_MESH_GRAPH_DESC_PATH": str(REPO / TRAY_HALF_MGD),
        }
    return {}


def binding_devices(text: str, half: str) -> tuple[int, ...] | None:
    """TT_VISIBLE_DEVICES of the half's rank in a generated 4x4 binding; None when absent."""
    rank = HALVES.index(half)
    m = re.search(rf'\{{rank: {rank}, .*TT_VISIBLE_DEVICES: "([0-9,]+)"', text)
    return tuple(int(d) for d in m.group(1).split(",")) if m else None


def process_chips(chips: list[Chip], stage: str, half_devices: tuple[int, ...] | None = None) -> dict[int, Chip]:
    """Host identity by the device id the step's process sees: 0-15 over the narrowed set, which the process numbers
    in host device order whatever order the list is in."""
    host = by_dev(chips)
    devices = stage_devices(stage, half_devices)
    if devices is None:
        return host
    return {i: host[d] for i, d in enumerate(devices) if d in host}


def resolve_load(cfg: Config, a: argparse.Namespace, chips: list[Chip]) -> Load:
    stage = a.stage or cfg.data["stage"]
    half = (a.half or cfg.data["half"]) if stage == "4x4" else None
    if a.half and stage != "4x4":
        raise UsageError(f"--half {a.half}: only with --stage 4x4")
    c = cfg.data["load"]
    pattern = a.load or c["pattern"]
    targets = {"hot_chip": a.hot_chip, "hot_ubb": a.hot_ubb, "hot_asic": a.hot_asic, "hot_tray": a.hot_tray}
    if all(v is None for v in targets.values()):
        if pattern == "hot-chip":
            targets["hot_chip"] = tuple(c["hot_chip"])
        elif pattern == "hot-ubb":
            targets["hot_ubb"] = c["hot_ubb"]
    try:
        hot_from = check_target(pattern, STAGES[stage], **targets)
        hot_mesh = resolve_hot(pattern, STAGES[stage], **targets)[1] if hot_from == "mesh" else None
    except LoadPlanError as e:
        raise UsageError(str(e)) from e
    if hot_from == "physical":
        # The tray half's chips are known only after its binding is generated on device: check the whole host here.
        on_stage = process_chips(chips, stage).values()
        tray, asic = targets["hot_asic"] or (targets["hot_tray"], None)
        if not any(ch.tray == tray and asic in (None, ch.asic) for ch in on_stage):
            what = f"tray {tray}" + (f" asic {asic}" if asic else "")
            raise UsageError(f"{what} is not on the {stage} chips of this host")
    return Load(pattern, stage, c["hot_bias"], c["seed"], half, **targets, hot_from=hot_from, hot_mesh=hot_mesh)


def select(cfg: Config, mode: str, only: set[str], skip: set[str], co: bool = False) -> tuple[list[str], str]:
    """(selected step keys in run order, status.json mode). Collect steps of the selected tests are always in;
    co keeps only those."""
    keys = step_keys(cfg)
    if unknown := sorted((only | skip) - set(keys)):
        raise UsageError(f"unknown step keys: {', '.join(unknown)}; see --list")
    chosen = (only or {k for k in keys if k.endswith(f":{mode}")}) - skip
    if not chosen:
        raise UsageError("no steps selected: --only/--skip leave nothing to run")
    tests = {k.split(":")[0] for k in chosen}
    chosen = {f"{t}:collect" for t in tests} | (set() if co else chosen)
    modes = {k.split(":")[1] for k in chosen if not k.endswith(":collect")} or {"collect"}
    return [k for k in keys if k in chosen], (modes.pop() if len(modes) == 1 else "custom")


def run_dir_for(out: Path) -> Path:
    """UTC in the name, unlike didt_runner's local clock: runs on galaxies in different zones sort together."""
    base = out / f"LOG_{datetime.now(timezone.utc):%Y_%m_%d_%H_%M}_{host()}_{repo_commit()}"
    run_dir, n = base, 1
    while run_dir.exists():
        n += 1
        run_dir = base.with_name(f"{base.name}_{n}")
    run_dir.mkdir(parents=True)
    return run_dir


def fabric_results(log_text: str) -> dict[str, bool]:
    """Fabric name -> opened, from the probe's pytest -rA summary."""
    return {
        name: outcome == "PASSED"
        for outcome, name in re.findall(r"^(PASSED|FAILED|ERROR|SKIPPED) \S*test_fabric_opens\[(\w+)\]", log_text, re.M)
    }


def chip_map_problem(cmap, chips: int) -> str | None:
    """Why a chip map cannot name the stage's chips, else None."""
    if not isinstance(cmap, list):
        return "no chip_map.json"
    if len(cmap) != chips:
        return f"chip map has {len(cmap)} chips, the stage {chips}"
    if any(ch.get("tray") is None or ch.get("asic") is None for ch in cmap):
        return "chip map without host identity"
    return None


def chip_map_moved(cmap, ref: list) -> str | None:
    """Why a step's chip map is not step 0's, else None: a mesh coord must name the same chip in every process."""
    if not isinstance(cmap, list):
        return "no chip_map.json"
    chip = lambda ch: (ch.get("bdf"), ch.get("tray"), ch.get("asic"))  # noqa: E731
    got, want = {tuple(c["mesh"]): chip(c) for c in cmap}, {tuple(c["mesh"]): chip(c) for c in ref}
    moved = sorted(m for m in got.keys() | want.keys() if got.get(m) != want.get(m))
    if not moved:
        return None
    r, c = moved[0]
    return f"{len(moved)} mesh coords moved; ({r},{c}) was {want.get(moved[0])}, now {got.get(moved[0])}"


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def run_sh(cmd: str, log: Path, env: dict, cwd: Path, timeout: float | None) -> int:
    """steps.sh, plus the binding generator: steps.sh starts only pytest, tt-smi and gtests, and the generator is a
    script of this repo. It runs under this interpreter, in its own session like every other step."""
    if not cmd.startswith(BINDING_CMD + " "):
        return sh(cmd, log, env, cwd, timeout)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.Popen(
            [sys.executable, *shlex.split(cmd)[1:]],
            cwd=cwd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return p.wait(timeout=timeout)
        except BaseException as e:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            if not isinstance(e, subprocess.TimeoutExpired):
                raise
            f.write(f"\nTIMEOUT after {timeout:g} s\n")
            return TIMEOUT_RC


class Runner:
    def __init__(
        self, cfg: Config, run_dir: Path, chips: list[Chip], load_sel: Load, mode: str, shell=run_sh, snap=None
    ):
        self.cfg, self.run_dir, self.chips, self.load, self.shell, self.snap = (
            cfg,
            run_dir,
            chips,
            load_sel,
            shell,
            snap,
        )
        self.header = {
            "tool": "fdc_model_runner",
            "host": host(),
            "run": run_dir.name,
            "mode": mode,
            "commit": repo_commit(),
            "run_dir": str(run_dir),
            "config": {"path": str(cfg.path), "sha256": cfg.sha256},
            "chips": [c.as_dict() for c in chips],
            "load": load_sel.header(),
        }
        self.states: dict[str, StepState] = {}
        self.current: str | None = None
        self.half_devices: tuple[int, ...] | None = None
        self.fabric: str | None = None
        self.chip_map: list | None = None

    def save(self) -> None:
        write(self.run_dir / "status.json", self.header, list(self.states.values()), self.current)

    def note(self, line: str) -> None:
        line = f"{datetime.now():%H:%M:%S} {line}"
        print(line, flush=True)
        with open(self.run_dir / "run.log", "a") as f:
            f.write(line + "\n")

    def _collect(self, ids: list[str], log: Path) -> list[str]:
        self.shell(f"{COLLECT_CMD} {shlex.join(ids)}", log, base_env(), REPO, self.cfg.mode("collect")["timeout_s"])
        return collected_node_ids(read_tail(log)) if log.is_file() else []

    def _write_plan(self, test: str, d: Path) -> None:
        ld = self.load
        if ld.hot_from == "physical" and ld.hot_mesh is None:
            doc = {
                "test": test,
                **ld.header(),
                "note": "physical target: hot mesh coords come from the step 0 chip map",
            }
        else:
            doc = plan(
                test,
                ld.stage,
                ld.pattern,
                ld.hot_bias,
                hot_chip=ld.hot_chip,
                hot_ubb=ld.hot_ubb,
                hot_asic=ld.hot_asic,
                hot_tray=ld.hot_tray,
                chip_map=self.chip_map,
                steered_indexer=self.cfg.test(test)["indexer"] != "none",
            )
        (d / "load_plan.json").write_text(json.dumps(doc, indent=1))

    def collect(self, tests: list[str]) -> set[str]:
        """Tests whose id does not collect. pytest lists nothing once any id is missing, so a miss is collected
        again alone, and only a test that is genuinely stale fails."""
        start = time.time()
        ids = {t: self.cfg.test(t)["id"] for t in tests}
        gate = self.run_dir / "collect_gate.log"
        found = self._collect(list(ids.values()), gate)
        failed = set()
        for t, i in ids.items():
            a = self.states[f"{t}:collect"].first
            d = self.run_dir / f"{t}_collect"
            d.mkdir(exist_ok=True)
            a.log = str(gate)
            if missing_node_ids([i], found):
                a.log = str(d / "pytest.log")
                if missing_node_ids([i], self._collect([i], d / "pytest.log")):
                    failed.add(t)
            a.status, a.reason = (Status.FAIL, "collect failure") if t in failed else (Status.PASS, "collects")
            a.start, a.end = start, time.time()
            if t not in failed:
                self._write_plan(t, d)
        self.save()
        return failed

    def reset(self, d: Path) -> str | None:
        """None when a reset succeeded, else the log of the last try."""
        r = self.cfg.data["reset"]
        for n in range(1, r["tries"] + 1):
            log = d / ("reset.log" if n == 1 else f"reset.retry{n}.log")
            if self.shell(r["cmd"], log, base_env(), REPO, r["timeout_s"]) == 0:
                return None
        return str(log)

    def probe_fabric(self) -> None:
        """Every fabric at 8x4 on the whole galaxy, before any step narrows it; the first that opens runs 8x4."""
        d = self.run_dir / "fabric_probe"
        d.mkdir(exist_ok=True)
        if failed_log := self.reset(d):
            self.header["fabric"] = {"probe": "reset failed", "log": failed_log}
            self.note(f"fabric probe skipped: reset failed ({failed_log})")
            return
        ids = [f"{FABRIC_TEST}[{name}]" for _, name in FABRIC_ORDER]
        log = d / "pytest.log"
        env = {k: v for k, v in base_env().items() if k != "TT_MESH_GRAPH_DESC_PATH"}
        self.shell(f"pytest -rA --color=no {shlex.join(ids)}", log, env, REPO, FABRIC_TIMEOUT_S)
        found = fabric_results(read_tail(log) if log.is_file() else "")
        opens = {key: found.get(name) for key, name in FABRIC_ORDER}
        self.fabric = next((key for key, ok in opens.items() if ok), None)
        self.header["fabric"] = {"probe": "ran", "opens": opens, "chosen": self.fabric, "log": str(log)}
        self.note(f"fabric probe: {opens}; 8x4 runs on {self.fabric or 'nothing'}")

    def map_chips(self, test: str) -> None:
        """Step 0's chip map: `test` opens the stage's mesh as its steps will, writes the map and returns. A physical
        hot target becomes mesh coords here, before any test runs."""
        d = self.run_dir / "chip_map"
        d.mkdir(exist_ok=True)
        log = d / "pytest.log"
        probe = self.header.get("fabric", {})
        if self.load.stage == "8x4" and probe.get("probe") == "ran" and not self.fabric:
            why = "no fabric opens at 8x4"
        elif failed_log := self.reset(d):
            why, log = "reset failed", Path(failed_log)
        elif self.load.stage == "4x4" and (why := self.bind_half(d)):
            log = d / "binding.log"
        else:
            env = base_env() | stage_env(self.load.stage, self.half_devices) | self.load.env()
            env |= {"FDC_MODE": "map", "FDC_OUT": str(d)}
            if self.fabric and self.load.stage == "8x4":
                env["FDC_FABRIC"] = self.fabric
            self.shell(f"pytest {shlex.quote(self.cfg.test(test)['id'])}", log, env, REPO, CHIP_MAP_TIMEOUT_S)
            cmap = _read_json(d / "chip_map.json")
            why = chip_map_problem(cmap, STAGES[self.load.stage].chips)
        if why:
            self.header["chip_map"] = {"status": "failed", "reason": why, "log": str(log)}
            self.note(f"chip map: {why}")
            return
        self.chip_map = cmap
        self.header["chip_map"] = {"status": "ok", "log": str(log), "map": cmap}
        ld = self.load
        if ld.hot_from == "physical":
            try:
                ld.hot_mesh = resolve_hot(
                    ld.pattern, STAGES[ld.stage], hot_asic=ld.hot_asic, hot_tray=ld.hot_tray, chip_map=cmap
                )[1]
            except LoadPlanError as e:
                self.header["chip_map"]["reason"] = str(e)
                self.note(f"chip map: {e}")
                return
            self.header["load"] = ld.header()
        self.note(f"chip map: {len(cmap)} chips" + (f"; hot mesh {ld.hot_mesh}" if ld.hot_from == "physical" else ""))

    def bind_half(self, d: Path) -> str | None:
        """The tray half's devices from a binding generated now (after a reset: the generator opens the galaxy);
        None when they are known, else why not."""
        if self.half_devices:
            return None
        out, log = self.run_dir / "binding_4x4.yaml", d / "binding.log"
        rc = self.shell(f"{BINDING_CMD} {shlex.quote(str(out))}", log, base_env(), REPO, BINDING_TIMEOUT_S)
        text = out.read_text() if out.is_file() else ""
        self.half_devices = binding_devices(text, self.load.half)
        if self.half_devices is None:
            return f"no 4x4 binding for the {self.load.half} half (generator exit {rc}, log {log})"
        self.note(f"4x4 {self.load.half} half: TT_VISIBLE_DEVICES={','.join(map(str, self.half_devices))}")
        return None

    def limits(self, test: str, mode: str) -> Limits:
        m, th, t = self.cfg.mode(mode), self.cfg.data["thresholds"], self.cfg.test(test)
        return Limits(
            mode=mode,
            duration_s=m["duration_s"],
            timeout_s=m["timeout_s"],
            determinism_reps=m.get("determinism_reps", 0),
            # A test without a prefix has a CPU reference; one with a prefix is checked by determinism only.
            pcc_min=th["pcc_min"] if "prefix_tokens" not in t else None,
            hot_share_min=th["hot_share_min"],
            avg_max_over_mean=th["avg_max_over_mean"],
            pattern=self.load.pattern,
            hot_mesh=self.load.hot_mesh,
            indexer=t["indexer"],
            chips=STAGES[self.load.stage].chips,
        )

    def step_env(self, test: str, mode: str, d: Path) -> dict[str, str]:
        m, t = self.cfg.mode(mode), self.cfg.test(test)
        env = {"FDC_MODE": mode, "FDC_DURATION_S": str(m["duration_s"]), "FDC_OUT": str(d)}
        if "determinism_reps" in m:
            env["FDC_DETERMINISM_REPS"] = str(m["determinism_reps"])
        if "progress_s" in m:
            env["FDC_PROGRESS_S"] = str(m["progress_s"])
        env |= {"FDC_INDEXER": t["indexer"], "FDC_KV_CACHE_ROWS": str(self.cfg.data["kv_cache_rows"])}
        if "prefix_tokens" in t:
            env["FDC_PREFIX_TOKENS"] = str(t["prefix_tokens"])
        if self.fabric and self.load.stage == "8x4":
            env["FDC_FABRIC"] = self.fabric
        return env | self.load.env()

    def device_step(self, key: str) -> None:
        test, mode = key.split(":")
        a = self.states[key].first
        d = self.run_dir / f"{test}_{mode}"
        d.mkdir(exist_ok=True)
        a.status, a.start = Status.RUN, time.time()
        self.current = key
        self.save()
        self.note(f"{key} start -> {d}")
        try:
            self._device_step(test, mode, a, d)
        except Exception as e:
            a.status, a.reason, a.details, a.devices = Status.FAIL, f"{type(e).__name__}: {e}", [], []
        except BaseException:
            a.status, a.reason, a.end = Status.FAIL, "interrupted", time.time()
            self.note(f"{key} interrupted")
            raise
        a.end = time.time()
        self.note(f"{key} {a.status.value} {a.reason}")
        self.save()

    def _device_step(self, test: str, mode: str, a: Attempt, d: Path) -> None:
        if failed_log := self.reset(d):
            r = self.cfg.data["reset"]
            a.status, a.log, a.reason = Status.FAIL, failed_log, f"reset failed {r['tries']}x: {r['cmd']}"
            return
        chips = self.chips
        if self.snap and (now := self.snap()):
            # A reset can drop a chip off the bus and shift every later dev: join on the chips this step ran on.
            if {c.bdf for c in now} != {c.bdf for c in chips}:
                a.details.append(f"chip set changed after reset: {len(now)} chips, {len(chips)} at run start")
            chips = now
        probe = self.header.get("fabric", {})
        if self.load.stage == "8x4" and probe.get("probe") == "ran" and not self.fabric:
            a.status, a.reason, a.log = Status.FAIL, f"no fabric opens at 8x4: {probe['opens']}", probe["log"]
            return
        if self.load.stage == "4x4" and (why := self.bind_half(d)):
            a.status, a.reason, a.log = Status.FAIL, why, str(d / "binding.log")
            return
        if self.load.hot_from == "physical" and self.load.hot_mesh is None:
            cm = self.header.get("chip_map", {})
            a.status, a.log = Status.FAIL, cm.get("log", "")
            a.reason = f"physical hot target not resolved: {cm.get('reason', 'no step 0 chip map')}"
            return
        log, csv = d / "pytest.log", d / "crash_triage.csv"
        a.log = str(log)
        hang = SimpleNamespace(hang_secs=self.cfg.data["hang_secs"])
        env = (
            base_env()
            | stage_env(self.load.stage, self.half_devices)
            | triage_env(hang, csv)
            | self.step_env(test, mode, d)
        )
        lim = self.limits(test, mode)
        rc = self.shell(f"pytest {shlex.quote(self.cfg.test(test)['id'])}", log, env, REPO, lim.timeout_s)
        csv_text = csv.read_text(errors="replace") if csv.is_file() and csv.stat().st_size > 0 else None
        r, devices, metrics = classify(
            rc,
            read_tail(log) if log.is_file() else "",
            csv_text,
            _read_json(d / "load.json"),
            _read_json(d / "chip_map.json"),
            process_chips(chips, self.load.stage, self.half_devices),
            lim,
        )
        a.status, a.reason, a.details, a.devices, a.metrics = (
            r.status,
            r.reason,
            a.details + r.details,
            devices,
            metrics,
        )
        if self.chip_map and (moved := chip_map_moved(_read_json(d / "chip_map.json"), self.chip_map)):
            if a.status in (Status.FAIL, Status.HANG):
                a.details.append(f"chip map differs from step 0: {moved}")
            else:
                a.status, a.reason = Status.FAIL, f"chip map differs from step 0: {moved}"


def run(
    cfg: Config,
    run_dir: Path,
    chips: list[Chip],
    load_sel: Load,
    keys: list[str],
    mode: str,
    shell=run_sh,
    snap=None,
    fabric: str = "probe",
) -> int:
    """Selected steps in order; a FAIL or HANG never stops the next step. 1 when any selected step FAILed or HUNG."""
    r = Runner(cfg, run_dir, chips, load_sel, mode, shell, snap)
    for k in step_keys(cfg):
        r.states[k] = StepState(k, Attempt(Status.PENDING) if k in keys else Attempt(Status.SKIP, "by user"))
    r.save()
    collected = [k.split(":")[0] for k in keys if k.endswith(":collect")]
    failed = r.collect(collected)
    device_tests = [k.split(":")[0] for k in keys if not k.endswith(":collect") and k.split(":")[0] not in failed]
    if fabric != "probe":
        r.fabric, r.header["fabric"] = fabric, {"probe": "not run", "chosen": fabric}
    elif device_tests:
        r.probe_fabric()
    if device_tests:
        r.map_chips(device_tests[0])
        if r.load.hot_from == "physical" and r.load.hot_mesh is not None:
            for t in collected:
                if t not in failed:
                    r._write_plan(t, run_dir / f"{t}_collect")
    r.save()
    try:
        for k in keys:
            if k.endswith(":collect"):
                continue
            if k.split(":")[0] in failed:
                a = r.states[k].first
                a.status, a.reason = Status.SKIP, "collect failed"
                continue
            r.device_step(k)
    finally:
        r.current = None
        r.save()
    bad = [k for k in keys if r.states[k].first.status in (Status.FAIL, Status.HANG)]
    r.note(f"done: {len(keys) - len(bad)}/{len(keys)} steps passed" + (f"; failed {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fdc_model_runner.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: %(default)s")
    ap.add_argument("--mode", choices=MODES, default="smoke", help="steps of this mode, default: %(default)s")
    ap.add_argument("--only", default="", help="comma-separated step keys; overrides --mode")
    ap.add_argument("--skip", default="", help="comma-separated step keys to leave out")
    ap.add_argument("--list", action="store_true", help="print the steps and exit")
    ap.add_argument("--co", action="store_true", help="= --mode collect: collect gate only, no device opened")
    ap.add_argument("--load", choices=("average", "hot-chip", "hot-ubb"), help="default: config load.pattern")
    ap.add_argument("--hot-chip", type=_pair, metavar="R,C", help="hot mesh chip")
    ap.add_argument("--hot-asic", type=_pair, metavar="TRAY,ASIC", help="hot physical chip")
    ap.add_argument("--hot-ubb", type=int, metavar="U", help="hot UBB, mesh numbering")
    ap.add_argument("--hot-tray", type=int, metavar="TRAY", help="hot physical tray")
    ap.add_argument("--stage", choices=tuple(STAGES), help="default: config stage")
    ap.add_argument("--half", choices=HALVES, help="tray half of --stage 4x4, default: config half")
    ap.add_argument(
        "--fabric",
        choices=("probe", *(key for key, _ in FABRIC_ORDER)),
        default="probe",
        help="8x4 fabric; probe: the first of xy, x, y, 2d the galaxy opens. default: %(default)s",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="run dir parent, default: %(default)s")
    return ap


def main(argv: list[str], snap=snapshot) -> int:
    a = parser().parse_args(argv)
    try:
        cfg = load(a.config)
    except (ConfigError, OSError) as e:
        for line in getattr(e, "errors", [str(e)]):
            print(f"config: {line}", file=sys.stderr)
        return 2
    if a.list:
        for k in step_keys(cfg):
            t = cfg.test(k.split(":")[0])
            print(f"{k}\n  id:      {t['id']}\n  indexer: {t['indexer']}  prefix: {t.get('prefix_tokens', '-')}")
        return 0
    try:
        keys, mode = select(cfg, "collect" if a.co else a.mode, _keys(a.only), _keys(a.skip), a.co)
    except UsageError as e:
        print(e, file=sys.stderr)
        return 2
    chips = snap()
    if len(chips) != GALAXY_CHIPS:
        print(
            f"chip snapshot: {len(chips)} chips under /sys/class/tenstorrent, a galaxy has {GALAXY_CHIPS}",
            file=sys.stderr,
        )
        return 2
    try:
        load_sel = resolve_load(cfg, a, chips)
    except UsageError as e:
        print(e, file=sys.stderr)
        return 2
    run_dir = run_dir_for(a.out.resolve())
    print(f"run dir {run_dir}  ({len(chips)} chips)", flush=True)
    # SIGTERM / SIGHUP (closed ssh or tmux, scancel) take the Ctrl-C path: kill the workload, mark the step.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _interrupt)
    return run(cfg, run_dir, chips, load_sel, keys, mode, snap=snap, fabric=a.fabric)


def _interrupt(signum, frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
