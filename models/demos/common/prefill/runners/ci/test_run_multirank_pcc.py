# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Exercise the CI shell orchestration without MPI, model weights, or devices.

Run directly with ``python3 -m unittest discover -s
models/demos/common/prefill/runners/ci -p test_run_multirank_pcc.py``.
The actual shell harness runs with stub launchers; its inline verdict gate remains real.
"""

import contextlib
import importlib.util
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from models.demos.deepseek_v3_d_p.tt.kimi_k3.cache_layout import checkpoint_cache_key
from models.demos.deepseek_v3_d_p.utils.chunk_config import prefill_chunk_tokens

HARNESS = Path(__file__).with_name("run_multirank_pcc.sh")
REPO = HARNESS.resolve().parents[6]
MANIFESTS = "models/demos/deepseek_v3_d_p/tt/runners/manifests"
KV_BARS = "models/demos/common/prefill/runners/ci/kv_error_bars/mistral_large_4_sc1_4x4.json"
STUB = r"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

args = sys.argv[1:]
name = Path(sys.argv[0]).name
root = Path(os.environ["TEST_ROOT"])

def record(kind):
    # Named by the host-wide monotonic clock, so the test reads the records back in the order they were written.
    prefix = f"{time.monotonic_ns():020d}-"
    with tempfile.NamedTemporaryFile(mode="w", prefix=prefix, suffix=".json", dir=root / "records", delete=False) as f:
        selected_env = {key: value for key, value in os.environ.items()
                        if key.startswith(("PREFILL_", "GLM54_", "DFLASH_", "TEST_", "TT_MESH_", "TT_METAL_OPERATION_", "OMPI_COMM_WORLD_RANK"))}
        json.dump({"kind": kind, "args": args, "env": selected_env}, f)

def shell_command():
    index = args.index("bash")
    return subprocess.call(["bash", "-c", args[index + 2]], env=os.environ)

if name == "sleep":
    time.sleep(0.02)
elif name == "setsid":
    # A process group of its own, so the harness's group kill reaches the stub ranks.
    os.setsid()
    os.execvp(args[0], args)
elif name == "timeout":
    # Only `timeout N tail --pid=P -f /dev/null` (wait for the runner) is used; BSD tail has no --pid.
    pid_args = [arg for arg in args if arg.startswith("--pid=")]
    if args[1:2] != ["tail"] or not pid_args:
        os.execvp(args[1], args[1:])
    pid, deadline = int(pid_args[0].split("=", 1)[1]), time.monotonic() + float(args[0])
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            sys.exit(0)
        time.sleep(0.01)
    sys.exit(124)
elif name.startswith("mpirun"):
    record("mpi")
    if "--output-filename" in args:
        log = Path(args[args.index("--output-filename") + 1]) / "1" / "rank.0" / "stdout"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("stub rank log\n")
    os.environ["TEST_MPI_HOST"] = args[args.index("--host") + 1] if "--host" in args else ""
    os.environ["OMPI_COMM_WORLD_RANK"] = "0"
    os.environ["TEST_MPI_NP"] = args[args.index("-np") + 1] if "-np" in args else "1"
    # Placed by a rankfile instead: one rank per line, as mpirun counts them.
    map_by = args[args.index("--map-by") + 1] if "--map-by" in args else ""
    if map_by.startswith("rankfile:file="):
        wdir = Path(args[args.index("--wdir") + 1]) if "--wdir" in args else Path.cwd()
        os.environ["TEST_MPI_NP"] = str(len((wdir / map_by.split("=", 1)[1]).read_text().splitlines()))
    if "bash" in args:
        sys.exit(shell_command())
    index = next(i for i, arg in enumerate(args) if arg.endswith("python3"))
    sys.exit(subprocess.call(args[index:], env=os.environ))
elif args and args[0].endswith("ttrun.py"):
    record("runner_launch")
    mpi_args = args[args.index("--mpi-args") + 1].split() if "--mpi-args" in args else []
    if "--output-filename" in mpi_args:
        os.environ["TEST_RUNNER_LOGS"] = mpi_args[mpi_args.index("--output-filename") + 1]
    # Explicit bindings do not produce discovery artifacts in real tt-run.
    if "--rank-binding" not in args:
        # Phase 1: tt-run's own discovery mpirun, before it writes the rankfile and launches the ranks.
        time.sleep(float(os.environ.get("TEST_TTRUN_PHASE1_SECS", "0")))
        rankfile = Path.cwd() / "generated/ttrun/test/rankfile"
        rankfile.parent.mkdir(parents=True, exist_ok=True)
        if args[args.index("--mesh-graph-descriptor") + 1].endswith("4x4_sp1_mgd.textproto"):
            # Discovery picks its own ring start: rotate the given hosts, two meshes on each.
            hosts = args[args.index("--hosts") + 1].split(",")
            hosts = hosts[1:] + hosts[:1]
            ranks = [host for host in hosts for _ in range(2)]
            if os.environ.get("TEST_TTRUN_INTERLEAVE"):
                ranks = hosts + hosts
            lines = ["rank %d=%s slot=%d\n" % (i, host, ranks[:i].count(host)) for i, host in enumerate(ranks)]
            (rankfile.parent / "rank_bindings.yaml").write_text("rank_bindings: []\n")
        elif args[args.index("--mesh-graph-descriptor") + 1].endswith("sc1_4x4_rr_mgd.textproto"):
            # One mesh on one host.
            lines = ["rank 0=%s slot=0\n" % args[args.index("--hosts") + 1].split(",")[0]]
            (rankfile.parent / "rank_bindings.yaml").write_text("rank_bindings: []\n")
        elif args[args.index("--mesh-graph-descriptor") + 1].endswith("sc4_4x4_rr_mgd.textproto"):
            # Eight meshes: an in-Galaxy one on each host, then a seam one on it and the next host (12 ranks).
            hosts = args[args.index("--hosts") + 1].split(",")
            ranks = [r for i, h in enumerate(hosts) for r in (h, h, hosts[(i + 1) % len(hosts)])]
            lines = ["rank %d=%s slot=%d\n" % (i, host, ranks[:i].count(host)) for i, host in enumerate(ranks)]
            (rankfile.parent / "rank_bindings.yaml").write_text("rank_bindings: []\n")
        else:
            # One 8x4 mesh per host: four, or TEST_DISCOVERY_RANKS of them.
            lines = [
                "rank %d=worker%d slot=0\n" % (i, i) for i in range(int(os.environ.get("TEST_DISCOVERY_RANKS", "4")))
            ]
        rankfile.write_text("".join(lines))
    # tt-run forwards no PREFILL_* variable to its ranks: drop the caller's measurement knobs, so a knob reaches the
    # runner only if the launch exports it.
    for knob in ("PREFILL_PP_LAYER_COUNTS", "PREFILL_USE_TRACE", "PREFILL_INDEXER_CACHE_DTYPE"):
        os.environ.pop(knob, None)
    sys.exit(shell_command())
elif args and args[0].endswith("gen_pipeline_binding.py"):
    record("probe")
    out = Path(args[args.index("--out") + 1])
    out.parent.mkdir(parents=True, exist_ok=True)
    if "--layout" in args and args[args.index("--layout") + 1] == "4x4":
        # Distinct per host, so the test can tell which probe landed on which rank.
        host = int(os.environ["OMPI_COMM_WORLD_RANK"])
        halves = [list(range(16 * h + 100 * host, 16 * h + 100 * host + 16)) for h in (0, 1)]
        out.write_text("rank_bindings:\n" + "".join(
            "  - {rank: %d, mesh_id: %d, mesh_host_rank: 0, env_overrides: {TT_VISIBLE_DEVICES: \"%s\"}}\n"
            % (r, r, ",".join(map(str, ids))) for r, ids in enumerate(halves)))
    else:
        out.write_text("rank_bindings: []\n")
elif args[:1] == ["-m"] and args[1].endswith("prefill_runner"):
    record("runner")
    crash = os.environ.get("TEST_RUNNER_CRASH")
    if os.environ.get("TEST_RUNNER_HANDLED_TRACEBACK"):
        # A traceback the rank logged and recovered from (logger.exception): no uncaught-exception marker.
        log = Path(os.environ["TEST_RUNNER_LOGS"]) / "1" / "rank.1" / "stderr"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("Traceback (most recent call last):\nRuntimeError: retrying the D2D connect\n")
    if os.environ.get("TEST_RUNNER_SLOW_BRINGUP"):
        # Still in bringup, silently: no table, no traceback; only the harness's wait (or its kill) ends it.
        while True:
            time.sleep(0.05)
    if crash != "bringup":
        Path(os.environ["PREFILL_MIGRATION_TABLE_PATH"]).touch()
        # Every rank's entry into its request loop, which a perf-only leg waits for instead of the table. The
        # --output-filename layout is OpenMPI's: rank.N/stderr on some builds, flat <prefix>.<job>@1.N.err files on the
        # SC4 runners; "none" writes no rank log at all.
        layout = os.environ.get("TEST_RANKLOG_LAYOUT", "nested")
        for rank in range(int(os.environ.get("TEST_READY_RANKS", "4")) if layout != "none" else 0):
            if layout == "flat":
                log = Path(os.environ["TEST_RUNNER_LOGS"] + ".prterun-stub-2471@1.%d.err" % rank)
                log.parent.mkdir(parents=True, exist_ok=True)
                log.with_suffix(".out").write_text("stdout\n")
            else:
                log = Path(os.environ["TEST_RUNNER_LOGS"]) / "1" / ("rank.%d" % rank) / "stderr"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as f:
                f.write("[pp rank %d] setup complete, entering request loop\n" % rank)
                # The last rank's output check (output_check.py), when the leg asks for it: TEST_OUTPUT_CHECK picks
                # its verdict, "none" writes none.
                verdict = os.environ.get("TEST_OUTPUT_CHECK", "ok")
                last = int(os.environ.get("TEST_READY_RANKS", "4")) - 1
                if os.environ.get("PREFILL_CHECK_OUTPUT_FINITE") == "1" and rank == last and verdict != "none":
                    f.write("[pp rank %d] OUTPUT_FINITE_CHECK %s nonfinite_rows=0 rows=1\n" % (rank, verdict))
                if rank == 0:
                    f.write(os.environ.get("TEST_RUNNER_LOG", ""))
    if crash:
        # Rank 1's device times out: it leaves a traceback and an Inspector dump, then hangs in
        # teardown, as in run 40947298596. Only the watchdog's kill ends it. Mid-request, as there,
        # it waits for the producer first so the test does not race the producer's launch.
        deadline = time.monotonic() + 15
        while crash == "request" and not (root / "producer_started").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        log = Path(os.environ["TEST_RUNNER_LOGS"]) / "1" / "rank.1" / "stderr"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "Traceback (most recent call last):\nRuntimeError: TIMEOUT: device timeout\n"
            "PREFILL_UNCAUGHT_EXCEPTION: RuntimeError\n"
        )
        inspector = Path(os.environ["TT_METAL_HOME"]) / "generated" / "inspector"
        inspector.mkdir(parents=True, exist_ok=True)
        (inspector / "dispatch.yaml").write_text("stub inspector dump\n")
        while True:
            time.sleep(0.05)
    deadline = time.monotonic() + 15
    while not (root / "producer_done").exists():
        if time.monotonic() > deadline:
            sys.exit(99)
        time.sleep(0.01)
    if os.environ.get("TEST_RUNNER_HANDLED_TRACEBACK"):
        time.sleep(11)  # outlive one 10 s pass of the crash watchdog, so it has seen the traceback
    sys.exit(int(os.environ.get("TEST_RUNNER_RC", "0")))
elif args[:1] == ["-m"] and args[1].endswith("prefill_producer"):
    record("producer")
    if os.environ.get("PREFILL_PRODUCER_DRAIN_ACKS") == "1":
        # A perf-only leg's producer: no verdicts, it only feeds and drains.
        (root / "producer_done").touch()
        sys.exit(0)
    if os.environ.get("TEST_RUNNER_CRASH") or os.environ.get("TEST_PRODUCER_HANG"):
        # Blocked on layer completions that never come; exits only when its launcher is killed.
        (root / "producer_started").touch()
        parent = os.getppid()
        while os.getppid() == parent:
            time.sleep(0.05)
        sys.exit(143)
    verdict_dir = Path(os.environ["PREFILL_PCC_SUMMARY_DIR"])
    verdict_dir.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("TEST_VERDICT", "pass")
    # One mpirun launches every producer rank; this stub stands in for all of them.
    num_ranks = int(os.environ["TEST_MPI_NP"])
    last = num_ranks - 1
    threshold = float(os.environ["PREFILL_STANDALONE_CHUNKED_PCC"])
    for rank in range(num_ranks):
        if rank == last and mode == "missing":
            continue
        verdict = {"rank": rank, "ok": True, "min_pcc": 0.99, "threshold": threshold,
                   "slots_checked": 1, "per_cache": {"kvpe": 0.99}}
        if str(rank) in os.environ.get("TEST_MTP_RANKS", "").split(","):
            verdict["per_cache"]["mtp0.kvpe"] = 0.99
        if rank == last:
            if mode == "false":
                verdict["ok"] = False
            elif mode == "truthy":
                verdict["ok"] = "yes"
            elif mode == "empty":
                verdict["slots_checked"] = 0
                verdict["per_cache"] = {}
            elif mode == "nan":
                verdict["min_pcc"] = float("nan")
                verdict["per_cache"]["kvpe"] = float("nan")
        bars = os.environ.get("PREFILL_KV_ERROR_BARS")
        kv_mode = os.environ.get("TEST_KV_BARS", "met")
        if bars:
            # Each rank scores its share of the bar file's layers, as the real producer does.
            layers = sorted(int(layer) for layer in json.load(open(bars))["layers"])
            share = layers[rank * len(layers) // num_ranks:(rank + 1) * len(layers) // num_ranks]
            if rank == last and kv_mode == "short":
                share = share[:-1]
            verdict["kv_error_bars"] = {"file": bars, "layers": share, "failures": []}
            if rank == last and kv_mode == "breached":
                verdict["ok"] = False
                verdict["kv_error_bars"]["failures"] = ["layer 66 nope NRMSE 0.25000 > 0.2473"]
            elif rank == last and kv_mode == "other_file":
                verdict["kv_error_bars"]["file"] = "/elsewhere.json"
            elif rank == last and kv_mode == "absent":
                del verdict["kv_error_bars"]
        filename_rank = num_ranks if rank == last and mode == "wrong_rank" else rank
        (verdict_dir / ("rank%d.json" % filename_rank)).write_text(json.dumps(verdict))
    if os.environ.get("PREFILL_DFLASH_PCC"):
        print("[producer] kv_cache_pcc_complete min_dflash_pcc=0.98", flush=True)
    (root / "producer_done").touch()
elif args and args[0].endswith("summarize_ci_run.py") and ("--ready-ranks" in args or "--output-check" in args):
    # The launcher's readiness check and the perf-only output gate run the real lookup.
    os.execv(os.environ["TEST_REAL_PYTHON"], [os.environ["TEST_REAL_PYTHON"], *args])
elif args and args[0].endswith("summarize_ci_run.py"):
    record("summary")
    if os.environ.get("TEST_TPS"):
        summary_name = args[args.index("--summary-name") + 1]
        out = Path(os.environ["PREFILL_SUMMARIES"]) / "perf_json"
        out.mkdir(parents=True, exist_ok=True)
        (out / ("%s.json" % summary_name)).write_text(json.dumps({
            "chunk_index": {"@5k": 0, "@55k": 10},
            "throughput_tok_s": {"@5k": 37234.8, "@55k": float(os.environ["TEST_TPS"])},
        }))
elif args and args[0].endswith("check_table_configs.py"):
    record("dflash_table_check")
elif args and args[0].endswith("plot_pipeline_trace.py"):
    pass
elif args == ["-c", "import matplotlib"]:
    pass
else:
    os.execv(os.environ["TEST_REAL_PYTHON"], [os.environ["TEST_REAL_PYTHON"], *args])
"""


class MultirankPccHarnessTests(unittest.TestCase):
    def run_harness(
        self,
        model,
        *,
        verdict="pass",
        runner_rc=0,
        missing_cache=False,
        hosts=None,
        config=None,
        extra_env=None,
        args=(),
    ):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "records").mkdir()
        bin_dir = root / "bin"
        bin_dir.mkdir()
        # setsid and timeout stand in for the Linux tools so the harness also runs on macOS.
        for name in ("python3", "mpirun", "mpirun-ulfm", "sleep", "setsid", "timeout"):
            executable = bin_dir / name
            executable.write_text(f"#!{sys.executable}\n" + STUB)
            executable.chmod(0o755)
        metal = root / "metal"
        metal.mkdir()
        wrapper = metal / "build/tools/scaleout/tt-run-rank"  # runs the producer as `tt-run-rank -- python3 ...`
        wrapper.parent.mkdir(parents=True)
        wrapper.write_text('#!/bin/sh\nshift\nexec "$@"\n')
        wrapper.chmod(0o755)
        mgd_dir = metal / "models/demos/common/prefill/runners/topology_configuration/ci"
        mgd_dir.mkdir(parents=True)
        for system in ("sc1", "sc4"):
            (mgd_dir / f"{system}_mgd.textproto").touch()
        manifest_dir = metal / "models/demos/deepseek_v3_d_p/tt/runners/manifests"
        manifest_dir.mkdir(parents=True)
        # Kimi-K3's, Kimi-K3.1's and GLM-5.3's layouts are their manifests', so the harness reads the real ones.
        for name in (
            "kimi_k3.json",
            "kimi_k3_packed.json",
            "kimi_k3_1.json",
            "kimi_k3_1_packed.json",
            "kimi_k3_1_dflash.json",
            "kimi_k3_1_dflash_packed.json",
            "kimi_k3_1_dflash_packed4.json",
            "glm53.json",
            "glm53_4x4.json",
            "glm53_4x4_packed.json",
            "glm53_mtp_kv_share.json",
            "glm53_mtp_kv_share_packed.json",
            "glm54.json",
            "glm54_mtp_kv_share.json",
            "glm54_mtp_kv_share_media.json",
            "mistral_large_4_4x4.json",
            "mistral_5_flash_4x4.json",
            "mistral_5_flash_4x4_packed.json",
        ):
            shutil.copyfile(REPO / MANIFESTS / name, manifest_dir / name)
        kv_bars = metal / KV_BARS
        kv_bars.parent.mkdir(parents=True)
        shutil.copyfile(REPO / KV_BARS, kv_bars)
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
        # The Kimi caches are keyed by this checkpoint's index.
        (checkpoint / "model.safetensors.index.json").write_text("{}")
        self.checkpoint = checkpoint
        self.root = str(root)
        cache = root / "cache"
        if not missing_cache:
            # Only the caches for SP on mesh axis 0: the Kimi ones under the checkpoint, at TP axis 1; GLM's and
            # Mistral-Large-4's by mesh key. A launch that probed the other axis's directory would find none.
            for kimi in ("kimi_k3", "kimi_k3_1"):
                kimi_cache = cache / f"{kimi}_bh_16dev" / checkpoint_cache_key(checkpoint, (4, 4), 1)
                kimi_cache.mkdir(parents=True)
                (kimi_cache / "layer_0.tensorbin").touch()
            (cache / "glm_5_3_bh_16dev" / "4x4").mkdir(parents=True)
            (cache / "glm_5_3_bh_16dev" / "4x4" / "layer_0.tensorbin").touch()
            (cache / "mistral_large_4_bh_16dev/4x4").mkdir(parents=True)
            (cache / "mistral_large_4_bh_16dev/4x4/layer_0.tensorbin").touch()
            flash = cache / "mistral_5_flash/4x4_sp0"
            flash.mkdir(parents=True)
            (flash / "identity.json").touch()
        golden = root / "golden"
        (checkpoint / "params.json").touch()
        golden.mkdir()
        if model == "mistral_5_flash":
            n = 1044480 if config == "sc1_4x4_perf" else 7680
            (golden / "metadata.json").write_text('{"token_ids":[' + "0," * (n - 1) + "0]}")
            (golden / "manifest.json").touch()
        harness = metal / "run_multirank_pcc.sh"
        shutil.copyfile(HARNESS, harness)
        perf_gate = metal / "models/demos/common/prefill/runners/ci/perf_gate.py"
        perf_gate.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HARNESS.with_name("perf_gate.py"), perf_gate)
        shutil.copyfile(HARNESS.with_name("summarize_ci_run.py"), perf_gate.with_name("summarize_ci_run.py"))
        ci_failure = metal / "models/common/ci_failure.py"
        ci_failure.parent.mkdir(parents=True)
        shutil.copyfile(HARNESS.parents[6] / "tt_py_test_utils_common/ci_failure.py", ci_failure)
        # Each host's pre-launch probe keys the Kimi 4x4 cache with it, from TT_METAL_HOME.
        cache_layout = metal / "models/demos/deepseek_v3_d_p/tt/kimi_k3/cache_layout.py"
        cache_layout.parent.mkdir(parents=True)
        shutil.copyfile(REPO / "models/demos/deepseek_v3_d_p/tt/kimi_k3/cache_layout.py", cache_layout)
        # The 4x4 legs hand tt-run these descriptors.
        for path in (
            "models/demos/common/prefill/runners/topology_configuration/pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto",
            "models/demos/common/prefill/runners/topology_configuration/ci/sc4_4x4_sp1_mgd.textproto",
            "models/demos/common/prefill/runners/topology_configuration/ci/sc1_4x4_rr_mgd.textproto",
            "models/demos/common/prefill/runners/topology_configuration/ci/sc4_4x4_rr_mgd.textproto",
        ):
            (metal / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / path, metal / path)
        ttrun_dir = root / "ttop"
        ttrun_dir.mkdir()
        if hosts is None:
            hosts = [f"worker{i}" for i in range(4)]
        (ttrun_dir / "hostfile").write_text("\n".join(hosts) + "\n")
        env = {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "TT_METAL_HOME": str(metal),
            "PREFILL_SUMMARIES": str(root / "prefill_summaries"),
            "TTRUN_DIR": str(ttrun_dir),
            "PREFILL_HF_MODEL": str(checkpoint),
            "PREFILL_TTNN_CACHE": str(cache),
            "PREFILL_TRACE_DIR": str(golden),
            "TEST_ROOT": str(root),
            "TEST_REAL_PYTHON": sys.executable,
            "TEST_VERDICT": verdict,
            "TEST_RUNNER_RC": str(runner_rc),
        }
        # K3.1, GLM-5.4 and every variant demand a throughput measurement (PREFILL_REQUIRE_TPS defaults to 1 for them),
        # so their runs report one unless a test says otherwise.
        if model in ("kimi_k3_1", "glm54") or "--variant" in args:
            env["TEST_TPS"] = "1000"
        # The harness has no perf_baselines.json, so K3's, K3.1's and GLM-5.3's legs (which fail without a baseline)
        # are run without that requirement unless a test asks for it.
        env["PREFILL_REQUIRE_BASELINE"] = "0"
        env.update(extra_env or {})
        # A None value unsets the variable, so a test can run the script's own default.
        env = {key: value for key, value in env.items() if value is not None}
        command = ["bash", str(harness), model]
        if config is not None:
            command.append(config)
        command.extend(args)
        result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)
        records = [json.loads(path.read_text()) for path in sorted((root / "records").glob("*.json"))]
        return result, records

    def one_record(self, records, kind):
        matches = [record for record in records if record["kind"] == kind]
        self.assertEqual(len(matches), 1, (kind, records))
        return matches[0]

    def test_flash_4x4_prefix_and_perf(self):
        manifests = REPO / MANIFESTS
        serial = json.loads((manifests / "mistral_5_flash_4x4.json").read_text())["env"]
        packed_profile = json.loads((manifests / "mistral_5_flash_4x4_packed.json").read_text())["env"]
        self.assertEqual(
            packed_profile, {**serial, "PREFILL_NUM_USERS": "77", "PREFILL_FORWARD_TOKENS_BUDGET": "10240"}
        )
        self.assertEqual(serial["PREFILL_CHUNK_SIZE"], "2560")
        self.assertEqual(serial["PREFILL_LAYER_ACK_D2H"], "1")
        self.assertEqual(serial["TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES"], "0")
        self.assertEqual(serial["PREFILL_FABRIC_MODE"], "2d_torus_x")
        self.assertEqual(serial["PREFILL_PP_LAYER_COUNTS"], "26,26")
        for config in ("sc1_4x4", "sc1_4x4_perf"):
            perf = config.endswith("_perf")
            for packed, users in ((False, None), (True, None), (True, "2")):
                with self.subTest(config=config, packed=packed, users=users):
                    result, records = self.run_harness(
                        "mistral_5_flash",
                        config=config,
                        hosts=self.SC4_HOSTS[:1],
                        args=("--variant", "packed") if packed else (),
                        extra_env={
                            "TEST_TPS": "1000" if perf else "",
                            "TEST_READY_RANKS": "2",
                            "PREFILL_NUM_USERS": users,
                            "PREFILL_REQUIRE_BASELINE": "0" if perf else None,
                        },
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    runner = self.one_record(records, "runner")["env"]
                    producer = self.one_record(records, "producer")["env"]
                    suffix = "_packed" if packed else ""
                    self.assertTrue(runner["PREFILL_MANIFEST"].endswith(f"/mistral_5_flash_4x4{suffix}.json"))
                    self.assertEqual(runner["PREFILL_TTNN_CACHE"], f"{self.root}/cache")
                    self.assertEqual(producer["PREFILL_TRACE_DIR"], f"{self.root}/golden")
                    self.assertEqual(runner["PREFILL_TRACE_DIR"], producer["PREFILL_TRACE_DIR"])
                    self.assertEqual(producer["PREFILL_PRODUCER_MANIFEST"], runner["PREFILL_MANIFEST"])
                    self.assertEqual(runner["PREFILL_MAX_SEQ_LEN"], "1064960")
                    self.assertEqual(runner["PREFILL_NUM_USERS"], users or ("77" if packed else "78"))
                    self.assertEqual(producer["PREFILL_NUM_USERS"], "1")
                    self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], "408" if perf else "3")
                    self.assertEqual(producer["PREFILL_PRODUCER_CHECK_PCC"], "0" if perf else "1")
                    if perf:
                        self.assertEqual(runner["PREFILL_CHECK_OUTPUT_FINITE"], "1")
                    else:
                        self.assertNotIn("PREFILL_PCC_GOLDEN_LEN", producer)
                        self.assertEqual(producer["PREFILL_STANDALONE_CHUNKED_PCC"], "0.99")

    def test_missing_flash_recording_fails_on_worker_before_launch(self):
        result, records = self.run_harness(
            "mistral_5_flash",
            config="sc1_4x4",
            hosts=self.SC4_HOSTS[:1],
            extra_env={"PREFILL_TRACE_DIR": "/missing/flash reference"},
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing mistral_5_flash input /missing/flash reference/metadata.json", result.stderr)
        self.assertFalse(any(r["kind"] == "runner" for r in records))

    def test_flash_perf_rejects_a_repeated_token_pool(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "metadata.json").write_text('{"token_ids":[1,2]}')
            result, records = self.run_harness(
                "mistral_5_flash",
                config="sc1_4x4_perf",
                hosts=self.SC4_HOSTS[:1],
                extra_env={"PREFILL_TRACE_DIR": folder},
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected 1044480 Flash token IDs, found 2", result.stderr)
        self.assertFalse(any(r["kind"] == "runner" for r in records))

    def test_ml4_gates_every_layers_kv_error_bars_and_no_other_leg_sets_them(self):
        result, records = self.run_harness("mistral_large_4", config="sc1_4x4", hosts=self.SC4_HOSTS[:1])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        producer = self.one_record(records, "producer")["env"]
        runner = self.one_record(records, "runner")["env"]
        self.assertEqual((runner["PREFILL_MAX_SEQ_LEN"], runner["PREFILL_NUM_USERS"]), ("1064960", "5"))
        self.assertEqual(producer["PREFILL_NUM_USERS"], "1")
        self.assertEqual(producer["PREFILL_KV_ERROR_BARS"], f"{self.root}/metal/{KV_BARS}")
        self.assertEqual(producer["PREFILL_STANDALONE_CHUNKED_PCC"], "0.97")
        self.assertIn(
            "PCC GATE PASS: 2/2 ranks ok, all caches >= threshold, KV error bars met on 72 layers", result.stdout
        )
        # Every other leg resolves no bars, so its producer and its gate (whose PASS line is unchanged) gate PCC alone.
        for model, config, hosts in (
            ("glm53", "sc4", None),
            ("glm53", "sc1_4x4", self.SC4_HOSTS[:1]),
            ("kimi_k3", "sc1", self.SC4_HOSTS[:1]),
            ("kimi_k3_1", "sc1", self.SC4_HOSTS[:1]),
        ):
            with self.subTest(model=model, config=config):
                result, records = self.run_harness(model, config=config, hosts=hosts)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("PREFILL_KV_ERROR_BARS", self.one_record(records, "producer")["env"])
                self.assertRegex(result.stdout, r"PCC GATE PASS: \d+/\d+ ranks ok, all caches >= threshold\n")

    def test_ml4_bf16_kv_fallback_reaches_every_runner_rank(self):
        """The on-demand check of the bf16 KV fallback is this leg run with
        PREFILL_SCALED_FP8_KV_CACHE=0: tt-run forwards no PREFILL_*, so the launch must export it to each rank."""
        result, records = self.run_harness(
            "mistral_large_4",
            config="sc1_4x4",
            hosts=self.SC4_HOSTS[:1],
            extra_env={"PREFILL_SCALED_FP8_KV_CACHE": "0"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # (the harness's ranks inherit the caller's env; tt-run's do not: the launch is what must carry it)
        launch = " ".join(self.one_record(records, "runner_launch")["args"])
        self.assertIn("export PREFILL_SCALED_FP8_KV_CACHE=0;", launch)
        self.assertEqual(self.one_record(records, "runner")["env"]["PREFILL_NUM_USERS"], "1")

    def test_ml4_scaled_fp8_respects_explicit_slot_override(self):
        result, records = self.run_harness(
            "mistral_large_4",
            config="sc1_4x4",
            hosts=self.SC4_HOSTS[:1],
            extra_env={"PREFILL_NUM_USERS": "2"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.one_record(records, "runner")["env"]["PREFILL_NUM_USERS"], "2")
        self.assertEqual(self.one_record(records, "producer")["env"]["PREFILL_NUM_USERS"], "1")

    def test_ml4_kv_error_bars_fail_the_gate_when_breached_unechoed_or_short(self):
        reasons = {
            "breached": "KV error bars breached: ['layer 66 nope NRMSE 0.25000 > 0.2473']",
            "other_file": "kv_error_bars does not echo",
            "absent": "kv_error_bars does not echo",
            "short": "the ranks scored KV error bars on layers",
        }
        for mode, reason in reasons.items():
            with self.subTest(mode=mode):
                result, _ = self.run_harness(
                    "mistral_large_4", config="sc1_4x4", hosts=self.SC4_HOSTS[:1], extra_env={"TEST_KV_BARS": mode}
                )
                output = result.stdout + result.stderr
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn("PCC GATE FAIL", output)
                self.assertIn(reason, output)

    def test_existing_models_use_discovery_and_four_hosts(self):
        for model, config in (("glm53", "sc4"),):
            with self.subTest(model=model):
                result, records = self.run_harness(model, config=config)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                launch = self.one_record(records, "runner_launch")["args"]
                self.assertIn("--mesh-graph-descriptor", launch)
                self.assertIn("--hosts", launch)
                self.assertNotIn("--rank-binding", launch)
                self.assertFalse([record for record in records if record["kind"] == "probe"])
                producer = self.one_record(records, "producer")["env"]
                self.assertEqual(producer["TEST_MPI_HOST"], "worker0:1,worker1:1,worker2:1,worker3:1")
                expected_length = 1064960
                self.assertEqual(producer["PREFILL_MAX_SEQ_LEN"], str(expected_length))
                # The request can be shorter than the window: GLM-5.3 sends 1044480 of its 1064960.
                request_len = 1044480
                self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], str(request_len // prefill_chunk_tokens()))

    def test_glm53_sc1_window_preserves_model_defaults(self):
        result, records = self.run_harness("glm53", config="sc1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.one_record(records, "runner")["env"]["PREFILL_NUM_USERS"], "1")
        self.assertEqual(self.one_record(records, "producer")["env"]["PREFILL_MAX_SEQ_LEN"], "1064960")

    def test_perf_gate_fails_when_no_throughput_was_measured(self):
        result, _ = self.run_harness("glm53", extra_env={"PREFILL_EXPECTED_TPS": "17000"})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE FAIL", result.stdout + result.stderr)

    def test_perf_gate_requires_a_measurement_before_a_baseline_exists(self):
        result, _ = self.run_harness("glm53", extra_env={"PREFILL_REQUIRE_TPS": "1"})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE FAIL", result.stdout + result.stderr)

    def test_kimi_k3_1_requires_a_measurement_before_a_baseline_exists(self):
        # No kimi_k3_1 baseline yet: without the requirement a leg that measured nothing would pass green.
        result, _ = self.run_harness("kimi_k3_1", hosts=self.SC4_HOSTS, extra_env={"TEST_TPS": ""})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE FAIL", result.stdout + result.stderr)
        result, _ = self.run_harness("kimi_k3_1", hosts=self.SC4_HOSTS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_perf_gate_reads_the_deepest_probe(self):
        # Shallow probes run faster; gating the wrong one would hide a full-context regression.
        result, _ = self.run_harness("glm53", extra_env={"TEST_TPS": "23689", "PREFILL_EXPECTED_TPS": "23689"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE @55k", result.stdout)

    def test_perf_gate_still_verifies_pcc(self):
        # Multi-rank producers refuse PREFILL_PRODUCER_CHECK_PCC=0: ranks 1..N are validators.
        _, records = self.run_harness("glm53", extra_env={"PREFILL_REQUIRE_TPS": "1"})
        self.assertEqual(self.one_record(records, "producer")["env"]["PREFILL_PRODUCER_CHECK_PCC"], "1")

    def test_perf_gate_passes_within_margin(self):
        result, _ = self.run_harness("glm53", extra_env={"TEST_TPS": "17000", "PREFILL_EXPECTED_TPS": "17500"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE PASS", result.stdout)
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_perf_gate_fails_outside_margin(self):
        result, _ = self.run_harness(
            "glm53", extra_env={"TEST_TPS": "10000", "PREFILL_EXPECTED_TPS": "17000", "GITHUB_ACTIONS": "true"}
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("::error title=Prefill perf gate::TPS GATE FAIL", result.stdout)
        # Log summaries read the tail: the failed gate must come after the rank-log dump.
        tail = result.stdout.rsplit("==================== gate verdicts ====================", 1)
        self.assertEqual(len(tail), 2, result.stdout)
        self.assertIn("ranklog tails", tail[0])
        self.assertIn("TPS GATE FAIL", tail[1])
        self.assertNotIn("ranklog tails", tail[1])

    def test_perf_gate_reports_when_no_baseline_is_set(self):
        # The state the CI leg ships in: measure and print, do not compare.
        result, _ = self.run_harness("glm53", extra_env={"TEST_TPS": "17000", "PREFILL_REQUIRE_TPS": "1"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS: 17,000 tok/s @55k", result.stdout)
        self.assertIn("reporting, not gating", result.stdout)

    def test_perf_knobs_absent_leaves_pcc_gating_untouched(self):
        result, _ = self.run_harness("glm53")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("TPS GATE", result.stdout + result.stderr)

    def test_incomplete_or_invalid_verdicts_fail(self):
        # The expected reason is asserted, not just the failure: every one of these would also fail
        # for the wrong reason if a clause were dropped, and the gate names the clause that tripped.
        reasons = {
            "missing": "expected exactly ranks 0..3",
            "false": "ok is not literally true",
            "truthy": "ok is not literally true",
            "empty": "slots_checked is not",
            "nan": "non-finite",
            "wrong_rank": "expected exactly ranks 0..3",
        }
        for verdict, reason in reasons.items():
            with self.subTest(verdict=verdict):
                result, records = self.run_harness("glm53", verdict=verdict)
                self.one_record(records, "producer")
                output = result.stdout + result.stderr
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn("PCC GATE FAIL", output)
                self.assertIn(reason, output)

    SC4_HOSTS = ["c07u08", "c07u02", "c08u02", "c08u08"]

    # Kimi-K3 and Kimi-K3.1 share the launcher's layout handling; they differ in the request and the slot counts.
    KIMI_REQUEST_LEN = {"kimi_k3": 1049600, "kimi_k3_1": 1049600}
    KIMI_4X4_USERS = {"kimi_k3": "127", "kimi_k3_1": "103"}
    # Packed holds more per forward (four chunks), so it fits fewer slots than the one-chunk run, not just one fewer.
    KIMI_PACKED_USERS = {"kimi_k3": "110", "kimi_k3_1": "93"}
    KIMI_8X4_USERS = {"kimi_k3": "100", "kimi_k3_1": "79"}

    def kimi_4x4_cache(self, model):
        """The [4,4] cache of the checkpoint for SP on mesh axis 0, so at TP axis 1 (KimiK3Adapter.weight_cache_key),
        below the cache root."""
        return f"/cache/{model}_bh_16dev/{checkpoint_cache_key(self.checkpoint, (4, 4), 1)}"

    def assert_kimi_4x4_cache_check(self, result, records, model):
        """The pre-launch probe checks the model's own [4,4] cache under PREFILL_TTNN_CACHE, and the runner reads that
        same root. The host resolves the key itself: the launcher reads nothing on Weka."""
        checks = [r for r in records if r["kind"] == "mpi" and "no 4x4 weight cache" in r["args"][-1]]
        self.assertEqual(len(checks), 1, records)
        self.assertIn("python3 -m models.demos.deepseek_v3_d_p.tt.kimi_k3.cache_layout", checks[0]["args"][-1])
        self.assertIn(f"4x4 weight cache {self.root}{self.kimi_4x4_cache(model)}", result.stdout)
        self.assertTrue(self.one_record(records, "runner")["env"]["PREFILL_TTNN_CACHE"].endswith("/cache"))

    def test_kimi_sc4_is_eight_4x4_stages_from_the_manifest(self):
        for model in ("kimi_k3", "kimi_k3_1"):
            with self.subTest(model=model):
                self._check_kimi_sc4(model)

    def _check_kimi_sc4(self, model):
        result, records = self.run_harness(model, hosts=self.SC4_HOSTS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse([record for record in records if record["kind"] == "probe"])
        launch = self.one_record(records, "runner_launch")["args"]
        self.assertNotIn("--rank-binding", launch)
        self.assertIn("--force-rediscovery", launch)
        self.assertTrue(launch[launch.index("--mesh-graph-descriptor") + 1].endswith("ci/sc4_4x4_sp1_mgd.textproto"))
        self.assertEqual(launch[launch.index("--hosts") + 1], ",".join(self.SC4_HOSTS))
        runner = self.one_record(records, "runner")["env"]
        # The stage shape is the manifest's, which the runner applies itself: the launcher exports none of it.
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith(f"manifests/{model}.json"))
        for key in ("PREFILL_SP", "PREFILL_TP", "PREFILL_NUM_USERS"):
            self.assertNotIn(key, runner, key)
        self.assert_kimi_4x4_cache_check(result, records, model)
        producer = self.one_record(records, "producer")["env"]
        self.assertTrue(producer["PREFILL_PRODUCER_MANIFEST"].endswith(f"manifests/{model}.json"))
        # The manifest's 2560-token chunk (640 tokens per chip), and the request in those chunks.
        self.assertEqual(producer["PREFILL_CHUNK_SIZE"], "2560")
        self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], str(self.KIMI_REQUEST_LEN[model] // 2560))
        self.assertEqual(runner["PREFILL_MIGRATION_DEVICE_MAP_PATH"], producer["PREFILL_MIGRATION_DEVICE_MAP_PATH"])
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_kimi_k3_4x4_producers_follow_the_discovered_ring(self):
        result, records = self.run_harness("kimi_k3", hosts=self.SC4_HOSTS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        producer_mpi = [r for r in records if r["kind"] == "mpi" and "prefill_producer" in r["args"][-1]]
        self.assertEqual(len(producer_mpi), 1)
        mpi_args = producer_mpi[0]["args"]
        self.assertEqual(mpi_args[mpi_args.index("-np") + 1], "8")
        # The stub's discovery starts the ring at the hostfile's second host.
        self.assertEqual(mpi_args[mpi_args.index("--host") + 1], "c07u02:2,c08u02:2,c08u08:2,c07u08:2")
        self.assertIn("--map-by", mpi_args)

    def test_kimi_sc1_is_sc4s_first_two_4x4_stages_on_one_galaxy(self):
        for model in ("kimi_k3", "kimi_k3_1"):
            with self.subTest(model=model):
                self._check_kimi_sc1(model)

    def _check_kimi_sc1(self, model):
        result, records = self.run_harness(model, config="sc1", hosts=self.SC4_HOSTS[:1])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        launch = self.one_record(records, "runner_launch")["args"]
        self.assertTrue(
            launch[launch.index("--mesh-graph-descriptor") + 1].endswith(
                "topology_configuration/pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto"
            )
        )
        runner = self.one_record(records, "runner")["env"]
        # 24 layers, 12 per tray half, at sc4's slot count.
        self.assertEqual(runner["PREFILL_NUM_LAYERS"], "24")
        self.assertEqual(runner["PREFILL_NUM_USERS"], self.KIMI_4X4_USERS[model])
        self.assert_kimi_4x4_cache_check(result, records, model)
        producer_mpi = [r for r in records if r["kind"] == "mpi" and "prefill_producer" in r["args"][-1]]
        mpi_args = producer_mpi[0]["args"]
        self.assertEqual(mpi_args[mpi_args.index("-np") + 1], "2")
        self.assertEqual(mpi_args[mpi_args.index("--host") + 1], "c07u08:2")
        producer = self.one_record(records, "producer")["env"]
        self.assertEqual(producer["PREFILL_NUM_LAYERS"], "24")
        self.assertEqual(producer["PREFILL_CHUNK_SIZE"], "2560")
        if model == "kimi_k3_1":
            # K3's 1M request in 2560-token chunks: 1049600 tokens, 410 chunks; the 8192-token golden is its head.
            self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], "410")
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_kimi_sc1_packed_runs_four_chunks_per_forward(self):
        for model in ("kimi_k3", "kimi_k3_1"):
            with self.subTest(model=model):
                self._check_kimi_sc1_packed(model)

    def _check_kimi_sc1_packed(self, model):
        """--variant packed: <model>_packed.json's 2560-token chunks, four per forward (budget 10240), at its own
        (smaller) slot count, on the same two 4x4 stages, golden and PCC gate."""
        result, records = self.run_harness(model, config="sc1", hosts=self.SC4_HOSTS[:1], args=["--variant", "packed"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runner = self.one_record(records, "runner")["env"]
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith(f"manifests/{model}_packed.json"))
        manifest = json.loads(Path(runner["PREFILL_MANIFEST"]).read_text())["env"]
        # What makes the run packed: the manifest's budget is four of its chunks, and the chunk the harness exports
        # over the manifest is that chunk (an 8x4 layout's 5120 would pack two).
        self.assertEqual(manifest["PREFILL_CHUNK_SIZE"], "2560")
        self.assertEqual(manifest["PREFILL_FORWARD_TOKENS_BUDGET"], "10240")
        self.assertEqual(runner["PREFILL_CHUNK_SIZE"], "2560")
        self.assertNotIn("PREFILL_FORWARD_TOKENS_BUDGET", runner)
        self.assertEqual(runner["PREFILL_NUM_LAYERS"], "24")
        self.assertEqual(runner["PREFILL_NUM_USERS"], self.KIMI_PACKED_USERS[model])
        # Batch 1 and batch 4 read the same cache.
        self.assert_kimi_4x4_cache_check(result, records, model)
        producer = self.one_record(records, "producer")["env"]
        self.assertTrue(producer["PREFILL_PRODUCER_MANIFEST"].endswith(f"manifests/{model}_packed.json"))
        self.assertEqual(producer["PREFILL_CHUNK_SIZE"], "2560")
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_kimi_k3_packed_refuses_the_8x4_configs(self):
        result, records = self.run_harness("kimi_k3", config="sc1_8x4", args=["--variant", "packed"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("kimi_k3 --variant packed runs the 4x4 configs (sc1, sc4) only", result.stderr)
        self.assertFalse(records)

    def test_every_variant_is_perf_gated_and_must_measure(self):
        """Every --variant keeps the perf gate, keyed <model>/<config><variant> in perf_baselines.json, and demands a
        measurement before a baseline exists."""
        packed = dict(config="sc1", hosts=self.SC4_HOSTS[:1], args=["--variant", "packed"])
        result, _ = self.run_harness("kimi_k3_1", extra_env={"TEST_TPS": ""}, **packed)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE FAIL", result.stdout + result.stderr)
        result, _ = self.run_harness("kimi_k3_1", **packed)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PCC GATE PASS", result.stdout)
        # The stub's verdicts carry no MTP caches, so the PCC gate fails there; only the perf gate is under test.
        result, _ = self.run_harness(
            "glm53", config="sc1", args=["--variant", "mtp_kv_share"], extra_env={"TEST_TPS": ""}
        )
        self.assertIn("TPS GATE FAIL", result.stdout + result.stderr)

    def test_a_leg_without_a_baseline_fails_after_reporting_it(self):
        """K3, K3.1, GLM-5.3 and both Mistral models require performance baselines (PREFILL_REQUIRE_BASELINE unset, as in CI): with no
        baseline for <config><variant> the run fails, naming the key, after printing what it measured; accuracy-only legs
        still run without a baseline."""
        cases = (
            ("kimi_k3", dict(config="sc1", hosts=self.SC4_HOSTS[:1]), "kimi_k3 sc1"),
            (
                "kimi_k3",
                dict(config="sc1", hosts=self.SC4_HOSTS[:1], args=["--variant", "packed"]),
                "kimi_k3 sc1_packed",
            ),
            ("kimi_k3_1", dict(hosts=self.SC4_HOSTS), "kimi_k3_1 sc4"),
            ("mistral_5_flash", dict(config="sc1_4x4_perf", hosts=self.SC4_HOSTS[:1]), "mistral_5_flash sc1_4x4_perf"),
            (
                "mistral_5_flash",
                dict(config="sc1_4x4_perf", hosts=self.SC4_HOSTS[:1], args=["--variant", "packed"]),
                "mistral_5_flash sc1_4x4_perf_packed",
            ),
            ("mistral_large_4", dict(config="sc1_4x4_perf", hosts=self.SC4_HOSTS[:1]), "mistral_large_4 sc1_4x4_perf"),
            (
                "glm53",
                dict(config="sc1_4x4", hosts=self.SC4_HOSTS[:1], args=["--variant", "mtp_kv_share"]),
                "glm53 sc1_4x4_mtp_kv_share",
            ),
        )
        for model, kwargs, key in cases:
            with self.subTest(key=key):
                result, _ = self.run_harness(
                    model, extra_env={"TEST_TPS": "1000", "PREFILL_REQUIRE_BASELINE": None}, **kwargs
                )
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f"PERF GATE FAIL: {key} has no baseline", result.stdout + result.stderr)
                self.assertIn("TPS @55k: 1,000 tok/s (no baseline)", result.stdout)
        # Mistral-Large-4's accuracy leg is not a perf leg: it passes with no baseline.
        result, _ = self.run_harness(
            "mistral_large_4", config="sc1_4x4", hosts=self.SC4_HOSTS[:1], extra_env={"PREFILL_REQUIRE_BASELINE": None}
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("has no baseline", result.stdout + result.stderr)

    def test_a_stage_split_and_an_eager_run_reach_the_runner_only(self):
        """The split, eager run and cache format overrides reach every runner rank (tt-run
        forwards no PREFILL_*), and the config's other settings stay."""
        knobs = {
            "PREFILL_PP_LAYER_COUNTS": "8,10,10,10,10,10,10,10",
            "PREFILL_USE_TRACE": "0",
            "PREFILL_INDEXER_CACHE_DTYPE": "bfloat4_b",
        }
        result, records = self.run_harness(
            "glm53", config="sc4_rr", hosts=self.SC4_HOSTS, extra_env=knobs, args=["--variant", "mtp_kv_share"]
        )
        # (the stub's PCC records carry no MTP caches, so the MTP variant's PCC gate fails here; the env is the point)
        self.assertIn("resolved shape for glm53_mtp_kv_share/sc4_rr", result.stdout)
        # (the harness's ranks inherit the caller's env; tt-run's do not: the launch must export each knob itself)
        launch = " ".join(self.one_record(records, "runner_launch")["args"])
        for key, value in knobs.items():
            self.assertIn(f"export {key}={value};", launch)
        runner = self.one_record(records, "runner")["env"]
        self.assertEqual(runner["PREFILL_STAGE_HOSTS"], "1,2,1,2,1,2,1,2")
        for key, value in knobs.items():
            self.assertEqual(runner[key], value)

    def test_the_callers_trace_setting_wins_over_the_models_own(self):
        """An explicit eager run overrides the trace setting in the manifest."""
        result, records = self.run_harness("glm53", extra_env={"PREFILL_USE_TRACE": "0"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.one_record(records, "runner")["env"]["PREFILL_USE_TRACE"], "0")

    def test_a_malformed_split_or_trace_setting_stops_before_launch(self):
        for key, value in (
            ("PREFILL_PP_LAYER_COUNTS", "8,10,,10"),
            ("PREFILL_PP_LAYER_COUNTS", "8 10"),
            ("PREFILL_PP_LAYER_COUNTS", "0,78"),
            ("PREFILL_INDEXER_CACHE_DTYPE", "bfloat4_b; false"),
            ("PREFILL_USE_TRACE", "yes"),
            ("PREFILL_USE_TRACE", "1; rm -rf x"),
        ):
            with self.subTest(key=key, value=value):
                result, records = self.run_harness("glm53", extra_env={key: value})
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(key, result.stderr)
                self.assertFalse([r for r in records if r["kind"] == "runner_launch"])

    def test_the_mtp_gate_wants_exactly_the_last_stages_ranks(self):
        """The MTP level runs on the last stage: on SC4 [RING,RING] that stage is ranks 10 and 11 (two hosts); both,
        and no other rank, must report mtp caches."""
        for mtp_ranks, passes in (("10,11", True), ("11", False), ("10", False), ("9,10,11", False), ("", False)):
            with self.subTest(mtp_ranks=mtp_ranks):
                result, _ = self.run_harness(
                    "glm53",
                    config="sc4_rr",
                    hosts=self.SC4_HOSTS,
                    extra_env={"TEST_MTP_RANKS": mtp_ranks},
                    args=["--variant", "mtp_kv_share"],
                )
                out = result.stdout + result.stderr
                if passes:
                    self.assertIn("PCC GATE PASS", out)
                else:
                    self.assertIn("PCC GATE FAIL: expected mtp caches on exactly the last stage's ranks", out)

    def test_the_mtp_gate_on_single_host_stages_wants_only_the_last_rank(self):
        """GLM-5.3 MTP on sc1: four single-host stages, so only rank 3 may report mtp caches."""
        for mtp_ranks, passes in (("3", True), ("2,3", False)):
            with self.subTest(mtp_ranks=mtp_ranks):
                result, records = self.run_harness(
                    "glm53", config="sc1", extra_env={"TEST_MTP_RANKS": mtp_ranks}, args=["--variant", "mtp_kv_share"]
                )
                self.assertEqual(self.one_record(records, "producer")["env"]["TEST_MPI_NP"], "4")
                out = result.stdout + result.stderr
                self.assertIn("PCC GATE PASS" if passes else "PCC GATE FAIL: expected mtp caches", out)

    def test_kimi_k3_1_sc4_rr_is_eight_ring_ring_stages_on_twelve_ranks(self):
        """sc4_rr: sc4's eight 4x4 stages on the [RING,RING] carve, the seam stages on two hosts each. The
        probe checks the tray-half stages' cache; layer acks keep the manifest's D2H transport, packed or not, and each
        producer rank follows its runner rank's host."""
        for variant in ([], ["--variant", "packed"]):
            with self.subTest(variant=variant):
                result, records = self.run_harness("kimi_k3_1", config="sc4_rr", hosts=self.SC4_HOSTS, args=variant)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                launch = self.one_record(records, "runner_launch")["args"]
                self.assertTrue(
                    launch[launch.index("--mesh-graph-descriptor") + 1].endswith("ci/sc4_4x4_rr_mgd.textproto")
                )
                runner = self.one_record(records, "runner")["env"]
                manifest = "kimi_k3_1_packed.json" if variant else "kimi_k3_1.json"
                self.assertTrue(runner["PREFILL_MANIFEST"].endswith(f"manifests/{manifest}"))
                self.assertEqual(runner["PREFILL_STAGE_HOSTS"], "1,2,1,2,1,2,1,2")
                self.assertEqual(runner["PREFILL_FABRIC_MODE"], "2d_torus_xy")
                self.assertNotIn("PREFILL_LAYER_ACK_D2H", runner)
                self.assert_kimi_4x4_cache_check(result, records, "kimi_k3_1")
                producer_mpi = [r for r in records if r["kind"] == "mpi" and "prefill_producer" in r["args"][-1]]
                mpi_args = producer_mpi[0]["args"]
                self.assertIn("rankfile:file=generated/ttrun/producer_rankfile", mpi_args)
                producer = self.one_record(records, "producer")["env"]
                self.assertEqual(producer["PREFILL_STAGE_HOSTS"], "1,2,1,2,1,2,1,2")
                self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], "410")
                self.assertIn("PCC GATE PASS", result.stdout)

    def test_kimi_k3_1_packed_refuses_the_8x4_configs(self):
        """On the 8x4 layout's 5120-token chunks kimi_k3_1_packed.json's budget (10240) packs two, not the four
        production runs. Refused before anything launches."""
        for config in ("sc1_8x4", "sc4_8x4"):
            with self.subTest(config=config):
                result, records = self.run_harness(
                    "kimi_k3_1", config=config, hosts=self.SC4_HOSTS, args=["--variant", "packed"]
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("--variant packed runs the 4x4 configs", result.stderr)
                self.assertFalse([r for r in records if r["kind"] in ("runner", "producer")])

    def test_kimi_k3_1_dflash_packed_sc4_rr(self):
        for variant, n, users, probes in (
            ("dflash_packed", 2, 97, "5632,8192"),
            ("dflash_packed4", 4, 94, "5632,1024,1536,8192"),
        ):
            with self.subTest(variant=variant):
                result, records = self.run_harness(
                    "kimi_k3_1",
                    config="sc4_rr",
                    hosts=self.SC4_HOSTS,
                    args=["--variant", variant],
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                runner = self.one_record(records, "runner")["env"]
                producer = self.one_record(records, "producer")["env"]
                manifest = runner["PREFILL_MANIFEST"]
                self.assertTrue(manifest.endswith(f"manifests/kimi_k3_1_{variant}.json"))
                self.assertEqual(manifest, producer["PREFILL_PRODUCER_MANIFEST"])
                env = json.loads(Path(manifest).read_text())["env"]
                self.assertEqual(int(env["PREFILL_NUM_USERS"]), users)
                self.assertEqual(int(env["PREFILL_FORWARD_TOKENS_BUDGET"]), n * int(env["PREFILL_CHUNK_SIZE"]))
                self.assertEqual(producer["PREFILL_DFLASH_PCC_TOKENS"], probes)
                self.assertEqual(producer["PREFILL_DFLASH_PCC"], "0.85")
                self.assertEqual(runner["DFLASH_HF_MODEL"], producer["DFLASH_HF_MODEL"])
                self.assertEqual(len([r for r in records if r["kind"] == "dflash_table_check"]), 1)
                self.assertIn("PCC GATE PASS", result.stdout)

    def test_kimi_k3_1_dflash_sc4_rr_and_refusals(self):
        """Only the calibrated sc4_rr layout may launch the K3.1 DFlash2 CI leg."""
        result, records = self.run_harness(
            "kimi_k3_1", config="sc4_rr", hosts=self.SC4_HOSTS, args=["--variant", "dflash"]
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runner = self.one_record(records, "runner")["env"]
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/kimi_k3_1_dflash.json"))
        self.assertEqual(runner["PREFILL_STAGE_HOSTS"], "1,2,1,2,1,2,1,2")
        checkpoint = json.loads((REPO / MANIFESTS / "kimi_k3_1_dflash.json").read_text())["env"]["DFLASH_HF_MODEL"]
        self.assertEqual(runner["DFLASH_HF_MODEL"], checkpoint)
        producer = self.one_record(records, "producer")["env"]
        self.assertEqual(producer["DFLASH_HF_MODEL"], checkpoint)
        self.assertEqual(producer["PREFILL_DFLASH_PCC"], "0.85")
        self.assertEqual(producer["PREFILL_DFLASH_PCC_TOKENS"], "8192")
        self.assertEqual(len([r for r in records if r["kind"] == "dflash_table_check"]), 1)
        self.assertIn("PCC GATE PASS", result.stdout)
        cold, launches = self.run_harness(
            "kimi_k3_1",
            config="sc4",
            hosts=self.SC4_HOSTS,
            args=["--variant", "dflash"],
            extra_env={"PREFILL_REQUIRE_BASELINE": None},
        )
        self.assertEqual(cold.returncode, 2)
        self.assertIn("sc4_dflash has no baseline", cold.stderr)
        self.assertFalse([r for r in launches if r["kind"] in ("runner", "producer")])
        calibration, _ = self.run_harness(
            "kimi_k3_1",
            config="sc4",
            hosts=self.SC4_HOSTS,
            args=["--variant", "dflash"],
            extra_env={"PREFILL_REQUIRE_BASELINE": "0"},
        )
        self.assertEqual(calibration.returncode, 0, calibration.stdout + calibration.stderr)
        for config in ("sc1", "sc1_8x4", "sc4_8x4"):
            with self.subTest(config=config):
                bad, bad_records = self.run_harness(
                    "kimi_k3_1", config=config, hosts=self.SC4_HOSTS, args=["--variant", "dflash"]
                )
                self.assertEqual(bad.returncode, 2, bad.stdout + bad.stderr)
                self.assertIn("--variant dflash runs the 4x4 SC4 configs", bad.stderr)
                self.assertFalse([r for r in bad_records if r["kind"] in ("runner", "producer")])

    def test_a_capacity_probe_sends_its_own_request_at_its_own_slot_count(self):
        """PREFILL_REQUEST_LEN replaces the config's request (K3.1 sc1: 1049600) and PREFILL_NUM_USERS the slots."""
        probe = {"PREFILL_REQUEST_LEN": "512000", "PREFILL_NUM_USERS": "90"}
        result, records = self.run_harness("kimi_k3_1", config="sc1", hosts=self.SC4_HOSTS[:1], extra_env=probe)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.one_record(records, "runner")["env"]["PREFILL_NUM_USERS"], "90")
        self.assertEqual(self.one_record(records, "producer")["env"]["PREFILL_PRODUCER_CHUNKS"], "200")
        # The perf probes cover the probe's request: its last chunk is reported.
        summary = self.one_record(records, "summary")["args"]
        self.assertIn("199", summary[summary.index("--probe-chunks") + 1].split(","))
        # Partial chunks, an empty request and one past the slots' context are rejected before launch.
        for request_len in ("1000", "0", str(1064960 + 2560)):
            with self.subTest(request_len=request_len):
                result, records = self.run_harness(
                    "kimi_k3_1",
                    config="sc1",
                    hosts=self.SC4_HOSTS[:1],
                    extra_env={"PREFILL_REQUEST_LEN": request_len},
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("PREFILL_REQUEST_LEN", result.stderr)
                self.assertFalse([r for r in records if r["kind"] == "runner_launch"])

    def test_kimi_8x4_configs_put_the_8x4_stage_back(self):
        for model, (config, descriptor, layers) in itertools.product(
            ("kimi_k3", "kimi_k3_1"),
            (("sc4_8x4", "ci/sc4_mgd.textproto", None), ("sc1_8x4", "ci/sc1_mgd.textproto", "24")),
        ):
            with self.subTest(model=model, config=config):
                result, records = self.run_harness(model, config=config)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                launch = self.one_record(records, "runner_launch")["args"]
                self.assertTrue(launch[launch.index("--mesh-graph-descriptor") + 1].endswith(descriptor))
                runner = self.one_record(records, "runner")["env"]
                producer = self.one_record(records, "producer")["env"]
                for env in (runner, producer):
                    self.assertEqual(
                        (env["PREFILL_SP"], env["PREFILL_TP"], env["PREFILL_CHUNK_SIZE"]),
                        ("8", "4", "5120"),
                    )
                self.assertEqual(runner["PREFILL_NUM_USERS"], self.KIMI_8X4_USERS[model])
                self.assertEqual(runner.get("PREFILL_NUM_LAYERS"), layers)
                self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], str(self.KIMI_REQUEST_LEN[model] // 5120))
                # The 8x4 cache, not the 4x4 one: no 4x4 cache check runs.
                self.assertNotIn("no 4x4 weight cache", result.stdout + result.stderr)

    def test_kimi_checkpoint_with_a_space_reaches_the_runner_whole(self):
        checkpoint = "/weights/Kimi K3 ckpt"
        for model in ("kimi_k3", "kimi_k3_1"):
            with self.subTest(model=model):
                result, records = self.run_harness(model, config="sc1_8x4", extra_env={"PREFILL_HF_MODEL": checkpoint})
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.one_record(records, "runner")["env"]["PREFILL_HF_MODEL"], checkpoint)

    def test_kimi_k3_4x4_rejects_interleaved_discovery(self):
        result, records = self.run_harness("kimi_k3", hosts=self.SC4_HOSTS, extra_env={"TEST_TTRUN_INTERLEAVE": "1"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("interleaved hosts across ranks", result.stdout + result.stderr)
        self.assertFalse([record for record in records if record["kind"] == "producer"])

    def run_with_a_rank_crash(self, when):
        summaries = tempfile.TemporaryDirectory()
        self.addCleanup(summaries.cleanup)
        result, records = self.run_harness(
            "kimi_k3",
            hosts=self.SC4_HOSTS,
            extra_env={"TEST_RUNNER_CRASH": when, "PREFILL_SUMMARIES": summaries.name},
        )
        output = result.stdout + result.stderr
        # The bring-up path exits with the killed runner's status, the request path with 1.
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("a rank crashed: ", output)
        evidence = Path(summaries.name) / "pcc" / "kimi_k3"
        self.assertIn("rank.1/stderr", (evidence / "rank_crashed").read_text())
        self.assertTrue((evidence / "ranklogs" / "runner" / "1" / "rank.1" / "stderr").is_file())
        self.assertEqual(
            [path.name for path in (evidence / "inspector").glob("*/dispatch.yaml")], ["dispatch.yaml"], output
        )
        return output, records

    def test_a_handled_traceback_does_not_stop_the_run(self):
        result, _ = self.run_harness("kimi_k3", hosts=self.SC4_HOSTS, extra_env={"TEST_RUNNER_HANDLED_TRACEBACK": "1"})
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertNotIn("a rank crashed", output)

    def test_a_silent_hang_dumps_stacks_and_triage_then_stops_the_run(self):
        summaries = tempfile.TemporaryDirectory()
        self.addCleanup(summaries.cleanup)
        result, records = self.run_harness(
            "glm53",
            hosts=self.SC4_HOSTS,
            extra_env={"TEST_PRODUCER_HANG": "1", "PREFILL_STALL_SECS": "1", "PREFILL_SUMMARIES": summaries.name},
        )
        output = result.stdout + result.stderr
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("STALL: no rank or producer log output", output)
        self.assertIn("stopped by the stall watchdog", output)
        commands = [r["args"][-1] for r in records if r["kind"] == "mpi" and r["args"][-2:-1] == ["-lc"]]
        # Stacks first, on every host, then tt-triage into the triage dir the job uploads.
        signal = next(i for i, c in enumerate(commands) if "pkill -USR1" in c)
        triage = next(i for i, c in enumerate(commands) if "tt-triage.py" in c)
        self.assertLess(signal, triage)
        self.assertIn(f"{summaries.name}/triage", commands[triage])
        self.assertIn("no log output for", (Path(summaries.name) / "pcc" / "glm53" / "stalled").read_text())

    def test_a_rank_crash_mid_request_stops_the_producer_and_keeps_the_evidence(self):
        output, records = self.run_with_a_rank_crash("request")
        self.assertIn("stopped after a rank crashed", output)
        self.one_record(records, "producer")

    def test_a_rank_crash_during_bringup_fails_before_the_producer(self):
        output, records = self.run_with_a_rank_crash("bringup")
        self.assertIn("runner exited before publishing the KV table", output)
        self.assertFalse([record for record in records if record["kind"] == "producer"])

    def test_kimi_k3_4x4_needs_four_hosts(self):
        result, records = self.run_harness("kimi_k3", hosts=self.SC4_HOSTS[:2])
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("requires exactly 4 cabled Galaxy hosts", result.stderr)
        self.assertFalse([record for record in records if record["kind"] in ("mpi", "probe", "runner_launch")])

    def test_kimi_4x4_missing_cache_fails_before_launch(self):
        for model in ("kimi_k3", "kimi_k3_1"):
            with self.subTest(model=model):
                result, records = self.run_harness(model, hosts=self.SC4_HOSTS, missing_cache=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("no 4x4 weight cache at", result.stdout + result.stderr)
                self.assertIn(self.kimi_4x4_cache(model), result.stdout + result.stderr)
                self.assertFalse([record for record in records if record["kind"] in ("probe", "runner_launch")])

    def test_glm53_sc4_and_sc1_are_8x4_stages_from_the_manifest(self):
        for config, descriptor in (("sc4", "ci/sc4_mgd.textproto"), ("sc1", "ci/sc1_mgd.textproto")):
            with self.subTest(config=config):
                result, records = self.run_harness("glm53", config=config)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                launch = self.one_record(records, "runner_launch")["args"]
                self.assertTrue(launch[launch.index("--mesh-graph-descriptor") + 1].endswith(descriptor))
                runner = self.one_record(records, "runner")["env"]
                producer = self.one_record(records, "producer")["env"]
                # glm53.json carries no stage layout, so the adapter's 8x4 default applies.
                self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm53.json"))
                for key in ("PREFILL_SP", "PREFILL_TP"):
                    self.assertNotIn(key, runner, key)
                self.assertEqual(producer["PREFILL_CHUNK_SIZE"], "5120")
                self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], str(1044480 // 5120))
                self.assertNotIn("no 4x4 weight cache", result.stdout + result.stderr)
                self.assertIn("PCC GATE PASS", result.stdout)

    def test_glm53_sc4_4x4_is_eight_4x4_stages_from_its_manifest(self):
        result, records = self.run_harness("glm53", config="sc4_4x4", hosts=self.SC4_HOSTS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        launch = self.one_record(records, "runner_launch")["args"]
        self.assertTrue(launch[launch.index("--mesh-graph-descriptor") + 1].endswith("ci/sc4_4x4_sp1_mgd.textproto"))
        producer_mpi = [r for r in records if r["kind"] == "mpi" and "prefill_producer" in r["args"][-1]]
        self.assertEqual(producer_mpi[0]["args"][producer_mpi[0]["args"].index("-np") + 1], "8")
        runner = self.one_record(records, "runner")["env"]
        # The stage shape and the slots are the manifest's, which the runner applies itself.
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm53_4x4.json"))
        for key in ("PREFILL_SP", "PREFILL_TP", "PREFILL_NUM_USERS"):
            self.assertNotIn(key, runner, key)
        self.assertTrue(runner["PREFILL_TTNN_CACHE"].endswith("cache"))
        producer = self.one_record(records, "producer")["env"]
        self.assertTrue(producer["PREFILL_PRODUCER_MANIFEST"].endswith("manifests/glm53_4x4.json"))
        self.assertEqual(producer["PREFILL_MAX_SEQ_LEN"], "1064960")
        self.assertEqual((runner["PREFILL_CHUNK_SIZE"], producer["PREFILL_CHUNK_SIZE"]), ("2560", "2560"))
        self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], str(1044480 // 2560))
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_glm53_sc1_4x4_is_two_4x4_stages_on_one_galaxy(self):
        result, records = self.run_harness("glm53", config="sc1_4x4", hosts=self.SC4_HOSTS[:1])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        launch = self.one_record(records, "runner_launch")["args"]
        self.assertTrue(
            launch[launch.index("--mesh-graph-descriptor") + 1].endswith(
                "topology_configuration/pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto"
            )
        )
        runner = self.one_record(records, "runner")["env"]
        # All 78 layers over the two tray halves, one slot, as the 8x4 sc1 runs.
        self.assertNotIn("PREFILL_NUM_LAYERS", runner)
        self.assertEqual(runner["PREFILL_NUM_USERS"], "1")
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm53_4x4.json"))
        producer_mpi = [r for r in records if r["kind"] == "mpi" and "prefill_producer" in r["args"][-1]]
        self.assertEqual(producer_mpi[0]["args"][producer_mpi[0]["args"].index("-np") + 1], "2")
        producer = self.one_record(records, "producer")["env"]
        self.assertEqual(producer["PREFILL_CHUNK_SIZE"], "2560")
        # The probe checks the cache for SP on mesh axis 0, glm_5_3_bh_16dev/4x4.
        self.assertRegex(result.stdout, rf"4x4 weight cache {re.escape(self.root)}/cache/glm_5_3_bh_16dev/4x4\n")
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_glm53_sc1_rr_is_one_ring_ring_stage_of_the_first_38_layers(self):
        result, records = self.run_harness("glm53", config="sc1_rr", hosts=self.SC4_HOSTS[:1])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        launch = self.one_record(records, "runner_launch")["args"]
        self.assertTrue(launch[launch.index("--mesh-graph-descriptor") + 1].endswith("ci/sc1_4x4_rr_mgd.textproto"))
        runner = self.one_record(records, "runner")["env"]
        producer = self.one_record(records, "producer")["env"]
        # The stage runs and the producer compares the same 38 layers; 38 is a `full`-indexer layer start.
        self.assertEqual(runner["PREFILL_NUM_LAYERS"], "38")
        self.assertEqual(producer["PREFILL_NUM_LAYERS"], "38")
        self.assertEqual(runner["PREFILL_NUM_USERS"], "1")
        self.assertEqual(runner["PREFILL_FABRIC_MODE"], "2d_torus_xy")
        self.assertNotIn("PREFILL_STAGE_HOSTS", runner)
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm53_4x4.json"))
        # The probe checks the tray-half stages' cache, glm_5_3_bh_16dev/4x4.
        self.assertRegex(result.stdout, rf"4x4 weight cache {re.escape(self.root)}/cache/glm_5_3_bh_16dev/4x4\n")
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_glm53_sc1_4x4_packed_runs_two_chunks_per_forward(self):
        """--variant packed on the 4x4 sc1 leg: glm53_4x4_packed.json's 2560-token chunks, two per forward (budget
        5120), on the same two tray halves, golden and PCC gate."""
        result, records = self.run_harness(
            "glm53", config="sc1_4x4", hosts=self.SC4_HOSTS[:1], args=["--variant", "packed"]
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runner = self.one_record(records, "runner")["env"]
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm53_4x4_packed.json"))
        manifest = json.loads(Path(runner["PREFILL_MANIFEST"]).read_text())["env"]
        self.assertEqual(manifest["PREFILL_CHUNK_SIZE"], "2560")
        self.assertEqual(manifest["PREFILL_FORWARD_TOKENS_BUDGET"], "5120")
        self.assertNotIn("PREFILL_FORWARD_TOKENS_BUDGET", runner)
        producer = self.one_record(records, "producer")["env"]
        self.assertEqual(producer["PREFILL_CHUNK_SIZE"], "2560")
        self.assertIn("PCC GATE PASS", result.stdout)

    def test_a_job_deadline_caps_the_bringup_wait(self):
        """PREFILL_JOB_DEADLINE (a CI job's end, set once for its launches): a launch still in bringup gives up with
        its diagnostic before the job ends, not after the full TABLE_WAIT_SECS."""
        start = time.monotonic()
        result, _ = self.run_harness(
            "glm53",
            config="sc1_4x4",
            hosts=self.SC4_HOSTS[:1],
            extra_env={
                "TEST_RUNNER_SLOW_BRINGUP": "1",
                "TABLE_WAIT_SECS": "3600",
                "PREFILL_JOB_DEADLINE": str(int(time.time()) + 120),
            },
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("runner not ready within 5s: publishing the KV table", result.stdout)
        self.assertLess(time.monotonic() - start, 120)

    def test_every_4x4_leg_probes_the_cache_for_sp_on_mesh_axis_0(self):
        """Tray-half and [RING,RING] legs of each model check one cache before launch: Kimi's <checkpoint
        id>/mesh4x4.tpaxis1, GLM's 4x4. The fabric is left to the stage's descriptor on the tray-half legs."""
        kimi_legs = [("kimi_k3", "sc1"), ("kimi_k3", "sc4"), ("kimi_k3_1", "sc1"), ("kimi_k3_1", "sc4")]
        for model, config in kimi_legs + [("kimi_k3_1", "sc4_rr")]:
            with self.subTest(model=model, config=config):
                hosts = self.SC4_HOSTS[:1] if config == "sc1" else self.SC4_HOSTS
                result, records = self.run_harness(model, config=config, hosts=hosts)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue(self.kimi_4x4_cache(model).endswith("/mesh4x4.tpaxis1"))
                self.assert_kimi_4x4_cache_check(result, records, model)
                launch_line = self.one_record(records, "runner_launch")["args"][-1]
                if (model, config) in kimi_legs:
                    self.assertNotIn("PREFILL_FABRIC_MODE", launch_line)
                # The runner keys its cache by the checkpoint the pre-launch check keyed (tt-run forwards no
                # PREFILL_* to remote ranks).
                self.assertIn(f"export PREFILL_HF_MODEL={self.checkpoint};", launch_line)
        for config in ("sc1_4x4", "sc4_4x4", "sc1_rr", "sc4_rr"):
            with self.subTest(model="glm53", config=config):
                hosts = self.SC4_HOSTS[:1] if config.startswith("sc1") else self.SC4_HOSTS
                result, _ = self.run_harness("glm53", config=config, hosts=hosts)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertRegex(
                    result.stdout, rf"4x4 weight cache {re.escape(self.root)}/cache/glm_5_3_bh_16dev/4x4\n"
                )

    def test_kimi_4x4_checkpoint_without_index_fails_on_the_host_before_launch(self):
        # The cache key reads the checkpoint's index; the host probe, not the launcher, resolves it.
        result, records = self.run_harness(
            "kimi_k3_1", config="sc1", hosts=self.SC4_HOSTS[:1], extra_env={"PREFILL_HF_MODEL": "/nonexistent/ckpt"}
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no kimi_k3_1 checkpoint index at /nonexistent/ckpt", result.stdout + result.stderr)
        self.assertEqual(len([r for r in records if r["kind"] == "mpi"]), 1, records)
        self.assertFalse([record for record in records if record["kind"] in ("probe", "runner_launch")])

    def test_glm53_4x4_missing_cache_names_the_glm_dir(self):
        result, records = self.run_harness("glm53", config="sc4_4x4", hosts=self.SC4_HOSTS, missing_cache=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no 4x4 weight cache at", result.stdout + result.stderr)
        self.assertRegex(result.stdout + result.stderr, r"glm_5_3_bh_16dev/4x4\b(?!_)")
        self.assertFalse([record for record in records if record["kind"] in ("probe", "runner_launch")])

    def test_glm53_mtp_runs_8x4_stages_from_its_manifest(self):
        # The stub's verdicts carry no MTP caches, so the gate fails; the launch is what is under test.
        for config in ("sc4", "sc1"):
            with self.subTest(config=config):
                _, records = self.run_harness("glm53", config=config, args=["--variant", "mtp_kv_share"])
                runner = self.one_record(records, "runner")["env"]
                self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm53_mtp_kv_share.json"))
                producer = self.one_record(records, "producer")["env"]
                self.assertEqual(producer["PREFILL_CHUNK_SIZE"], "5120")

    def test_glm53_mtp_4x4_configs_export_the_4x4_layout_over_its_manifest(self):
        for config, hosts, ranks in (("sc4_4x4", self.SC4_HOSTS, "8"), ("sc1_4x4", self.SC4_HOSTS[:1], "2")):
            with self.subTest(config=config):
                _, records = self.run_harness("glm53", config=config, hosts=hosts, args=["--variant", "mtp_kv_share"])
                producer_mpi = [r for r in records if r["kind"] == "mpi" and "prefill_producer" in r["args"][-1]]
                self.assertEqual(producer_mpi[0]["args"][producer_mpi[0]["args"].index("-np") + 1], ranks)
                runner = self.one_record(records, "runner")["env"]
                producer = self.one_record(records, "producer")["env"]
                self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm53_mtp_kv_share.json"))
                for env in (runner, producer):
                    self.assertEqual(
                        tuple(
                            env[k]
                            for k in (
                                "PREFILL_SP",
                                "PREFILL_TP",
                                "PREFILL_CHUNK_SIZE",
                                "PREFILL_TP_SHARD_KV",
                            )
                        ),
                        ("4", "4", "2560", "1"),
                    )
                if config == "sc4_4x4":
                    # The MTP variants keep their manifest's slots.
                    self.assertNotIn("PREFILL_NUM_USERS", runner)

    def test_only_kimi_k3s_have_the_8x4_configs_and_only_glm53_the_4x4_configs(self):
        for model, config in (
            ("kimi_k3", "sc4_4x4"),
            ("kimi_k3_1", "sc4_4x4"),
            ("glm53", "sc4_8x4"),
        ):
            with self.subTest(model=model, config=config):
                result, records = self.run_harness(model, config=config)
                self.assertEqual(result.returncode, 2)
                self.assertIn(f"{model} does not support config '{config}'", result.stderr)
                self.assertFalse(records)

    def test_ml4_perf_is_a_perf_only_1m_run_of_its_two_4x4_stages_at_glm53s_probes(self):
        result, records = self.run_harness(
            "mistral_large_4",
            config="sc1_4x4_perf",
            hosts=self.SC4_HOSTS[:1],
            extra_env={"TEST_TPS": "1000", "TEST_READY_RANKS": "2"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runner = self.one_record(records, "runner")["env"]
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/mistral_large_4_4x4.json"))
        self.assertEqual((runner["PREFILL_MAX_SEQ_LEN"], runner["PREFILL_NUM_USERS"]), ("1064960", "5"))
        # One stock producer process: it feeds the 1M request and drains the acks, no PCC, no KV bars.
        producer_mpi = [r for r in records if r["kind"] == "mpi" and "prefill_producer" in r["args"][-1]]
        self.assertEqual(producer_mpi[0]["args"][producer_mpi[0]["args"].index("-np") + 1], "1")
        producer = self.one_record(records, "producer")["env"]
        self.assertEqual(producer["PREFILL_PRODUCER_CHECK_PCC"], "0")
        self.assertEqual(producer["PREFILL_PRODUCER_DRAIN_ACKS"], "1")
        self.assertEqual(producer["PREFILL_NUM_USERS"], "1")
        self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], str(1044480 // 2560))
        self.assertTrue(producer["PREFILL_TRACE_DIR"].endswith("golden_traces/ml4-glm53-1m-text-perf"))
        self.assertNotIn("PREFILL_KV_ERROR_BARS", producer)
        self.assertIn("PCC GATE SKIPPED", result.stdout)
        # Its evidence has its own directory, so the accuracy launch's in the same CI job is not overwritten.
        self.assertTrue((Path(self.root) / "prefill_summaries" / "pcc" / "mistral_large_4_sc1_4x4_perf").is_dir())
        probes = self.one_record(records, "summary")["args"]
        probes = probes[probes.index("--probe-chunks") + 1]
        _, glm_records = self.run_harness("glm53", config="sc1_4x4", hosts=self.SC4_HOSTS[:1])
        glm = self.one_record(glm_records, "summary")["args"]
        self.assertEqual(probes, glm[glm.index("--probe-chunks") + 1])

    def test_glm54_sc4_is_a_perf_only_run_of_four_8x4_stages_with_mtp(self):
        source = "/weka/released checkpoint"
        cache = "/weka/released cache"
        result, records = self.run_harness("glm54", extra_env={"GLM54_HF_MODEL": source, "PREFILL_TTNN_CACHE": cache})
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        launch = self.one_record(records, "runner_launch")["args"]
        self.assertTrue(launch[launch.index("--mesh-graph-descriptor") + 1].endswith("ci/sc4_mgd.textproto"))
        runner = self.one_record(records, "runner")["env"]
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm54_mtp_kv_share.json"))
        # The production split is the runner's default over the 106 passes: no layer counts, no 4x4 layout.
        for key in ("PREFILL_SP", "PREFILL_TP", "PREFILL_PP_LAYER_COUNTS", "PREFILL_NUM_LAYERS"):
            self.assertNotIn(key, runner, key)
        self.assertEqual(runner["PREFILL_D2D_TIMING"], "1")
        # SC4 takes its slot count directly from the manifest.
        self.assertNotIn("PREFILL_NUM_USERS", runner)
        manifest = json.loads(Path(runner["PREFILL_MANIFEST"]).read_text())["env"]
        self.assertEqual(manifest["PREFILL_NUM_USERS"], "36")
        # One stock producer process on runner rank 0's host: it feeds and drains acks, no PCC, no validators.
        producer_mpi = [r for r in records if r["kind"] == "mpi" and "prefill_producer" in r["args"][-1]]
        self.assertEqual(len(producer_mpi), 1)
        self.assertEqual(producer_mpi[0]["args"][producer_mpi[0]["args"].index("-np") + 1], "1")
        producer = self.one_record(records, "producer")["env"]
        self.assertEqual(producer["TEST_MPI_HOST"], "worker0:1,worker1:1,worker2:1,worker3:1")
        self.assertEqual(producer["PREFILL_PRODUCER_CHECK_PCC"], "0")
        self.assertEqual(producer["PREFILL_PRODUCER_DRAIN_ACKS"], "1")
        self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], str(1044480 // 5120))
        self.assertEqual(producer["PREFILL_NUM_USERS"], "1")
        self.assertTrue(producer["PREFILL_TRACE_DIR"].endswith("golden_traces/glm53-1020k-last5120"))
        for command in (launch[-1], producer_mpi[0]["args"][-1]):
            self.assertIn(r"export GLM54_HF_MODEL=/weka/released\ checkpoint;", command)
            self.assertIn(r"export PREFILL_TTNN_CACHE=/weka/released\ cache;", command)
            self.assertNotIn("TT_GLM53_MTP_TTNN_CACHE", command)
        # One computed MTP level and seven decode levels, on both sides.
        for env in (runner, producer):
            self.assertEqual((env["PREFILL_MTP_LEVELS"], env["PREFILL_MTP_DECODE_LEVELS"]), ("1", "7"))
        summary = self.one_record(records, "summary")["args"]
        # 5k, 50k, 100k, 255k, 510k and 1020k into the 204-chunk request.
        self.assertEqual(summary[summary.index("--probe-chunks") + 1], "0,9,19,50,101,203")
        self.assertEqual(summary[summary.index("--summary-name") + 1], "glm54_sc4")
        self.assertIn("PCC GATE SKIPPED", result.stdout)
        self.assertNotIn("PCC GATE PASS", result.stdout)

    def test_glm54_sc1_is_the_sc4_run_on_one_rank_with_six_slots(self):
        result, records = self.run_harness(
            "glm54",
            config="sc1",
            hosts=self.SC4_HOSTS[:1],
            extra_env={
                "TEST_READY_RANKS": "1",
                "TEST_DISCOVERY_RANKS": "1",
                "PREFILL_HF_MODEL": None,
                "PREFILL_TTNN_CACHE": None,
            },
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        runner = self.one_record(records, "runner")["env"]
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm54_mtp_kv_share.json"))
        # One 8x4 stage over all 106 passes: the runner's default, so no layout, layer count or depth override.
        for key in ("PREFILL_SP", "PREFILL_TP", "PREFILL_PP_LAYER_COUNTS", "PREFILL_NUM_LAYERS"):
            self.assertNotIn(key, runner, key)
        # SC1 keeps the manifest's 1M context and overrides its slot count.
        self.assertEqual((runner["PREFILL_MAX_SEQ_LEN"], runner["PREFILL_NUM_USERS"]), ("1064960", "6"))
        # As on sc4: one producer user sends the 1M request, perf only, with GLM-5.3's production MTP settings.
        producer = self.one_record(records, "producer")["env"]
        self.assertEqual(producer["PREFILL_NUM_USERS"], "1")
        self.assertEqual(producer["PREFILL_PRODUCER_CHECK_PCC"], "0")
        self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], str(1044480 // 5120))
        for env in (runner, producer):
            self.assertEqual(env["GLM54_HF_MODEL"], "/mnt/weka/model-weights/llm/zai-org/GLM-5.4-BF16")
            self.assertNotIn("PREFILL_TTNN_CACHE", env)
            self.assertEqual((env["PREFILL_MTP_LEVELS"], env["PREFILL_MTP_DECODE_LEVELS"]), ("1", "7"))
        summary = self.one_record(records, "summary")["args"]
        self.assertEqual(summary[summary.index("--probe-chunks") + 1], "0,9,19,50,101,203")
        self.assertEqual(summary[summary.index("--summary-name") + 1], "glm54_sc1")
        self.assertIn("PCC GATE SKIPPED", result.stdout)

    def test_glm54_sc1_media_gates_the_splices_and_the_staged_positions(self):
        staged = (
            "[glm54] splicing 2 media ref(s)\n"
            "[glm54] mrope [0, 5120) offset 0 grids [(2048, 16, 24), (4864, 16, 32)]\n"
            "[glm54] splicing 2 media ref(s)\n"
            "[glm54] mrope [5120, 10240) offset -360 grids [(4864, 16, 32), (6144, 24, 25)]\n"
        )
        legs = (
            ("pass", staged, 0, ("MEDIA GATE PASS", "MROPE GATE PASS")),
            ("no splice", staged.replace("splicing 2", "splicing 0"), 1, ("MEDIA GATE FAIL", "MROPE GATE PASS")),
            ("no grids", staged.replace("grids [(4864, 16, 32), (6144, 24, 25)]", "grids []"), 1, ("MROPE GATE FAIL",)),
            ("no offset", staged.replace("offset -360", "offset 0"), 1, ("MROPE GATE FAIL",)),
            ("staged twice", staged + staged.splitlines(keepends=True)[1], 1, ("MROPE GATE FAIL",)),
        )
        for name, log, rc, verdicts in legs:
            with self.subTest(name):
                result, records = self.run_harness(
                    "glm54",
                    config="sc1_media",
                    hosts=self.SC4_HOSTS[:1],
                    extra_env={"TEST_READY_RANKS": "1", "TEST_DISCOVERY_RANKS": "1", "TEST_RUNNER_LOG": log},
                )
                self.assertEqual(result.returncode, rc, result.stdout + result.stderr)
                for verdict in verdicts:
                    self.assertIn(verdict, result.stdout)
        runner = self.one_record(records, "runner")["env"]
        self.assertTrue(runner["PREFILL_MANIFEST"].endswith("manifests/glm54_mtp_kv_share_media.json"))
        self.assertEqual(runner["PREFILL_MEDIA_STUB_EMBEDDINGS"], "1")
        producer = self.one_record(records, "producer")["env"]
        self.assertEqual(producer["PREFILL_PRODUCER_CHUNKS"], "2")
        self.assertEqual(producer["PREFILL_MEDIA_MAX_REFS"], "40")
        self.assertEqual(producer["PREFILL_PRODUCER_MEDIA"], "2048:384,4864:512,6144:600")

    def test_glm54_uses_per_run_shm_names_in_ci(self):
        """In CI GLM-5.4 names its service and ring after the run (MINFRA-2672); runner and producer share the id."""
        sc1 = dict(
            config="sc1", hosts=self.SC4_HOSTS[:1], extra_env={"TEST_READY_RANKS": "1", "TEST_DISCOVERY_RANKS": "1"}
        )
        for name, kwargs in (("sc4", {}), ("sc1", sc1)):
            with self.subTest(name):
                extra_env = {**kwargs.get("extra_env", {}), "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "2"}
                result, records = self.run_harness("glm54", **{**kwargs, "extra_env": extra_env})
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                runner = self.one_record(records, "runner")["env"]
                producer = self.one_record(records, "producer")["env"]
                service_id = f"glm54_{name}_123_2"
                self.assertEqual(runner["PREFILL_H2D_SERVICE_ID"], service_id)
                self.assertEqual(producer["PREFILL_H2D_SERVICE_ID"], service_id)
                self.assertEqual(
                    runner["PREFILL_LAYER_COMPLETION_RING"], f"/tt_prefill_layer_completion_ring_{service_id}"
                )

    def test_every_model_uses_per_run_shm_names_in_ci(self):
        """In CI every model names its service and ring after the run, so a leftover on a shared host can't block it."""
        sc1 = dict(config="sc1", hosts=self.SC4_HOSTS[:1])
        legs = (
            ("kimi_k3_sc1", "kimi_k3", sc1),
            ("kimi_k3_packed_sc1", "kimi_k3", {**sc1, "args": ["--variant", "packed"]}),
            ("kimi_k3_1_sc4", "kimi_k3_1", dict(hosts=self.SC4_HOSTS)),
        )
        for service_prefix, model, kwargs in legs:
            with self.subTest(service_prefix):
                extra_env = {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "2"}
                result, records = self.run_harness(model, extra_env=extra_env, **kwargs)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                runner = self.one_record(records, "runner")["env"]
                producer = self.one_record(records, "producer")["env"]
                service_id = f"{service_prefix}_123_2"
                self.assertEqual(runner["PREFILL_H2D_SERVICE_ID"], service_id)
                self.assertEqual(producer["PREFILL_H2D_SERVICE_ID"], service_id)
                self.assertEqual(
                    runner["PREFILL_LAYER_COMPLETION_RING"], f"/tt_prefill_layer_completion_ring_{service_id}"
                )

    def test_glm54_keeps_default_shm_names_outside_ci_and_takes_a_callers(self):
        result, records = self.run_harness("glm54")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for kind in ("runner", "producer"):
            env = self.one_record(records, kind)["env"]
            self.assertNotIn("PREFILL_H2D_SERVICE_ID", env)
            self.assertNotIn("PREFILL_LAYER_COMPLETION_RING", env)
        result, records = self.run_harness(
            "glm54", extra_env={"GITHUB_RUN_ID": "123", "PREFILL_H2D_SERVICE_ID": "mine"}
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runner = self.one_record(records, "runner")["env"]
        self.assertEqual(runner["PREFILL_H2D_SERVICE_ID"], "mine")
        self.assertEqual(self.one_record(records, "producer")["env"]["PREFILL_H2D_SERVICE_ID"], "mine")
        self.assertEqual(runner["PREFILL_LAYER_COMPLETION_RING"], "/tt_prefill_layer_completion_ring_mine")
        result, _ = self.run_harness("glm54", extra_env={"PREFILL_H2D_SERVICE_ID": "bad/id"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("PREFILL_H2D_SERVICE_ID must be", result.stderr)

    def test_glm54_waits_for_all_four_ranks_and_has_no_table_to_wait_for(self):
        result, records = self.run_harness("glm54", extra_env={"TEST_READY_RANKS": "3", "TABLE_WAIT_SECS": "10"})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("runner not ready within 10s: all 4 ranks entered the request loop", result.stdout)
        self.assertFalse([record for record in records if record["kind"] == "producer"])

    def test_glm54_reads_flat_rank_logs_by_content(self):
        # The SC4 runners' layout, which run 45402728033's name-based search missed (0/4 ready while all 4 served).
        result, records = self.run_harness("glm54", extra_env={"TEST_RANKLOG_LAYOUT": "flat"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("runner ready after", result.stdout)
        self.one_record(records, "producer")

    def test_glm54_fails_fast_when_a_live_runner_writes_no_rank_log(self):
        result, records = self.run_harness("glm54", extra_env={"TEST_RANKLOG_LAYOUT": "none"})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(
            result.stdout, r"120s since tt-run launched the ranks, but no rank log under \S+: their logs land"
        )
        self.assertNotIn("runner not ready within", result.stdout)
        self.assertFalse([record for record in records if record["kind"] == "producer"])

    def test_glm54_fail_fast_grace_starts_after_ttrun_phase_1(self):
        # A slow discovery (Phase 1) writes no rank log; the grace counts only from its rankfile.
        result, _ = self.run_harness("glm54", extra_env={"TEST_RANKLOG_LAYOUT": "none", "TEST_TTRUN_PHASE1_SECS": "3"})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        waited = re.search(r"runner alive for (\d+)s, 120s since tt-run launched the ranks", result.stdout)
        self.assertIsNotNone(waited, result.stdout)
        self.assertGreater(int(waited.group(1)), 120)

    def test_glm54_names_phase_1_when_ttrun_never_launches_the_ranks(self):
        result, _ = self.run_harness(
            "glm54", extra_env={"TEST_RANKLOG_LAYOUT": "none", "TEST_TTRUN_PHASE1_SECS": "5", "TABLE_WAIT_SECS": "10"}
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("runner not ready within 10s", result.stdout)
        self.assertIn("tt-run never wrote its rankfile: Phase 1 discovery did not finish", result.stdout)

    def test_glm54_gates_the_last_ranks_output_check(self):
        # A perf-only leg still gates something: the runner is asked for the output check, and the leg passes only on
        # the last rank's ok verdict.
        result, records = self.run_harness("glm54")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.one_record(records, "runner")["env"]["PREFILL_CHECK_OUTPUT_FINITE"], "1")
        self.assertIn("OUTPUT GATE PASS: rank 3 output check ok", result.stdout)

    def test_glm54_fails_on_non_finite_output(self):
        # Fault control: the last rank found non-finite rows.
        result, _ = self.run_harness("glm54", extra_env={"TEST_OUTPUT_CHECK": "FAIL"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("OUTPUT GATE FAIL: rank 3 output check FAIL", result.stdout)

    def test_glm54_fails_when_the_output_check_did_not_run(self):
        # A leg whose last rank never reported its check cannot pass green.
        result, _ = self.run_harness("glm54", extra_env={"TEST_OUTPUT_CHECK": "none"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("OUTPUT GATE FAIL: rank 3 output check missing", result.stdout)

    def test_gated_legs_do_not_run_the_output_check(self):
        # Legs with a golden gate their PCC verdicts; the runner is not asked for the output check.
        _, records = self.run_harness("glm53")
        self.assertNotIn("PREFILL_CHECK_OUTPUT_FINITE", self.one_record(records, "runner")["env"])

    def test_glm54_demands_a_measurement(self):
        result, _ = self.run_harness("glm54", extra_env={"TEST_TPS": ""})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE FAIL", result.stdout + result.stderr)

    def test_glm54_runs_sc4_and_sc1_only(self):
        result, records = self.run_harness("glm54", config="sc1_4x4")
        self.assertEqual(result.returncode, 2)
        self.assertIn("glm54 does not support config 'sc1_4x4'", result.stderr)
        self.assertFalse(records)

    def test_runner_failure_after_successful_producer_fails(self):
        result, records = self.run_harness("glm53", runner_rc=17)
        self.one_record(records, "producer")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def failure_records(self, **kwargs):
        """Run the harness with CI_FAILURE_RECORDS set; return (result, deterministic-failure reasons)."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        extra_env = {**kwargs.pop("extra_env", {}), "CI_FAILURE_RECORDS": directory.name}
        result, _ = self.run_harness("glm53", extra_env=extra_env, **kwargs)
        return result, [path.read_text() for path in Path(directory.name).glob("*.txt")]

    def test_perf_gate_miss_marks_the_job_non_retryable(self):
        result, reasons = self.failure_records(extra_env={"TEST_TPS": "10000", "PREFILL_EXPECTED_TPS": "17000"})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn("TPS GATE FAIL", reasons[0])

    def test_perf_gate_miss_after_a_runner_failure_stays_retryable(self):
        # The verdict of a run that did not complete says nothing about the commit: keep the retry.
        result, reasons = self.failure_records(
            runner_rc=17, extra_env={"TEST_TPS": "10000", "PREFILL_EXPECTED_TPS": "17000"}
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE FAIL", result.stdout + result.stderr)
        self.assertEqual(reasons, [])

    def misses_file(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name) / "perf_misses"

    def test_a_listed_perf_miss_lets_the_next_launch_run(self):
        # The miss still fails the job (its last step reads the list) and still marks it non-retryable.
        misses = self.misses_file()
        result, reasons = self.failure_records(
            extra_env={"TEST_TPS": "10000", "PREFILL_EXPECTED_TPS": "17000", "PREFILL_PERF_MISSES": str(misses)}
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE FAIL", result.stdout + result.stderr)
        self.assertEqual(len(reasons), 1, reasons)
        self.assertRegex(misses.read_text(), r"^glm53_\S+: perf gate rc=[1-9]")

    def test_a_perf_miss_is_listed_only_when_everything_else_passed(self):
        cases = {
            "runner failure": {"runner_rc": 17},
            "pcc failure": {"verdict": "false"},
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                misses = self.misses_file()
                result, _ = self.run_harness(
                    "glm53",
                    extra_env={
                        "TEST_TPS": "10000",
                        "PREFILL_EXPECTED_TPS": "17000",
                        "PREFILL_PERF_MISSES": str(misses),
                    },
                    **kwargs,
                )
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(misses.exists(), misses.read_text() if misses.exists() else "")

    def test_perf_gate_pass_records_nothing(self):
        result, reasons = self.failure_records(extra_env={"TEST_TPS": "17000", "PREFILL_EXPECTED_TPS": "17500"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(reasons, [])


def _load_perf_gate():
    spec = importlib.util.spec_from_file_location("perf_gate", HARNESS.with_name("perf_gate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PerfGateTableTests(unittest.TestCase):
    """perf_gate.py against a baseline table, in-process, without the shell harness."""

    perf_gate = _load_perf_gate()

    TABLE = {
        "margin": {"throughput_tok_s": 0.015, "ttft_s": 0.015, "chunk_time_ms": 0.1},
        "baselines": {
            "legacy": {"sc1": {"probe": "@55k", "14kw": {"throughput_tok_s": 10000}}},
            "multi": {
                "sc1": {
                    "margin": {"@5k": {"throughput_tok_s": 0.07}},
                    "14kw": {"@5k": {"throughput_tok_s": 20000}, "@55k": {"throughput_tok_s": 10000}},
                }
            },
        },
    }

    def test_sc1_serial_and_packed_gate_every_reported_metric(self):
        table = json.loads(HARNESS.with_name("perf_baselines.json").read_text())
        for model, config, midpoint, tail in (
            ("kimi_k3_1", "sc1", "@512k", "@1M"),
            ("mistral_5_flash", "sc1_4x4_perf", "@510k", "@1020k"),
        ):
            for leg in (config, f"{config}_packed"):
                with self.subTest(model=model, config=leg):
                    gates = dict(self.perf_gate.lookup(table, model, leg, "14kw"))
                    self.assertEqual(set(gates), {"@2k", "@50k", "@100k", "@252k", midpoint, tail})
                    for label, metrics in gates.items():
                        expected = {"throughput_tok_s", "chunk_time_ms"}
                        if label != "@2k":  # The runner reports TTFT only after the first chunk.
                            expected.add("ttft_s")
                        self.assertEqual(set(metrics), expected, label)

    def gate(self, model, throughput, power="14kw", extra_args=(), env=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "table.json").write_text(json.dumps(self.TABLE))
        perf_json = root / "run_sc1.json"
        index = {"@5k": 0, "@55k": 10, "@1M": 200}
        perf_json.write_text(json.dumps({"chunk_index": index, "throughput_tok_s": throughput}))
        argv = ["perf_gate.py", str(perf_json), "--table", str(root / "table.json"), "--model", model]
        argv += ["--config", "sc1"] + (["--power", power] if power else []) + list(extra_args)
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.dict(
                # CI_FAILURE_RECORDS blanked unless a test sets it: these deliberate gate failures must never
                # mark the CI job running this suite as non-retryable.
                os.environ,
                {"PREFILL_SUMMARIES": str(root / "summaries"), "CI_FAILURE_RECORDS": "", **(env or {})},
            ),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            returncode = self.perf_gate.main()
        result = types.SimpleNamespace(returncode=returncode, stdout=out.getvalue(), stderr=err.getvalue())
        verdicts = root / "summaries" / "perf" / "run_sc1_gate.md"
        return result, verdicts.read_text() if verdicts.exists() else ""

    def test_legacy_entry_gates_only_its_probe(self):
        result, verdicts = self.gate("legacy", {"@5k": 1.0, "@55k": 10000})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE @55k", result.stdout)
        self.assertNotIn("TPS GATE @5k", result.stdout)
        self.assertIn("| @55k | TPS (tok/s) | 10,000 |", verdicts)

    def test_every_probe_is_gated(self):
        # Within the deepest band but 25% slow at @5k: a deepest-only gate would pass this.
        result, verdicts = self.gate("multi", {"@5k": 15000, "@55k": 10000})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE @5k", result.stdout)
        self.assertIn("TPS GATE @55k", result.stdout)
        self.assertIn("| @5k | TPS (tok/s) | 15,000 |", verdicts)
        self.assertIn("| FAIL |", verdicts)

    def test_per_probe_margin_overrides_table_margin(self):
        # 5% slow at @5k: inside its 7% override, outside the table's 1.5%; @55k keeps the table's.
        result, _ = self.gate("multi", {"@5k": 19000, "@55k": 10000})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE @5k: 19,000 tok/s vs 20,000 +/- 7%", result.stdout)
        self.assertIn("TPS GATE @55k: 10,000 tok/s vs 10,000 +/- 1.5%", result.stdout)

    def test_missing_gated_probe_fails(self):
        result, _ = self.gate("multi", {"@55k": 10000})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("no finite throughput_tok_s at @5k", result.stderr)

    def gate_records(self, model, throughput, **kwargs):
        """gate() with CI_FAILURE_RECORDS set; return (result, deterministic-failure reasons)."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = {**kwargs.pop("env", {}), "CI_FAILURE_RECORDS": directory.name}
        with mock.patch.object(sys, "path", [str(HARNESS.parents[6]), *sys.path]):
            result, _ = self.gate(model, throughput, env=env, **kwargs)
        return result, [path.read_text() for path in Path(directory.name).glob("*.txt")]

    def test_out_of_band_verdict_is_recorded(self):
        result, reasons = self.gate_records("multi", {"@5k": 20000, "@55k": 5000})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn("TPS GATE FAIL", reasons[0])

    def test_context_change_is_recorded(self):
        _, reasons = self.gate_records("multi", {"@5k": 20000, "@55k": 10000, "@1M": 5000})
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn("the context length changed", reasons[0])

    def test_missing_measurement_and_misrouted_host_stay_retryable(self):
        for throughput, power in (({"@55k": 10000}, "14kw"), ({"@5k": 20000, "@55k": 10000}, "8kw")):
            with self.subTest(throughput=throughput, power=power):
                result, reasons = self.gate_records("multi", throughput, power=power)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(reasons, [])

    def test_missing_deepest_probe_stays_retryable(self):
        # Only @5k was measured on a leg baselined at @55k: a lost deep sample, not a known context change.
        result, reasons = self.gate_records("legacy", {"@5k": 20000})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("the deeper probes were not measured", result.stderr)
        self.assertEqual(reasons, [])

    def test_deeper_context_than_baseline_fails(self):
        result, _ = self.gate("multi", {"@5k": 20000, "@55k": 10000, "@1M": 5000})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("the context length changed", result.stderr)

    def test_baselined_leg_on_unbaselined_power_class_fails(self):
        # An sc1 perf leg baselined on 14kw only must not pass ungated on an 8kw host.
        result, verdicts = self.gate("multi", {"@5k": 20000, "@55k": 10000}, power="8kw")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("baselined on 14kw only but this host is 8kw", result.stderr)
        self.assertIn("FAIL: multi sc1 is baselined on 14kw only", verdicts)

    def test_unreadable_power_class_fails_without_blaming_the_runner(self):
        # The harness falls back to probing locally when the remote probe fails; with no tt-smi the TDP is
        # unreadable, which says nothing about the host's power class.
        with mock.patch.object(sys, "path", [str(HARNESS.parents[6]), *sys.path]):
            result, verdicts = self.gate("multi", {"@5k": 20000, "@55k": 10000}, power="", env={"PATH": ""})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("power class could not be determined", result.stderr)
        self.assertNotIn("misrouted", result.stderr)
        self.assertIn("could not be determined", verdicts)

    def test_expected_tps_gates_the_deepest_probe(self):
        result, verdicts = self.gate("unknown", {"@5k": 1.0, "@55k": 10000}, extra_args=["--expected-tps", "10000"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE @55k", result.stdout)
        self.assertNotIn("TPS GATE @5k", result.stdout)
        self.assertIn("| @55k | TPS (tok/s) | 10,000 |", verdicts)

    def test_require_without_baseline_reports(self):
        result, verdicts = self.gate("unknown", {"@5k": 1.0, "@55k": 10000}, extra_args=["--require", "1"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS: 10,000 tok/s @55k", result.stdout)
        self.assertIn("reporting, not gating", result.stdout)
        self.assertEqual(verdicts, "")

    def test_require_baseline_fails_an_unbaselined_leg_and_lists_its_probes(self):
        result, verdicts = self.gate(
            "unknown", {"@5k": 20000, "@55k": 10000}, extra_args=["--require", "1", "--require-baseline", "1"]
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("PERF GATE FAIL: unknown sc1 has no baseline", result.stdout + result.stderr)
        self.assertIn("TPS @5k: 20,000 tok/s (no baseline)", result.stdout)
        self.assertIn("| @55k | TPS (tok/s) | 10,000 | - | FAIL (no baseline) |", verdicts)
        # A missing baseline repeats on a re-run, so auto-retry skips it.
        _, reasons = self.gate_records("unknown", {"@5k": 20000, "@55k": 10000}, extra_args=["--require-baseline", "1"])
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn("has no baseline", reasons[0])

    def test_require_baseline_still_gates_a_baselined_leg(self):
        result, _ = self.gate("legacy", {"@5k": 1.0, "@55k": 10000}, extra_args=["--require-baseline", "1"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("TPS GATE PASS", result.stdout)

    def test_unbaselined_leg_is_not_gated(self):
        result, _ = self.gate("unknown", {"@5k": 1.0, "@55k": 1.0}, power="8kw")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("GATE", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
