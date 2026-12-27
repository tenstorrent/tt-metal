# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""How much DRAM the served build leaves, and whether its traces fit into the trace region: counted on the boards, nothing estimated.

  python -u tests/test_p_room.py [pairs] [far] [trace=BYTES]     (tools/djob.sh)

The settings are the server's: serve/vllm_main.py --dry-run prints them, the plugin's own function opens the mesh with them, and the
device model is built and warmed up as the plugin does it. trace: the trace region instead of the server's. pairs: with
HY41_PAIRS=1, two chunks of 2048 at once. far: the build must have a second trace per chunk size (item A). What is not named must not be
in the build. Printed after allocate() and after both warm-ups: free DRAM per bank, its
largest piece, the trace region's fill beside its size.
Fails if, with the trace region taken out, less than 100 MB a chip are left in one piece per bank (12.5 MB in each of 8), if the
traces do not fit, or if the build is not the served one (three chunk sizes, both user programs, fitted experts, no drafter unless
HY41_SPEC asks for it). The line with "checksum" is that of the settings but for the trace region and HY41_PAIRS: two builds are compared at
equal ones."""
import glob, json, os, subprocess, sys, time, zlib

HERE = "models.autoports.tencent_hy4_1_flash."
SNAP = glob.glob(os.environ.get("HF_HOME", "/home/ttuser/bringup-hy41-opus56/hf") + "/hub/models--tencent--Hy4.1-flash/snapshots/*")[0]
DEFAULT, NEED = 50_000_000, 100_000_000  # the plugin's trace region if the settings name none (device_params_from_tt_config)


def server():
    """-> (vLLM's arguments, environment) as serve/vllm_main.py would start it; a process of its own, over before the boards are opened"""
    o = subprocess.run([sys.executable, "-m", HERE + "serve.vllm_main", "--model", SNAP, "--dry-run"], capture_output=True, text=True, env={**os.environ, "PYTHONSAFEPATH": "1"})
    line = lambda k: next(json.loads(v[len(k) :]) for v in o.stdout.splitlines() if v.startswith(k))
    try:
        return line("vllm argv: "), line("env: ")
    except StopIteration:
        raise RuntimeError(f"no settings from serve/vllm_main.py: {o.stdout[-500:]} {o.stderr[-1500:]}")


def main(trace, pairs, far):
    argv, env = server()
    os.environ.update(env)
    flag = lambda k: argv[argv.index(k) + 1]
    tt, length, slots = json.loads(flag("--additional-config"))["tt"], int(flag("--max-model-len")), int(flag("--max-num-seqs"))
    ours = {k: v for k, v in sorted(os.environ.items()) if k.startswith("HY41_") and k != "HY41_PAIRS"}
    said = json.dumps([{k: v for k, v in tt.items() if k != "trace_region_size"}, length, slots, ours], sort_keys=True)
    os.environ["HY41_PAIRS"] = str(int(pairs))
    if trace:
        tt = {**tt, "trace_region_size": trace}

    import ttnn
    from vllm_tt_plugin.worker import close_mesh_device, device_params_from_tt_config, open_mesh_device

    from models.autoports.tencent_hy4_1_flash.tools.dram_free import report
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.weights import image

    region, bad, t0 = device_params_from_tt_config(tt, tt["trace_mode"])["trace_region_size"], [], time.time()
    m = open_mesh_device(tt, tt["trace_mode"])
    try:
        plan = DeviceBackend.plan(None, m.get_num_devices(), length, slots)
        blocks = -(-plan.pool_tokens // plan.kv_block) + slots  # the plugin adds one block a slot for the tokens to come: 6,160 in the server's log
        print(f"RES settings: {tt}; trace region {region} bytes; {plan}; {blocks} blocks in the pool; HY41_PAIRS={int(pairs)}, other HY41_ variables set: {ours}", flush=True)
        print(f"RES checksum of the settings but for the trace region and the pairs: {zlib.crc32(said.encode()):08x}", flush=True)
        report(m, "mesh open", NEED)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(blocks)
        report(m, "after allocate()", NEED)
        b.warmup(False)
        report(m, "after warmup(False)", NEED)
        try:
            b.warmup(True)
        except Exception as e:
            report(m, "where the capture failed", NEED)
            print(f"RES FAIL: warmup(True) with a trace region of {region} bytes: {" ".join(str(e).split())[:500]}", flush=True)
            raise
        room = report(m, "after warmup(True)", NEED)
        t = ttnn.get_memory_view(m, ttnn.BufferType.TRACE)
        fill, chains = t.total_bytes_allocated_per_bank * t.num_banks, b.pre.chains if b.pre else {}
        second = sorted(T for T, c in chains.items() if getattr(c, "tids_far", None))
        pair = bool(getattr(getattr(b.pre, "pair", None), "tids", None))
        print(f"RES programs: one user, {'16 users' if b.sixteen else 'NOT 16 users'}, drafts {b.drafts if b.spec else 'off'}, chunk sizes {sorted(chains)}, pairs {'on' if pair else 'off'}, second trace for {second}, experts {image.RECIPE or 'plain'}; {time.time() - t0:.0f} s", flush=True)
        print(f"RES traces fill {fill} bytes a chip, {100 * fill / region:.1f} % of the region of {region}; {100 * fill / DEFAULT:.1f} % of the plugin's default of {DEFAULT}" + (f": needs trace_region_size, at least {fill}" if fill > DEFAULT else ""), flush=True)
        want = {128, 512, 2048}
        checks = [("DRAM", room), ("traces do not fit", fill <= region), ("chunk sizes", set(chains) == want), ("16 users", b.sixteen is not None), ("drafter", (b.spec is not None) == bool(b.drafts)),
                  ("experts not fitted", bool(image.RECIPE)), ("pairs", pair == pairs), ("second trace", set(second) == (want if far else set()))]  # fmt: skip
        bad = [k for k, ok in checks if not ok]
        b.close()
    finally:
        close_mesh_device(m, tt)
    print("RES", "FAIL" if bad else "PASS", bad, flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    words, trace = sys.argv[1:], 0
    for w in words:
        if w.startswith("trace="):
            trace = int(w[6:])
        elif w not in ("pairs", "far"):
            sys.exit(f"unknown word {w}")
    main(trace, "pairs" in words, "far" in words)
