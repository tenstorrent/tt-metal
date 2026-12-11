# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The production tap feeder on one host, no device: forwarders (``python -m dflash_taps.forwarder``, synthetic
readers) for the prefill stages that own taps, the receiver sidecar landing TP column segments straight in the
per-device layout of a shared-memory ring, and a consumer standing in for the trainer that checks every byte.

Needs ``mpirun`` and mpi4py (``DFLASH_TAPS_MPIRUN``, ``DFLASH_TAPS_PYTHONPATH`` to point at them)."""

import os
import shutil
import subprocess
import sys
import time

import pytest

SOURCES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "sources"))
MPIRUN = os.environ.get("DFLASH_TAPS_MPIRUN") or shutil.which("mpirun") or "/opt/openmpi-v5.0.7-ulfm/bin/mpirun"
LAYERS = "7,23,51,67,83"
SHAPE = dict(context=256, hidden=512, seqs=8, dp=4, tp=8)

CONSUMER = r"""
import sys, time
import numpy as np
from dflash_taps import synthetic
from dflash_taps.shm_ring import ShmTapRing
from dflash_taps.transport import TapsConfig

path, slots, mbs, stall_s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
C, H, N, DP, TP = {context}, {hidden}, {seqs}, {dp}, {tp}
cfg = TapsConfig(tap_layers=({layers}), context=C, hidden=H, seqs_per_micro_batch=N, blocks=TP, layout="device", dp=DP)
ring = ShmTapRing(path, slots, N, 5, C, H, create=True, timeout_s=120, layout="device", dp=DP, stall_s=stall_s)
print("[consumer] ring created", flush=True)
per, h = N // DP, H // TP
want = np.empty((C, H), np.uint16)
for mb in range(mbs):
    e = ring.wait(mb)
    dev = e["taps"].reshape(DP, TP, per, 5, C, h)
    for i, n in enumerate(e["seq_ids"]):
        assert n == mb * N + i, (mb, i, n)
        m = synthetic.meta(int(n), cfg)
        assert e["valid_rows"][i] == m.valid_rows, (n, e["valid_rows"][i])
        assert np.array_equal(e["tokens"][i, : m.valid_rows], synthetic.tokens(int(n), cfg)[: m.valid_rows]), n
        for t in range(5):
            synthetic.fill_tap_finite(want, int(n), t)
            for d in range(TP):
                got = dev[i // per, d, i % per, t]
                if not np.array_equal(got, want[:, d * h : (d + 1) * h]):
                    raise SystemExit(f"[consumer] FAIL seq {{n}} tap {{t}} segment {{d}} differs")
    time.sleep(0.02)  # a slower consumer than the senders: the credit window must hold them back
    ring.consume(mb)
print(f"[consumer] PASS {{mbs}} micro-batches byte-exact", flush=True)
""".format(
    **SHAPE, layers=LAYERS
)


def _need_mpi():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [SOURCES, os.environ.get("DFLASH_TAPS_PYTHONPATH", ""), env.get("PYTHONPATH", "")])
    )
    if not os.path.exists(MPIRUN):
        pytest.skip("no mpirun")
    if subprocess.run([sys.executable, "-c", "import mpi4py.MPI"], env=env, capture_output=True).returncode:
        pytest.skip("no mpi4py (set DFLASH_TAPS_PYTHONPATH)")
    env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1", OMPI_MCA_btl="self,tcp")
    return env


def _run(
    tmp_path,
    split,
    stages,
    mbs,
    slots=4,
    extra=None,
    stall_s=5.0,
    consumer_stall_s=None,
    receiver_stall_s=None,
    timeout=300,
):
    """Forwarders for ``stages`` (rank i = stages[i]) + the receiver, and the consumer outside MPI. ``extra``: per-stage
    forwarder flags. Returns (mpirun result, consumer result, seconds until mpirun exited)."""
    env = _need_mpi()
    ring = str(tmp_path / "ring")
    consumer = tmp_path / "consumer.py"
    consumer.write_text(CONSUMER)
    c = SHAPE
    common = ["--tap-layers", LAYERS, "--context", str(c["context"]), "--hidden", str(c["hidden"])]
    common += ["--seqs-per-mb", str(c["seqs"]), "--blocks", str(c["tp"]), "--layout", "device", "--dp", str(c["dp"])]
    cmd = [MPIRUN, "--oversubscribe", "--bind-to", "none", "--mca", "pml", "ob1"]
    for k, s in enumerate(stages):
        if k:
            cmd.append(":")
        cmd += ["-np", "1", sys.executable, "-m", "dflash_taps.forwarder", "--stage", str(s), "--layer-split", split]
        cmd += common + ["--reader", "synthetic", "--sequences", str(mbs * c["seqs"]), "--timeout-s", "120"]
        cmd += ["--stall-s", str(stall_s)] + (extra or {}).get(s, [])
    cmd += [":", "-np", "1", sys.executable, "-m", "dflash_taps.receiver", "--tap-ring", ring, "--ring", str(slots)]
    cmd += common + ["--timeout-s", "120", "--stall-s", str(receiver_stall_s or stall_s)]
    t0 = time.monotonic()
    cons = subprocess.Popen(
        [sys.executable, str(consumer), ring, str(slots), str(mbs), str(consumer_stall_s or 1e9)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    mpi = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    dt = time.monotonic() - t0  # until the taps world is down
    try:
        out, _ = cons.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        cons.kill()
        out, _ = cons.communicate()
    print(mpi.stdout[-6000:], mpi.stderr[-3000:], out[-2000:], sep="\n")
    return mpi, (cons.returncode, out), dt


@pytest.mark.parametrize(
    "split, stages",
    [("24,24,24,21", [0, 1, 2, 3]), ("25,23,23,22", [0, 2, 3])],  # 7 | 23 | 51,67 | 83; then 7,23 | - | 51,67 | 83
)
def test_feeder_assembles_skewed_ranks_byte_exact(tmp_path, split, stages):
    """Each stage reads at its own pace (jitter; the last stage starts late, so it lags the others by several
    sequences), the receiver assembles every sequence from all of them, and the consumer finds every TP segment of
    every tap in place, in a ring whose credit window (4 slots x 8 sequences) is the only flow control."""
    lag = {stages[-1]: ["--start-lag-s", "1.0"]}
    extra = {s: ["--delay-s", "0.005", "--jitter-s", "0.02"] + lag.get(s, []) for s in stages}
    mpi, (crc, out), _ = _run(tmp_path, split, stages, mbs=6, extra=extra)
    assert mpi.returncode == 0, mpi.stdout[-3000:] + mpi.stderr[-3000:]
    assert crc == 0 and "PASS 6 micro-batches" in out, out
    assert "longest sequence assembly" in mpi.stdout


@pytest.mark.parametrize("detector", ["forwarder", "receiver"])
def test_feeder_fails_fast_on_stalled_reader(tmp_path, detector):
    """Stage 2's reader hangs at sequence 10: the taps world aborts within the stall limit. Either its own forwarder's
    read watchdog fires (naming the stage, tap and sequence) or, with that watchdog set long, the receiver's
    per-sequence deadline does (naming the rank and every block of the sequence still missing)."""
    fwd_stall, rx_stall = (3.0, 60.0) if detector == "forwarder" else (60.0, 3.0)
    mpi, _, dt = _run(
        tmp_path,
        "24,24,24,21",
        [0, 1, 2, 3],
        mbs=4,
        extra={2: ["--stall-at", "10"]},
        stall_s=fwd_stall,
        receiver_stall_s=rx_stall,
        consumer_stall_s=3.0,
    )
    text = mpi.stdout + mpi.stderr
    assert mpi.returncode != 0
    if detector == "forwarder":
        assert "stage 2: reading tap 51 of seq 10 stalled" in text, text[-3000:]
    else:
        assert "seq 10 stalled: rank 2: tap 51 block 0" in text and "tap 67" in text, text[-3000:]
    assert dt < 30, dt


def test_trainer_fails_fast_when_the_receiver_dies(tmp_path):
    """Stage 3's forwarder dies at sequence 10. The taps world goes down, and the consumer (the trainer's ring wait)
    reports the silent receiver within its stall limit instead of waiting out its timeout."""
    mpi, (crc, out), dt = _run(
        tmp_path, "24,24,24,21", [0, 1, 2, 3], mbs=4, extra={3: ["--die-at", "10"]}, stall_s=3.0, consumer_stall_s=3.0
    )
    assert mpi.returncode != 0
    assert crc != 0 and "silent" in out, out
    assert dt < 30, dt


CONSUMER6 = r"""
import json, sys, time
import numpy as np
from dflash_taps import synthetic
from dflash_taps.schedule import load
from dflash_taps.shm_ring import ShmTapRing

path, slots, mbs, trace = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
C, H, N, DP, TP, T = 256, 512, 4, 4, 8, 6
seqs, toks = load(trace)
ring = ShmTapRing(path, slots, N, T, C, H, create=True, timeout_s=120, layout="device", dp=DP)
print("[consumer] ring created", flush=True)
per, h = N // DP, H // TP
want = np.empty((C, H), np.uint16)
for mb in range(mbs):
    e = ring.wait(mb)
    dev = e["taps"].reshape(DP, TP, per, T, C, h)
    for i, n in enumerate(e["seq_ids"]):
        n = int(n)
        assert n == mb * N + i, (mb, i, n)
        s = seqs[n]
        assert int(e["dataset_index"][i]) == s["seq_id"], (n, e["dataset_index"][i], s)
        assert int(e["valid_rows"][i]) == s["length"], (n, e["valid_rows"][i], s)
        assert np.array_equal(e["tokens"][i, : s["length"]], toks[n, : s["length"]]), n
        assert not e["tokens"][i, s["length"]:].any(), n
        for t in range(T):
            synthetic.fill_tap_finite(want, n, t)
            for d in range(TP):
                if not np.array_equal(dev[i // per, d, i % per, t], want[:, d * h : (d + 1) * h]):
                    raise SystemExit(f"[consumer] FAIL seq {n} tap {t} segment {d} differs")
    ring.consume(mb)
print(f"[consumer] PASS {mbs} micro-batches byte-exact", flush=True)
"""


def test_feeder_six_taps_one_sequence_per_replica_from_a_schedule(tmp_path):
    """The post-train shape: RadixArk's 6 taps (stage 3 owns 83 and 91), one sequence per dp replica per micro-batch,
    sequences taken from a ``dflash_taps.schedule`` trace (variable lengths). Every micro-batch carries the schedule's
    ids as dataset_index, each sequence's length as valid_rows, its tokens (0 past the length) and every TP segment
    of every tap byte for byte."""
    import json

    import numpy as np

    env = _need_mpi()
    C, mbs = 256, 5
    run = tmp_path / "run"
    (run / "generations").mkdir(parents=True)
    (run / "schedule").mkdir()
    rng = np.random.default_rng(0)
    order = [int(x) for x in rng.permutation(1000)[: 4 * mbs]]
    for s in order:
        np.save(run / "generations" / f"{s}.npy", rng.integers(1, 1000, int(rng.integers(40, C + 1))))
    json.dump(order, open(run / "schedule" / "epoch-0.json", "w"))
    trace = tmp_path / "trace"
    sys.path.insert(0, SOURCES)
    from dflash_taps.schedule import build

    build(run, 0, trace, context=C, extra=0)
    ring = str(tmp_path / "ring")
    consumer = tmp_path / "consumer6.py"
    consumer.write_text(CONSUMER6)
    common = ["--tap-layers", "7,23,51,67,83,91", "--context", str(C), "--hidden", "512", "--seqs-per-mb", "4"]
    common += ["--blocks", "8", "--layout", "device", "--dp", "4"]
    cmd = [MPIRUN, "--oversubscribe", "--bind-to", "none", "--mca", "pml", "ob1"]
    for k, s in enumerate([0, 1, 2, 3]):
        if k:
            cmd.append(":")
        cmd += ["-np", "1", sys.executable, "-m", "dflash_taps.forwarder", "--stage", str(s), "--layer-split"]
        cmd += ["24,24,24,21"] + common + ["--reader", "synthetic", "--sequences", str(4 * mbs), "--timeout-s", "120"]
        cmd += ["--stall-s", "10", "--schedule-trace", str(trace), "--delay-s", "0.003", "--jitter-s", "0.01"]
    cmd += [":", "-np", "1", sys.executable, "-m", "dflash_taps.receiver", "--tap-ring", ring, "--ring", "3"]
    cmd += common + ["--timeout-s", "120", "--stall-s", "10"]
    cons = subprocess.Popen(
        [sys.executable, str(consumer), ring, "3", str(mbs), str(trace)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    mpi = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    out, _ = cons.communicate(timeout=60)
    print(mpi.stdout[-4000:], mpi.stderr[-2000:], out[-2000:], sep="\n")
    assert mpi.returncode == 0, mpi.stdout[-3000:] + mpi.stderr[-3000:]
    assert cons.returncode == 0 and f"PASS {mbs} micro-batches" in out, out


def test_schedule_trace_of_a_resumed_run_skips_the_steps_before_its_checkpoint(tmp_path, expect_error):
    """``skip`` leaves out the first sequences of the (limited) order and pads what is left to whole micro-batches,
    so a resumed run's prefill streams exactly the sequences of the steps train.py --resume still has to run."""
    import json

    import numpy as np

    run = tmp_path / "run"
    (run / "generations").mkdir(parents=True)
    (run / "schedule").mkdir()
    order = [7, 3, 9, 1, 4, 8, 2, 6, 5, 0]
    for s in order:
        np.save(run / "generations" / f"{s}.npy", np.arange(1, 6) + s)
    json.dump(order, open(run / "schedule" / "epoch-0.json", "w"))
    sys.path.insert(0, SOURCES)
    from dflash_taps.schedule import FILLER, build

    seqs = build(run, 0, tmp_path / "trace", context=8, extra=1, limit=8, skip=4)
    assert [s["seq_id"] for s in seqs] == [4, 8, 2, 6] + [FILLER] * 4
    with expect_error(ValueError, "no sequences left"):
        build(run, 0, tmp_path / "t2", context=8, limit=8, skip=8)


def test_tap_gate_survives_the_runner_removing_its_counter(tmp_path):
    """The runner's tap setup removes a stale /dev/shm/k31_tap_done when it exports its services; a forwarder that
    connected first loses the counter it just made. The next drain must publish it again, or the runner's gate never
    sees a drain and the prefill stalls on its third replay (job 233513)."""
    import numpy as np

    sys.path.insert(0, SOURCES)
    from dflash_taps.forwarder import TapGate

    done = str(tmp_path / "k31_tap_done")
    gate = TapGate(done, str(tmp_path / "k31_tap_eager"))
    os.remove(done)  # the runner's setup
    gate.bump()
    runner_view = np.memmap(done, dtype=np.int64, mode="r", shape=(1,))
    assert int(runner_view[0]) == 1
    gate.bump()
    gate.bump()
    assert int(runner_view[0]) == 3  # the same file from then on: the runner keeps its mapping
