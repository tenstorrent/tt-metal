# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The TCP bridge on one host, no device and no MPI: a stand-in receiver fills the relay's local ring, the relay streams
each micro-batch to the sink over localhost, the sink writes it into the "trainer's" ring, and a stand-in trainer checks
every byte and every metadata field, over more micro-batches than either ring has slots."""

import os
import subprocess
import sys
import threading
import time

import numpy as np

SOURCES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "sources"))
sys.path.insert(0, SOURCES)

from dflash_taps.shm_ring import ShmTapRing  # noqa: E402

SHAPE = dict(slots=3, seqs=4, taps=6, context=64, hidden=256, dp=4)


def _fill(arr, mb):
    rng = np.random.default_rng(mb)
    arr[...] = rng.integers(0, 65535, arr.shape, dtype=np.uint16)


def test_bridge_moves_every_byte_in_order(tmp_path):
    env = dict(os.environ, PYTHONPATH=SOURCES)
    s = SHAPE
    common = [
        "--slots",
        str(s["slots"]),
        "--seqs",
        str(s["seqs"]),
        "--taps",
        str(s["taps"]),
        "--context",
        str(s["context"]),
        "--hidden",
        str(s["hidden"]),
        "--layout",
        "device",
        "--dp",
        str(s["dp"]),
        "--streams",
        "3",
        "--timeout-s",
        "60",
        "--log-every",
        "1",
    ]
    trainer = ShmTapRing(
        str(tmp_path / "trainer"),
        s["slots"],
        s["seqs"],
        s["taps"],
        s["context"],
        s["hidden"],
        create=True,
        timeout_s=60,
        layout="device",
        dp=s["dp"],
        stall_s=20,
    )
    rdv = str(tmp_path / "rdv")
    mbs = 10
    sink = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dflash_taps.bridge",
            "sink",
            "--ring",
            str(tmp_path / "trainer"),
            "--rendezvous",
            rdv,
            "--advertise",
            "127.0.0.1",
        ]
        + common,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    relay = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dflash_taps.bridge",
            "relay",
            "--ring",
            str(tmp_path / "local"),
            "--rendezvous",
            rdv,
            "--mbs",
            str(mbs),
        ]
        + common,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def receiver():  # the MPI receiver's part: fill the relay's ring slot by slot and publish
        local = ShmTapRing(
            str(tmp_path / "local"),
            s["slots"],
            s["seqs"],
            s["taps"],
            s["context"],
            s["hidden"],
            create=False,
            timeout_s=60,
            layout="device",
            dp=s["dp"],
        )
        for mb in range(mbs):
            while not local.can_fill(mb):
                time.sleep(0.001)
            _fill(local.taps[local.slot(mb)], mb)
            ids = np.arange(s["seqs"], dtype=np.uint64) + mb * s["seqs"]
            local.publish(
                mb,
                ids,
                ids + 1000,
                np.full(s["seqs"], 7 + mb, np.uint32),
                np.full((s["seqs"], s["context"]), mb, np.int32),
            )

    t = threading.Thread(target=receiver)
    t.start()
    want = np.empty((s["seqs"], s["taps"], s["context"], s["hidden"]), np.uint16)
    for mb in range(mbs):
        e = trainer.wait(mb)
        _fill(want, mb)
        assert np.array_equal(np.asarray(e["taps"]), want), mb
        ids = np.arange(s["seqs"]) + mb * s["seqs"]
        assert list(e["seq_ids"]) == list(ids) and list(e["dataset_index"]) == list(ids + 1000), mb
        assert list(e["valid_rows"]) == [7 + mb] * s["seqs"] and (e["tokens"] == mb).all(), mb
        time.sleep(0.01)  # a slower trainer: the sink must wait for free slots
        trainer.consume(mb)
    t.join(timeout=30)
    r_out, _ = relay.communicate(timeout=60)
    s_out, _ = sink.communicate(timeout=60)
    print(r_out, s_out)
    assert relay.returncode == 0 and sink.returncode == 0, r_out + s_out
    assert f"done: {mbs} micro-batches" in r_out


def test_trainer_fails_fast_when_the_sink_dies(tmp_path, expect_error):
    """The sink is killed mid-stream: its heartbeat stops and the trainer's wait fails within its stall limit."""
    import pytest

    env = dict(os.environ, PYTHONPATH=SOURCES)
    s = SHAPE
    common = [
        "--slots",
        str(s["slots"]),
        "--seqs",
        str(s["seqs"]),
        "--taps",
        str(s["taps"]),
        "--context",
        str(s["context"]),
        "--hidden",
        str(s["hidden"]),
        "--layout",
        "device",
        "--dp",
        str(s["dp"]),
        "--streams",
        "2",
        "--timeout-s",
        "60",
    ]
    trainer = ShmTapRing(
        str(tmp_path / "trainer"),
        s["slots"],
        s["seqs"],
        s["taps"],
        s["context"],
        s["hidden"],
        create=True,
        timeout_s=60,
        layout="device",
        dp=s["dp"],
        stall_s=3,
    )
    rdv = str(tmp_path / "rdv")
    sink = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dflash_taps.bridge",
            "sink",
            "--ring",
            str(tmp_path / "trainer"),
            "--rendezvous",
            rdv,
            "--advertise",
            "127.0.0.1",
        ]
        + common,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    while not os.path.exists(rdv):
        time.sleep(0.05)
    time.sleep(1.0)  # a few heartbeats
    sink.kill()
    t0 = time.monotonic()
    with expect_error(TimeoutError, "silent"):
        trainer.wait(0)
    assert time.monotonic() - t0 < 10
