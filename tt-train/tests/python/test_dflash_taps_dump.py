# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The offline taps dump: four forwarders (``--sink dump --dump-parts``) write each sequence's owned taps trimmed to
its length, ``dflash_taps.assemble`` joins them into one ``<seq_id>.safetensors`` per sequence in the layout
``train.py`` reads, deletes the parts, and keeps one fsynced ``index.jsonl``. CPU only, no MPI."""

import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

SOURCES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "sources"))
sys.path.insert(0, SOURCES)

TAPS = [7, 23, 51, 67, 83, 91]
SPLIT = "24,24,24,21"


def _run(tmp_path, n_train=6, n_heldout=3, C=64):
    """A run dir: index.jsonl (train ids = line numbers, held-out = 1_000_000 + line) and generations/<id>.npy."""
    run = tmp_path / "run"
    (run / "generations").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_train + n_heldout):
        sid, split = (i, "train") if i < n_train else (1_000_000 + i, "heldout")
        length = int(rng.integers(8, C + 1))
        np.save(run / "generations" / f"{sid}.npy", rng.integers(1, 1000, length))
        rows.append(dict(seq_id=sid, split=split, length=length, loss_start=1, loss_end=length))
    with open(run / "index.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return run, {r["seq_id"]: r["length"] for r in rows}


def _part(parts, sid, layer, x):
    np.save(parts / f"{sid}.tap{layer}.npy", x)


def test_assembler_joins_trims_indexes_and_deletes_parts(tmp_path):
    from dflash_taps.assemble import Assembler, read_bf16_safetensors, remaining

    run, lengths = _run(tmp_path)
    lat = tmp_path / "latents"
    asm = Assembler(run, lat, "heldout", TAPS, hidden=16)
    sid = min(s for s in lengths if s >= 1_000_000)
    L = lengths[sid]
    want = np.stack([np.full((L, 16), 0x3F80 + t, np.uint16) for t in range(len(TAPS))])
    for t, layer in enumerate(TAPS[:-1]):
        _part(asm.parts, sid, layer, want[t])
    assert asm.sweep() == 0  # five of six taps: not yet
    _part(asm.parts, sid, TAPS[-1], want[-1])
    assert asm.sweep() == 1
    got, meta = read_bf16_safetensors(lat / "heldout" / f"{sid}.safetensors")
    assert got.shape == (len(TAPS), L, 16) and meta["length"] == str(L)
    assert np.array_equal(got, want)
    assert os.listdir(asm.parts) == []
    idx = [json.loads(l) for l in open(lat / "index.jsonl")]
    assert [(r["seq_id"], r["split"], r["length"]) for r in idx] == [(sid, "heldout", L)]
    assert sid not in remaining(run, lat, "heldout") and len(remaining(run, lat, "heldout")) == 2
    c = asm.counts()
    assert (c["final_files"], c["of"], c["parts_left"], c["errors"]) == (1, 3, 0, 0)


def test_assembler_refuses_a_part_whose_length_disagrees_with_the_index(tmp_path):
    from dflash_taps.assemble import Assembler

    run, lengths = _run(tmp_path)
    asm = Assembler(run, tmp_path / "latents", "train", TAPS, hidden=16)
    L = lengths[0]
    for layer in TAPS:
        _part(asm.parts, 0, layer, np.full((L + (layer == 51), 16), 0x3F80, np.uint16))
    assert asm.sweep() == 0
    assert asm.errors and "tap 51" in asm.errors[0][1]
    assert len(os.listdir(asm.parts)) == 6  # kept for a look
    assert not (tmp_path / "latents" / "train" / "0.safetensors").exists()
    assert not (tmp_path / "latents" / "index.jsonl").exists()


def test_a_resumed_job_finishing_a_written_sequence_does_not_index_it_twice(tmp_path):
    from dflash_taps.assemble import Assembler

    run, lengths = _run(tmp_path)
    lat = tmp_path / "latents"
    L = lengths[1]
    for _ in range(2):  # the second job finds the file written and the parts still there (killed before the delete)
        asm = Assembler(run, lat, "train", TAPS, hidden=16)
        for layer in TAPS:
            _part(asm.parts, 1, layer, np.full((L, 16), 0x3F80, np.uint16))
        asm.sweep()
    assert len(open(lat / "index.jsonl").readlines()) == 1
    assert os.listdir(asm.parts) == []


def test_parts_writer_waits_while_the_cap_is_in_flight(tmp_path):
    from dflash_taps.forwarder import PartsWriter
    from dflash_taps.schedule import FILLER

    trace = tmp_path / "trace"
    trace.mkdir()
    seqs = [dict(seq_id=s, length=5) for s in (10, 11, 12)] + [dict(seq_id=FILLER, length=8)]
    json.dump(seqs, open(trace / "seqs.json", "w"))
    np.save(trace / "tokens.npy", np.zeros((4, 8), np.int32))
    w = PartsWriter(str(tmp_path / "parts"), trace, max_seqs=2, log=print, poll_s=0.05)
    x = np.arange(8 * 3, dtype=np.uint16).reshape(8, 3)
    w.write(0, {7: x})
    w.write(1, {7: x})
    assert np.array_equal(np.load(tmp_path / "parts" / "10.tap7.npy"), x[:5])  # trimmed to the length
    done = threading.Event()
    th = threading.Thread(target=lambda: (w.write(2, {7: x}), done.set()))
    th.start()
    time.sleep(0.4)
    assert not done.is_set()  # two sequences in flight: the third waits
    os.remove(tmp_path / "parts" / "10.tap7.npy")  # the assembler joins one
    th.join(5)
    assert done.is_set()
    w.write(1, {23: x})  # another stage's part of a sequence already in flight: no wait at the cap
    w.write(3, {7: x})  # a filler: nothing written
    assert sorted(os.listdir(tmp_path / "parts")) == ["11.tap23.npy", "11.tap7.npy", "12.tap7.npy"]


def test_four_forwarders_and_the_assembler_dump_a_split_byte_exact(tmp_path):
    """End to end with the synthetic reader: the remaining held-out ids as a schedule trace, the four stage
    forwarders' dump sinks, the assembler watching them; every taps file equals the synthetic taps of its trace
    entry, trimmed to the sequence's length."""
    from dflash_taps import synthetic
    from dflash_taps.assemble import read_bf16_safetensors, remaining
    from dflash_taps.schedule import FILLER, build

    run, lengths = _run(tmp_path, n_train=2, n_heldout=7, C=64)
    lat = tmp_path / "latents"
    ids = remaining(run, lat, "heldout")
    json.dump(ids, open(tmp_path / "ids.json", "w"))
    trace = tmp_path / "trace"
    seqs = build(run, f"ids:{tmp_path / 'ids.json'}", trace, context=64, extra=1)
    assert [s["seq_id"] for s in seqs][: len(ids)] == ids and seqs[-1]["seq_id"] == FILLER
    env = dict(os.environ, PYTHONPATH=SOURCES)
    fwd = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dflash_taps.forwarder",
                "--stage",
                str(s),
                "--layer-split",
                SPLIT,
                "--tap-layers",
                ",".join(map(str, TAPS)),
                "--sequences",
                str(len(seqs)),
                "--context",
                "64",
                "--hidden",
                "32",
                "--reader",
                "synthetic",
                "--sink",
                "dump",
                "--dump-parts",
                str(lat / "_parts"),
                "--max-parts-seqs",
                "3",
                "--schedule-trace",
                str(trace),
                "--stall-at",
                str(len(seqs)),
                "--drain-idle-s",
                "1",
                "--delay-s",
                "0.01",
                "--jitter-s",
                "0.03",
                "--timeout-s",
                "60",
                "--stall-s",
                "30",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for s in range(4)
    ]
    asm = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dflash_taps.assemble",
            "--run",
            str(run),
            "--latents",
            str(lat),
            "--split",
            "heldout",
            "--hidden",
            "32",
            "--watch-pid",
            str(fwd[0].pid),
            "--poll-s",
            "0.05",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    outs = [p.communicate(timeout=120)[0] for p in fwd]
    assert all(p.returncode == 0 for p in fwd), outs
    out, _ = asm.communicate(timeout=60)
    assert asm.returncode == 0, out
    counts = json.loads(out.split("[assemble] COUNTS ")[1].splitlines()[0])
    assert (counts["final_files"], counts["parts_left"], counts["errors"]) == (7, 0, 0), counts
    for n, e in enumerate(seqs):
        if e["seq_id"] == FILLER:
            continue
        got, _ = read_bf16_safetensors(lat / "heldout" / f"{e['seq_id']}.safetensors")
        assert got.shape == (6, lengths[e["seq_id"]], 32)
        for t in range(6):
            want = np.empty((64, 32), np.uint16)
            synthetic.fill_tap_finite(want, n, t)
            assert np.array_equal(got[t], want[: e["length"]]), (e, t)
    assert remaining(run, lat, "heldout") == []
    assert len(open(lat / "index.jsonl").readlines()) == 7


def test_the_taps_file_is_what_train_py_reads(tmp_path):
    """The hand-written safetensors file loads with the safetensors library as bf16 [6, C, H], as ``read_taps``
    opens it (skipped where ml_dtypes is missing)."""
    ml_dtypes = pytest.importorskip("ml_dtypes")
    safetensors = pytest.importorskip("safetensors")
    from safetensors import safe_open

    from dflash_taps.assemble import write_bf16_safetensors

    bits = np.random.default_rng(0).integers(0, 1 << 16, (6, 5, 16)).astype(np.uint16)
    bits[(bits & 0x7F80) == 0x7F80] = 0x3F80  # no inf/nan patterns
    write_bf16_safetensors(tmp_path / "x.safetensors", "taps", bits, {"length": "5"})
    with safe_open(str(tmp_path / "x.safetensors"), framework="np") as f:
        t = f.get_tensor("taps")
        assert f.metadata()["length"] == "5"
    assert t.dtype == ml_dtypes.bfloat16 and t.shape == (6, 5, 16)
    assert np.array_equal(t.view(np.uint16), bits)


def test_one_job_dumps_both_splits_checks_a_golden_and_can_discard_itself(tmp_path):
    """``--split heldout,train``: each sequence lands in its own split's dir; the check sequence (not in the index) is
    left to ``check_sequence``, which compares it bit for bit with its reference and deletes its parts; a failed job's
    files go with ``discard_since``, the index rewritten without them."""
    from dflash_taps.assemble import Assembler, check_sequence, discard_since, remaining

    run, lengths = _run(tmp_path, n_train=2, n_heldout=2)
    lat = tmp_path / "latents"
    asm = Assembler(run, lat, "heldout,train", TAPS, hidden=16)
    t0 = time.time()
    for sid, L in lengths.items():
        for layer in TAPS:
            _part(asm.parts, sid, layer, np.full((L, 16), 0x3F80, np.uint16))
    ref = tmp_path / "ref"
    ref.mkdir()
    gold = np.random.default_rng(1).integers(0, 1 << 15, (32, 16)).astype(np.uint16)
    for layer in TAPS:
        np.save(ref / f"seq0_tap{layer}.npy", gold)
        _part(asm.parts, 999000, layer, gold[:20])  # the check sequence, trimmed like every part
    assert asm.sweep() == 4
    assert sorted(os.listdir(lat / "train")) == ["0.safetensors", "1.safetensors"]
    assert len(os.listdir(lat / "heldout")) == 2
    assert sorted({f.split(".")[0] for f in os.listdir(asm.parts)}) == ["999000"]  # left alone
    ok, lines = check_sequence(asm.parts, 999000, ref, TAPS)
    assert ok and len(lines) == 6 and os.listdir(asm.parts) == []
    for layer in TAPS:  # one flipped bit fails the check
        bad = gold[:20].copy()
        bad[3, 4] ^= 1 if layer == 67 else 0
        _part(asm.parts, 999000, layer, bad)
    assert not check_sequence(asm.parts, 999000, ref, TAPS)[0]
    index = open(lat / "index.jsonl").read()
    assert discard_since(lat, t0, ["heldout", "train"]) == 4  # without confirm: counted, nothing deleted
    assert len(os.listdir(lat / "train")) == 2 and open(lat / "index.jsonl").read() == index
    assert discard_since(lat, time.time() + 60, ["heldout", "train"], confirm=True) == 0  # nothing that new
    assert len(os.listdir(lat / "train")) == 2
    assert discard_since(lat, t0, ["heldout", "train"], confirm=True) == 4
    assert os.listdir(lat / "train") == [] and open(lat / "index.jsonl").read() == ""
    assert len(remaining(run, lat, "train")) == 2
