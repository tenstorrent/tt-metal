"""Held-out taps for the trainer's evaluation, from a forwarder dump of a ``dflash_taps.schedule`` trace.

    python -m dflash_taps.heldout --trace <trace dir> --dump <dump dir> --out <run>/heldout_latents [--taps 7,...]

The forwarders (``--sink dump`` or ``--dump-dir``) save transfer ``n``'s tap ``L`` as ``<dump>/seq<n>_tap<L>.npy``
(``[C, H]`` bf16 bits). Entry ``n`` of the trace's ``seqs.json`` names that transfer's sequence. This writes
``<out>/<seq_id>.safetensors`` with ``taps`` ``[num_taps, C, H]`` bf16 (rows past the sequence's length zero), the
file ``ttml.models.dflash2.train.read_taps`` reads, skipping filler entries and sequences already written.

    python -m dflash_taps.heldout --prefill-dump <dump dir> --run <run> --out <run>/heldout_latents

The same files from a GLM-5.3 prefill run with ``PREFILL_DFLASH_TAPS_DUMP_DIR`` and ``..._SEQUENCE_LOG``: each stage
``k`` saves sequence ``q``'s chunk ``[start, end)`` as ``<dump>/stage<k>/q<q>_<start>_<end>.npy`` (``[stage taps,
end - start, H]`` bf16 bits) next to its ``layers.json``. Every held-out sequence of ``<run>/index.jsonl`` must have
contiguous chunks covering its length on every stage; the taps are stacked in layer order.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .schedule import FILLER


def convert(trace: Path, dump: Path, out: Path, taps: list[int]) -> tuple[int, list]:
    import ml_dtypes
    from safetensors.numpy import save_file

    seqs = json.load(open(trace / "seqs.json"))
    out.mkdir(parents=True, exist_ok=True)
    done, missing = 0, []
    for n, e in enumerate(seqs):
        if e["seq_id"] == FILLER:
            continue
        dst = out / f"{e['seq_id']}.safetensors"
        if dst.exists():
            continue
        files = [dump / f"seq{n}_tap{t}.npy" for t in taps]
        if not all(f.exists() for f in files):
            missing.append(e["seq_id"])
            continue
        x = np.stack([np.load(f) for f in files]).astype(np.uint16)  # [T, C, H] bf16 bits
        x[:, e["length"] :] = 0
        tmp = dst.with_suffix(".tmp")
        save_file(
            {"taps": x.view(ml_dtypes.bfloat16)},
            str(tmp),
            metadata={"seq_id": str(e["seq_id"]), "length": str(e["length"])},
        )
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
        done += 1
    return done, missing


def convert_prefill_dump(dump: Path, run: Path, out: Path, layers: list) -> tuple[int, list]:
    import ml_dtypes
    from safetensors.numpy import save_file

    stages = sorted(dump.glob("stage*"), key=lambda d: json.load(open(d / "layers.json"))["layers"][0])
    if not stages:
        raise FileNotFoundError(f"{dump}: no stage<k>/layers.json")
    got_layers = [l for d in stages for l in json.load(open(d / "layers.json"))["layers"]]
    if got_layers != list(layers):  # a stage that never dumped would otherwise give every sequence too few taps
        raise ValueError(f"{dump}: the stages dumped layers {got_layers}, expected {list(layers)}")
    chunks = []  # per stage: {seq_id: [(start, end, file)]}
    for d in stages:
        by_seq: dict = {}
        for f in d.glob("q*_*_*.npy"):
            q, start, end = (int(v) for v in f.stem[1:].split("_"))
            by_seq.setdefault(q, []).append((start, end, f))
        chunks.append(by_seq)
    rows = [json.loads(l) for l in open(run / "index.jsonl")]
    held = [(int(r["seq_id"]), int(r["length"])) for r in rows if r["split"] == "heldout"]
    out.mkdir(parents=True, exist_ok=True)
    done, missing = 0, []
    for seq_id, length in held:
        dst = out / f"{seq_id}.safetensors"
        if dst.exists():
            continue
        parts = []
        for by_seq in chunks:
            got = sorted(by_seq.get(seq_id, []))
            ends = [0] + [e for _, e, _ in got]
            if not got or [s for s, _, _ in got] != ends[:-1] or ends[-1] != length:
                parts = None
                break
            parts.append(np.concatenate([np.load(f) for _, _, f in got], axis=1).astype(np.uint16))
        if parts is None:
            missing.append(seq_id)
            continue
        x = np.concatenate(parts, axis=0)  # [T, length, H] bf16 bits, taps in layer order
        tmp = dst.with_suffix(".tmp")
        save_file(
            {"taps": x.view(ml_dtypes.bfloat16)}, str(tmp), metadata={"seq_id": str(seq_id), "length": str(length)}
        )
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
        done += 1
    return done, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trace", type=Path, help="forwarder dump: the schedule trace")
    ap.add_argument("--dump", type=Path, help="forwarder dump: its dump dir")
    ap.add_argument("--prefill-dump", type=Path, help="GLM-5.3 prefill dump (stage<k>/q<seq>_<start>_<end>.npy)")
    ap.add_argument("--run", type=Path, help="--prefill-dump: the run dir whose held-out sequences to write")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--taps", default="7,23,51,67,83,91", help="the tapped layers, in order (both dump kinds)")
    a = ap.parse_args(argv)
    if a.prefill_dump:
        if a.run is None:
            ap.error("--prefill-dump needs --run")
        done, missing = convert_prefill_dump(a.prefill_dump, a.run, a.out, [int(x) for x in a.taps.split(",")])
    else:
        if a.trace is None or a.dump is None:
            ap.error("--trace and --dump, or --prefill-dump and --run")
        done, missing = convert(a.trace, a.dump, a.out, [int(x) for x in a.taps.split(",")])
    print(f"[heldout] wrote {done} sequences to {a.out}; {len(missing)} without every tap: {missing[:10]}", flush=True)
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
