"""Join the forwarders' per-tap parts into one taps file per sequence, the layout ``train.py --taps files`` reads.

    python -m dflash_taps.assemble --run <run> --latents <dir> --split heldout[,train] [--watch-pid P] [--taps 7,...]

The forwarders (``--sink dump --dump-parts <latents>/_parts``) write each sequence's owned taps, trimmed to its
length, as ``<latents>/_parts/<seq_id>.tap<L>.npy``. Once all of a sequence's taps are there, this writes
``<latents>/<split>/<seq_id>.safetensors`` with ``taps`` ``[num_taps, C, H]`` bf16, C = the sequence's length in the
run's ``index.jsonl`` (no padding), to a temporary name and renames it. It then deletes the parts and appends one line
to ``<latents>/index.jsonl``, fsynced. It is that file's only writer. With ``--watch-pid`` it polls until that process
exits, then makes a last pass; without it, one pass. It prints the counts at the end. ``--split`` may name both splits
(one job dumping both); parts of sequences in neither (a check sequence) are left alone.

``remaining(run, latents, split)`` lists the split's sequences that have no taps file yet (a job's prefill trace).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

PARTS = "_parts"
INDEX = "index.jsonl"


def split_lengths(run: Path, split: str) -> dict:
    """``{seq_id: length}`` of the run's sequences of ``split``."""
    out = {}
    for line in open(Path(run) / "index.jsonl"):
        r = json.loads(line)
        if r["split"] == split:
            out[int(r["seq_id"])] = int(r["length"])
    return out


def remaining(run: Path, latents: Path, split: str) -> list:
    """The split's sequence ids, sorted, without a taps file in ``<latents>/<split>``."""
    have = (
        {int(f.split(".")[0]) for f in os.listdir(Path(latents) / split) if f.endswith(".safetensors")}
        if (Path(latents) / split).is_dir()
        else set()
    )
    return sorted(s for s in split_lengths(run, split) if s not in have)


def write_bf16_safetensors(path: Path, name: str, bits: np.ndarray, metadata: dict) -> None:
    """A safetensors file holding one bf16 tensor given as its uint16 bits (the format's 8-byte little-endian header
    length, JSON header, raw data), so the writer needs neither ml_dtypes nor safetensors."""
    data = np.ascontiguousarray(bits, dtype="<u2")
    header = {name: {"dtype": "BF16", "shape": list(data.shape), "data_offsets": [0, data.nbytes]}}
    header["__metadata__"] = metadata
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little"))
        f.write(h)
        f.write(data.tobytes())
        f.flush()
        os.fsync(f.fileno())


def read_bf16_safetensors(path: Path, name: str = "taps") -> tuple:
    """``(uint16 bits, metadata)`` of ``write_bf16_safetensors``'s tensor."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        e = header[name]
        if e["dtype"] != "BF16":
            raise ValueError(f"{path}: {name} is {e['dtype']}, not BF16")
        f.seek(8 + n + e["data_offsets"][0])
        bits = np.frombuffer(f.read(e["data_offsets"][1] - e["data_offsets"][0]), "<u2").reshape(e["shape"])
    return bits, header.get("__metadata__", {})


class Assembler:
    def __init__(self, run: Path, latents: Path, split: str, taps: list, hidden: int = 7168):
        self.splits = split.split(",")
        self.lengths, self.split_of = {}, {}
        for sp in self.splits:
            for sid, length in split_lengths(run, sp).items():
                self.lengths[sid], self.split_of[sid] = length, sp
        self.latents = Path(latents)
        self.parts = self.latents / PARTS
        self.split = split
        self.taps = taps
        self.hidden = hidden
        self.parts.mkdir(parents=True, exist_ok=True)
        for sp in self.splits:
            (self.latents / sp).mkdir(parents=True, exist_ok=True)
        self.written = 0
        self.bytes = 0
        self.errors = []

    def _complete(self) -> list:
        names = set(os.listdir(self.parts))
        ids = {n.split(".", 1)[0] for n in names if ".tap" in n and n.endswith(".npy")}
        done = (int(i) for i in ids if i.isdigit() and all(f"{i}.tap{t}.npy" in names for t in self.taps))
        return sorted(i for i in done if i in self.lengths)

    def _append_index(self, rec: dict) -> None:
        fd = os.open(self.latents / INDEX, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (json.dumps(rec) + "\n").encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    def join(self, sid: int) -> None:
        files = [self.parts / f"{sid}.tap{t}.npy" for t in self.taps]
        if sid not in self.lengths:
            raise ValueError(f"sequence {sid} is not in the run's {self.split} split")
        dst = self.latents / self.split_of[sid] / f"{sid}.safetensors"
        length = self.lengths[sid]
        xs = [np.load(f) for f in files]
        for t, x in zip(self.taps, xs):
            if x.shape != (length, self.hidden) or x.dtype != np.uint16:
                raise ValueError(
                    f"sequence {sid} tap {t}: part is {x.dtype} {x.shape}, "
                    f"the index says ({length}, {self.hidden}) bf16"
                )
        x = np.stack(xs)
        f32 = (x[:, :: max(1, length // 64)].astype(np.uint32) << 16).view(np.float32)
        if not np.isfinite(f32).all() or not f32.any():
            raise ValueError(f"sequence {sid}: taps are not finite or all zero")
        if not dst.exists():  # (a resumed job may find it written but the parts not yet deleted)
            tmp = dst.with_name(dst.name + ".tmp")
            write_bf16_safetensors(
                tmp, "taps", x, {"seq_id": str(sid), "length": str(length), "taps": ",".join(map(str, self.taps))}
            )
            os.chmod(tmp, 0o644)
            os.replace(tmp, dst)
            size = dst.stat().st_size
            rec = dict(seq_id=sid, split=self.split_of[sid], length=length, bytes=size, t=round(time.time(), 1))
            self._append_index(rec)
            self.written += 1
            self.bytes += size
        for f in files:
            f.unlink()

    def sweep(self) -> int:
        n = 0
        for sid in self._complete():
            try:
                self.join(sid)
                n += 1
            except Exception as e:  # noqa: BLE001 - keep the parts for a look, report at the end
                if sid not in [s for s, _ in self.errors]:
                    self.errors.append((sid, str(e)))
                    print(f"[assemble] {e}", flush=True)
        return n

    def counts(self) -> dict:
        finals = [
            self.latents / sp / f
            for sp in self.splits
            for f in os.listdir(self.latents / sp)
            if f.endswith(".safetensors")
        ]
        parts = [f for f in os.listdir(self.parts) if ".tap" in f]
        return dict(
            split=self.split,
            final_files=len(finals),
            of=len(self.lengths),
            final_bytes=sum(f.stat().st_size for f in finals),
            written_this_job=self.written,
            bytes_this_job=self.bytes,
            parts_left=len(parts),
            part_seqs_left=len({p.split(".", 1)[0] for p in parts}),
            errors=len(self.errors),
        )


def check_sequence(parts: Path, sid: int, ref: Path, taps: list, watch_pid: int = 0, poll_s: float = 2.0) -> tuple:
    """A check sequence dumped with the split (one not in the run's index, e.g. a golden text with a reference dump):
    waits until its parts are all in ``parts`` (or ``watch_pid`` exits), compares each tap bit for bit with
    ``<ref>/seq0_tap<L>.npy`` cut to the part's length, deletes the parts, and returns ``(ok, report lines)``."""
    files = {t: Path(parts) / f"{sid}.tap{t}.npy" for t in taps}
    while not all(f.exists() for f in files.values()):
        if watch_pid and not _alive(watch_pid):
            return False, [f"check {sid}: the job ended before all its taps were dumped"]
        time.sleep(poll_s)
    ok, lines = True, []
    for t, f in files.items():
        got = np.load(f)
        want = np.load(Path(ref) / f"seq0_tap{t}.npy")[: got.shape[0]]
        same = got.shape == want.shape and got.dtype == np.uint16
        rows = float((got == want).all(1).mean()) if same else 0.0
        ok &= same and rows == 1.0
        lines.append(f"check {sid} tap {t}: {got.shape[0]} rows, bitwise equal rows {rows:.4f}")
    for f in files.values():
        f.unlink()
    return ok, lines


def discard_since(latents: Path, since: float, splits: list, confirm: bool = False) -> int:
    """The taps files the index records as written at or after ``since`` (a failed job's output). With ``confirm``,
    deletes them and rewrites the index without them (run only while no assembler is writing); without it, only
    counts them: a job ended by its time limit has not failed, and deleting cannot be undone."""
    index = Path(latents) / INDEX
    if not index.exists():
        return 0
    keep, gone = [], 0
    for line in open(index):
        r = json.loads(line)
        if r["t"] >= since and r["split"] in splits:
            if confirm:
                (Path(latents) / r["split"] / f"{r['seq_id']}.safetensors").unlink(missing_ok=True)
            gone += 1
        else:
            keep.append(line)
    if not confirm:
        return gone
    tmp = index.with_name(INDEX + ".tmp")
    with open(tmp, "w") as f:
        f.writelines(keep)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, index)
    return gone


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--latents", type=Path, required=True)
    ap.add_argument("--split", required=True, help="heldout, train, or both comma-separated (in dump order)")
    ap.add_argument("--taps", default="7,23,51,67,83,91")
    ap.add_argument("--hidden", type=int, default=7168)
    ap.add_argument("--watch-pid", type=int, default=0, help="poll until this process exits, then a last pass")
    ap.add_argument("--poll-s", type=float, default=1.0)
    ap.add_argument("--remaining", type=Path, default=None, help="only write the split's ids still missing here (json)")
    ap.add_argument("--check-seq", type=int, default=0, help="compare this check sequence's parts with --check-ref")
    ap.add_argument("--check-ref", type=Path, default=None, help="dir with seq0_tap<L>.npy of the check sequence")
    ap.add_argument(
        "--discard-since", type=float, default=0.0, help="the files indexed at or after this time: count them"
    )
    ap.add_argument("--confirm-discard", action="store_true", help="with --discard-since: delete them")
    ap.add_argument(
        "--clean-incomplete", action="store_true", help="after the pass, delete parts of sequences missing a tap"
    )
    a = ap.parse_args(argv)
    if any(sp not in ("heldout", "train") for sp in a.split.split(",")):
        ap.error(f"--split {a.split}: heldout and/or train")
    taps = [int(x) for x in a.taps.split(",")]
    if a.check_seq:
        ok, lines = check_sequence(a.latents / PARTS, a.check_seq, a.check_ref, taps, a.watch_pid)
        print("\n".join(f"[assemble] {l}" for l in lines), flush=True)
        print(f"[assemble] CHECK {'PASS' if ok else 'FAIL'} seq {a.check_seq}", flush=True)
        return 0 if ok else 1
    if a.discard_since:
        n = discard_since(a.latents, a.discard_since, a.split.split(","), a.confirm_discard)
        if a.confirm_discard:
            print(f"[assemble] discarded {n} taps files written since {a.discard_since}", flush=True)
        else:
            print(
                f"[assemble] would discard {n} taps files written since {a.discard_since}; kept (no --confirm-discard)",
                flush=True,
            )
        return 0
    if a.remaining is not None:
        ids = [i for sp in a.split.split(",") for i in remaining(a.run, a.latents, sp)]
        json.dump(ids, open(a.remaining, "w"))
        print(f"[assemble] {a.split}: {len(ids)} sequences without a taps file -> {a.remaining}", flush=True)
        return 0
    asm = Assembler(a.run, a.latents, a.split, taps, a.hidden)
    t0, last = time.time(), 0
    while a.watch_pid and _alive(a.watch_pid):
        asm.sweep()
        if asm.written - last >= 32:
            last = asm.written
            el = time.time() - t0
            print(f"[assemble] {asm.written} written in {el:.0f} s ({el / asm.written:.2f} s/seq)", flush=True)
        time.sleep(a.poll_s)
    asm.sweep()
    if a.clean_incomplete:  # a killed job's leftovers: their sequences are still remaining, so they are dumped again
        failed = {str(sid) for sid, _ in asm.errors}
        stale = [f for f in os.listdir(asm.parts) if ".tap" in f and f.split(".", 1)[0] not in failed]
        for f in stale:
            (asm.parts / f).unlink()
        print(f"[assemble] deleted {len(stale)} parts of incomplete sequences", flush=True)
    c = asm.counts()
    print(f"[assemble] COUNTS {json.dumps(c)}", flush=True)
    return 1 if c["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
