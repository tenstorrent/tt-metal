"""The prefill side's view of the trainer's schedule: one epoch's sequences as a prefill window trace.

    python -m dflash_taps.schedule --run <run dir> --epoch 0 --out <trace dir> [--context 8192] [--extra 1]

The trainer (``ttml.models.dflash2.train``) writes ``<run>/schedule/epoch-<e>.json``, the order it consumes sequences.
This writes ``<trace dir>/metadata.json`` with ``token_ids``: those sequences' tokens (``<run>/generations/<id>.npy``)
one after another, each padded to ``context`` with token 0, so the prefill producer's window trace
(``PREFILL_PRODUCER_WINDOW_TRACE``) gives measured request ``m`` the ``m``-th sequence. The model is causal, so the
padding never changes a sequence's own positions; the trainer only reads rows below each sequence's length.
``<trace dir>/seqs.json`` lists ``{"seq_id", "length"}`` in the same order, for the forwarder (``--schedule-trace``):
it sends sequence ``m``'s taps with ``dataset_index = seq_id`` and ``valid_rows = length``. ``--extra`` appends that
many copies of the last sequence for the producer's final (PCC) request, which carries no training data.

``--shards S --seqs-per-step K --steps N`` instead writes the trainer's consumption order for steps ``[--skip-steps,
N)`` (``train.py``: step ``t`` takes ``epoch-<t // steps_per_epoch>[k K : (k + 1) K]``) as ``<out>/order.json``, and
deals it round-robin to ``S`` prefill instances: ``<out>/shard-<i>/seqs.json`` and ``tokens.npy`` (``[M_i, context]``
int32, zeros past each length), the prefill producer's ``PREFILL_PRODUCER_SEQUENCES``. No fillers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FILLER = 999_999_999  # seq_id of the trailing filler sequences (no training data)


def load(trace_dir: Path) -> tuple[list, np.ndarray]:
    """``(seqs, tokens [M, context] int32)`` of a schedule trace."""
    seqs = json.load(open(Path(trace_dir) / "seqs.json"))
    npy = Path(trace_dir) / "tokens.npy"
    if npy.exists():
        return seqs, np.load(npy).astype(np.int32)
    ids = np.asarray(json.load(open(Path(trace_dir) / "metadata.json"))["token_ids"], dtype=np.int32)
    context = len(ids) // max(len(seqs), 1)
    return seqs, ids[: len(seqs) * context].reshape(len(seqs), context)


def write_epochs(run: Path, epochs: int, seed: int = 42, context: int = 8192, min_loss_tokens: int = 32) -> None:
    """``<run>/schedule/epoch-<e>.json`` for ``e < epochs`` that do not exist yet, exactly as the trainer would write
    them (``train.py``: its ``Data`` filter, ``default_rng(seed + 1000 e).permutation`` of the sorted train ids), so
    the prefill side can start before the trainer reaches an epoch."""
    rows = [json.loads(l) for l in open(run / "index.jsonl")]
    train = sorted(
        int(r["seq_id"])
        for r in rows
        if r["split"] == "train" and r["length"] <= context and r["loss_end"] - r["loss_start"] >= min_loss_tokens
    )
    (run / "schedule").mkdir(parents=True, exist_ok=True)
    for e in range(epochs):
        f = run / "schedule" / f"epoch-{e}.json"
        if not f.exists():
            json.dump(np.random.default_rng(seed + 1000 * e).permutation(train).tolist(), open(f, "w"))


def build(
    run: Path,
    epoch,
    out: Path,
    context: int = 8192,
    extra: int = 1,
    limit: int = 0,
    npy: bool = False,
    pad_to: int = 4,
    skip: int = 0,
) -> list:
    """``epoch``: one epoch or a list of them (concatenated in order); ``limit``: at most that many sequences, of which
    the first ``skip`` are left out (a resumed run starts at its checkpoint's step).
    ``extra`` fillers at least, more if needed so the total is a multiple of ``pad_to`` (the feeder's micro-batch)."""
    if isinstance(epoch, str) and epoch.startswith("ids:"):  # an explicit id list (a taps dump's remaining sequences)
        epochs = ["ids"]
        order = [int(x) for x in json.load(open(epoch[4:]))]
    elif epoch == "heldout":  # every held-out sequence, by id (the held-out taps dump)
        epochs = ["heldout"]
        order = sorted(
            int(json.loads(l)["seq_id"]) for l in open(run / "index.jsonl") if json.loads(l)["split"] == "heldout"
        )
    else:
        epochs = epoch if isinstance(epoch, (list, tuple)) else [epoch]
        order = [s for e in epochs for s in json.load(open(run / "schedule" / f"epoch-{e}.json"))]
    if limit:
        order = order[:limit]
    order = order[skip:]
    if not order:
        raise ValueError(f"no sequences left after skipping {skip}")
    out.mkdir(parents=True, exist_ok=True)
    seqs, chunks = [], []
    for s in order:
        t = np.load(run / "generations" / f"{s}.npy").astype(np.int64)[:context]
        row = np.zeros(context, np.int64)
        row[: len(t)] = t
        chunks.append(row)
        seqs.append({"seq_id": int(s), "length": int(len(t))})
    if pad_to > 1:
        extra += -(len(order) + extra) % pad_to
    chunks += [chunks[-1]] * extra
    seqs += [{"seq_id": FILLER, "length": context}] * extra
    if npy:  # large traces: the producer overlay window-npy.patch reads tokens.npy ([M, context] int32)
        np.save(out / "tokens.npy", np.stack(chunks).astype(np.int32))
        meta = {"token_ids": [], "tokens_npy": "tokens.npy"}
    else:
        meta = {"token_ids": np.concatenate(chunks).tolist()}
    with open(out / "metadata.json", "w") as f:
        json.dump({**meta, "source": f"{run} epochs {epochs}", "context": context}, f)
    json.dump(seqs, open(out / "seqs.json", "w"))
    return seqs


def consumption_order(
    run: Path,
    seqs_per_step: int,
    steps: int,
    start_step: int = 0,
    seed: int = 42,
    context: int = 8192,
    min_loss_tokens: int = 32,
):
    """The seq_ids ``train.py`` consumes in steps ``[start_step, steps)``, in order (writing missing epoch files)."""
    write_epochs(run, 1, seed, context, min_loss_tokens)
    n_train = len(json.load(open(run / "schedule" / "epoch-0.json")))  # train.py's Data.train, the same filter
    steps_per_epoch = n_train // seqs_per_step
    if steps_per_epoch == 0:
        raise ValueError(f"{n_train} train sequences < one step of {seqs_per_step}")
    write_epochs(run, (steps - 1) // steps_per_epoch + 1, seed, context, min_loss_tokens)
    orders, out = {}, []
    for step in range(start_step, steps):
        epoch, k = divmod(step, steps_per_epoch)
        if epoch not in orders:
            orders[epoch] = json.load(open(run / "schedule" / f"epoch-{epoch}.json"))
        out += orders[epoch][k * seqs_per_step : (k + 1) * seqs_per_step]
    return out


def build_shards(run: Path, order: list, out: Path, shards: int, context: int) -> list:
    """``order`` dealt round-robin to ``shards`` prefill instances (see the module doc). Returns each shard's size."""
    out.mkdir(parents=True, exist_ok=True)
    json.dump([int(s) for s in order], open(out / "order.json", "w"))
    sizes = []
    for i in range(shards):
        mine = order[i::shards]
        d = out / f"shard-{i}"
        d.mkdir(parents=True, exist_ok=True)
        tokens = np.zeros((len(mine), context), np.int32)
        seqs = []
        for j, s in enumerate(mine):
            t = np.load(run / "generations" / f"{s}.npy")[:context]
            tokens[j, : len(t)] = t
            seqs.append({"seq_id": int(s), "length": int(len(t))})
        np.save(d / "tokens.npy", tokens)
        json.dump(seqs, open(d / "seqs.json", "w"))
        sizes.append(len(mine))
    return sizes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument(
        "--epoch", default=None, help="an epoch, a comma-separated list, 'heldout', or ids:<json list of seq ids>"
    )
    ap.add_argument("--shards", type=int, default=0, help="write the trainer's order dealt to this many prefills")
    ap.add_argument("--seqs-per-step", type=int, default=64)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--skip-steps", type=int, default=0, help="--shards: start at this step (a resumed run)")
    ap.add_argument("--min-loss-tokens", type=int, default=32, help="--shards: train.py's --min-loss-tokens")
    ap.add_argument("--write-epochs", type=int, default=0, help="first write this many epoch schedules (trainer's way)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--npy", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--extra", type=int, default=1)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first N sequences (a resumed run)")
    a = ap.parse_args(argv)
    if a.shards and a.epoch == "heldout":  # the held-out sequences, by id, dealt to the prefills for their taps dump
        order = sorted(
            int(r["seq_id"])
            for r in map(json.loads, open(a.run / "index.jsonl"))
            if r["split"] == "heldout" and r["length"] <= a.context
        )
        if not order:
            raise ValueError(f"{a.run}: no held-out sequences")
        sizes = build_shards(a.run, order, a.out, a.shards, a.context)
        print(f"[schedule] held-out: {len(order)} sequences -> {a.out}, shards {sizes}", flush=True)
        return
    if a.shards:
        order = consumption_order(a.run, a.seqs_per_step, a.steps, a.skip_steps, a.seed, a.context, a.min_loss_tokens)
        sizes = build_shards(a.run, order, a.out, a.shards, a.context)
        print(
            f"[schedule] steps [{a.skip_steps}, {a.steps}): {len(order)} sequences -> {a.out}, shards {sizes}",
            flush=True,
        )
        return
    if a.epoch is None:
        ap.error("--epoch or --shards is required")
    if a.write_epochs:
        write_epochs(a.run, a.write_epochs, a.seed, a.context)
    epochs = a.epoch if a.epoch == "heldout" or a.epoch.startswith("ids:") else [int(x) for x in a.epoch.split(",")]
    seqs = build(a.run, epochs, a.out, a.context, a.extra, a.limit, a.npy, skip=a.skip)
    print(f"[schedule] epochs {epochs}: {len(seqs) - a.extra} sequences (+{a.extra} filler) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
