# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# TASK 1623 COPY of t1608/drive_blocks1608.py (itself task 1577's): added, search "1623": a census of the compute
# config of every matmul-family and norm op call of the dumped forward (meta.json key t1623_jobs), and with
# T1623_FF_FP32=1 fp32_dest_acc_en forced on where a matmul-family call has it off. Below: task 1608's header.
# TASK 1608 COPY of t1577/drive_blocks1577.py. The only changes (search "1608"): with T1608_SDPA_FP32=1 every block's
# attention gets sdpa_compute_kernel_config with fp32_dest_acc_en=True before block 0 runs (no model code change), and
# the ring joint SDPA op is called through _ring_fp32, which on the first fp32 call tries the model's own chunk pair
# and, when the op refuses it (L1), logs the first error line and tries the pairs of T1608_PAIRS in turn. What ran is
# in meta.json under "t1608". MINIMAX_H3_SDPA_MM_FIDELITY must be unset (the op's fp32 path refuses a matmul fidelity).
# SPDX-License-Identifier: Apache-2.0
"""drive_blocks1577.py: task #1577, run1577.sh's driver. Never on a code branch.

One request on the device, stopped after its forward 0: HyperFlow Flash, the 4 s hedgehog ex4 request of task 1517's
arm O (plan token ex4s-n107-f6-a-s42: 107 frames, 1344x768, seed 42, start picture only, 6 forwards), with the
reference prompt rows of T1517_REF_PROMPT put in place of the device's text rows. The pipeline is built as
tt-project/t1526/drive_flash1526.py builds it (task t2va, dit_fsdp=False, yuv420, warmup=False, no warm-up clip).

The first transformer call of the request is taken over at MiniMaxH3Transformer3DModel.forward (the class attribute:
the pipeline calls the module, tt_dit's Module.__call__ calls self.forward) and run as forward's own three parts with
the block stack one block at a time:
    hidden, carry = prologue(traced=traced, **inputs)
    for i in range(num_blocks): hidden, carry = run_blocks(hidden, carry, start=i, end=i + 1)
    video, audio = epilogue(hidden, carry)
Then a private exception ends the request: forwards 1-5, decode and export never run.

Files under $T1577_OUT/blocks/ (torch.save, written tmp-then-rename by one writer thread; bf16 device tensors are
kept as torch.bfloat16, float32 ones as float32):
  entry.pt        dict: `inputs` (host copy of every small transformer input: assembly_indices, video_out_indices,
                  audio_out_indices, adaln_indices, timestep_indices, logical_n, timestep = the temb rows the host
                  uploaded, ...), `layout` (per input: per-device shape, dtype, the dim joined over the SP axis),
                  `temb` (carry.temb), `pad_to`, `logical_n`, `assembly` / `output_indices` / `timestep_rows` /
                  `bucket` (what the pipeline's own helpers were called with and returned), `noise`, `ref_prompt`
  hidden-in.pt    (pad_to, 5376)  prologue's hidden, all packed rows, padding included
  rope-cos.pt, rope-sin.pt   (pad_to, rotary_dim)  float32
  blockNN.pt      (pad_to, 5376)  output of device block NN (the authors' block kept[NN])
  blockNN-n1.pt   norm1's output (what enters attention), blockNN-ares.pt attention's return (residual + gate *
                  attention), blockNN-n2.pt norm2's output (what enters the feed-forward): T1577_INSIDE blocks only
  blockNN-mod.pt  (tp, slots, 3 * 6 * 1344)  the block's AdaLN projection as each TP shard holds it (extra, same blocks)
  noise.pt        the request's own start noise (what draw_request_latents returned for seed 42)
  v.pt, va.pt     epilogue's outputs, rows as the device returns them
  meta.json       head sha, switches, mesh, shapes, files with the job that wrote each, complete true/false

T1577_INSIDE = auto (default) | none | a comma list of device blocks. auto: block 0 always, a later block only while
decide() says the time left covers every block output still to read twice over. T1577_FORCE=NN:<CPU .pt> (off by
default): the hidden that enters device block NN is replaced by the CPU tensor in packed row order (padding rows
kept from the device), uploaded with bf16_tensor_2dshard on the hidden's own SP x TP sharding.
A job that is cut can be run again into the same folder: block files that exist are kept when the new hidden-in is
bit-equal to the kept one and the first kept block output reads back bit-equal.

`python drive_blocks1577.py --selftest` checks the planning functions; it needs neither ttnn nor torch.
"""
# READY1577

import gc
import hashlib
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

SELFTEST = __name__ == "__main__"

SAFETY_INNER = 2.0  # inner points only while twice the measured need still fits
SAFETY_OUT = 1.25  # block outputs are thinned only when the measured need itself does not fit with this margin
INNER_READS = 3  # n1, ares, n2: full-size reads an inner block adds
QUEUE_MAX = 3  # host tensors waiting for the writer
TAIL_FIXED = 20.0  # epilogue, the two small reads, meta.json and the way out
WRITE_GUESS = 4.0  # a file's write before one was measured
HIDDEN = 5376
POINTS = ("n1", "ares", "n2")


# ---------------------------------------------------------------- planning (pure; --selftest)
def afford(left_s, blocks_to_run, block_s, read_s, tail_s, safety):
    """How many full-size reads fit: the time left over `safety`, less the blocks still to run and the tail."""
    if read_s <= 0:
        return 10**6
    return max(int(math.floor((left_s / safety - blocks_to_run * block_s - tail_s) / read_s)), 0)


def reads_from(need, n):
    """The blocks of `need` (ascending) whose output is read when n reads fit: all of them when they fit, else every
    s-th counted back from the last, so the last one is always read and planning again later does not drift."""
    need = list(need)
    m = len(need)
    if m == 0:
        return []
    if n >= m:
        return need
    s = int(math.ceil(m / max(n, 1)))
    return [b for k, b in enumerate(need) if (m - 1 - k) % s == 0]


def estimate(samples):
    """A measured quantity's planning value: the larger of its last two samples; None before the first."""
    return max(samples[-2:]) if samples else None


def decide(i, need, blocks_left, mode, inside, left_s, block_s, read_s, tail_s, inner_have=False):
    """(read block i's output?, take block i's inner points?).
    need: ascending blocks from i on whose output is still to be read; blocks_left: blocks still to run, i included;
    mode: auto | none | list (then `inside` holds the listed blocks); block_s / read_s: None before a measure exists,
    and then every wanted output is read."""
    listed = mode == "list" and i in inside
    if block_s is None or read_s is None:
        return (i in need), (not inner_have) and (listed or (mode == "auto" and i == 0))
    read_out = i in reads_from(need, afford(left_s, blocks_left, block_s, read_s, tail_s, SAFETY_OUT))
    if inner_have or mode == "none":
        inner = False
    elif mode == "list":
        inner = listed
    else:
        inner = i == 0 or afford(left_s, blocks_left, block_s, read_s, tail_s, SAFETY_INNER) >= len(need) + INNER_READS
    return read_out, inner


class Planner:
    """The loop's measures and its choice per block. Block 0's run time is left out (it compiles the programs)."""

    def __init__(self, n_blocks, mode, inside):
        self.n, self.mode, self.inside = n_blocks, mode, frozenset(inside)
        self.block_samples, self.read_samples = [], []

    def choose(self, i, need, left_s, tail_s, inner_have=False):
        return decide(
            i, need, self.n - i, self.mode, self.inside, left_s, estimate(self.block_samples),
            estimate(self.read_samples), tail_s, inner_have,
        )  # fmt: skip

    def ran(self, i, seconds):
        if i > 0:
            self.block_samples.append(seconds)

    def read(self, seconds):
        self.read_samples.append(seconds)


def parse_inside(text):
    """T1577_INSIDE -> (mode, blocks)."""
    t = (text or "auto").strip().lower()
    if t in ("auto", "none"):
        return t, frozenset()
    return "list", frozenset(int(x) for x in t.split(","))


def layout_of(shape, pad_to, sp_n):
    """The tensor dim a per-device shape is split on along the SP axis: the dim (2 = rows, 3 = an index row) whose
    size times the SP factor is the padded length; None = the same tensor on every device."""
    if sp_n > 1 and len(shape) == 4:
        for dim in (2, 3):
            if shape[dim] != pad_to and shape[dim] * sp_n == pad_to:
                return dim
    return None


def simulate(n, budget_s, block_s, read_s, first_block_s, mode="auto", inside=(), tail_s=TAIL_FIXED, have=()):
    """A clock model of the block loop with the loop's own planner: (outputs read, inner blocks, seconds, cut?)."""
    plan, t, outs, inners = Planner(n, mode, inside), 0.0, [], []
    need_all = [j for j in range(n) if j not in have]
    for i in range(n):
        left = budget_s - t
        if left < tail_s:
            return outs, inners, t, True
        read_out, inner = plan.choose(i, [j for j in need_all if j >= i], left, tail_s)
        step = first_block_s if i == 0 else block_s
        t += step
        plan.ran(i, step)
        for _ in range(INNER_READS if inner else 0):
            t += read_s
            plan.read(read_s)
        if inner:
            inners.append(i)
        if read_out:
            t += read_s
            plan.read(read_s)
            outs.append(i)
    return outs, inners, t, False


def _selftest():
    assert afford(100, 10, 1, 2, 10, 2.0) == 15 and afford(10, 10, 1, 2, 10, 2.0) == 0 and afford(5, 0, 0, 0, 0, 2) > 999
    assert reads_from(range(10), 10) == list(range(10)) and reads_from(range(10), 99) == list(range(10))
    assert reads_from(range(10), 5) == [1, 3, 5, 7, 9] and reads_from(range(10), 0) == [9] and reads_from([], 3) == []
    assert reads_from(range(10), 4) == [0, 3, 6, 9] and reads_from(range(10), 3) == [1, 5, 9]
    assert reads_from(range(2, 10), 4) == [3, 5, 7, 9]  # planned again two blocks later: the same blocks
    for m in range(1, 60):
        for n in range(0, 70):
            got = reads_from(range(m), n)
            assert got[-1] == m - 1 and len(got) <= max(n, 1) and (n < m or len(got) == m)
    assert estimate([]) is None and estimate([5.0]) == 5.0 and estimate([9.0, 1.0, 2.0]) == 2.0
    # before a measure exists: every wanted output is read, inner points for block 0 (auto) or a listed block
    assert decide(0, [0, 1, 2], 3, "auto", (), 1.0, None, None, 20.0) == (True, True)
    assert decide(1, [1, 2], 2, "auto", (), 1.0, None, 2.0, 20.0) == (True, False)
    assert decide(1, [2], 2, "list", {1}, 1.0, None, None, 20.0) == (False, True)
    assert decide(0, [0], 3, "auto", (), 1.0, None, None, 20.0, inner_have=True) == (True, False)
    assert decide(0, [0], 3, "none", (), 1e6, 1.0, 1.0, 20.0) == (True, False)
    # with measures: ample time gives both, a short clock keeps the outputs and drops the inner points
    assert decide(5, list(range(5, 47)), 42, "auto", (), 1000.0, 0.5, 2.0, 30.0) == (True, True)
    assert decide(5, list(range(5, 47)), 42, "auto", (), 200.0, 0.5, 2.0, 30.0) == (True, False)
    assert decide(5, list(range(5, 47)), 42, "list", {5}, 60.0, 0.5, 2.0, 30.0)[1] is True
    assert decide(5, list(range(5, 47)), 42, "auto", (), 60.0, 0.5, 2.0, 30.0) == (False, False)
    assert decide(46, [46], 1, "auto", (), 21.0, 0.5, 2.0, 20.0) == (True, False)  # the last block is always read
    assert parse_inside(None) == ("auto", frozenset()) and parse_inside("None") == ("none", frozenset())
    assert parse_inside("0, 7,46") == ("list", frozenset({0, 7, 46}))
    assert layout_of([1, 1, 4480, 1344], 35840, 8) == 2 and layout_of([1, 1, 1, 4480], 35840, 8) == 3
    assert layout_of([1, 1, 1, 35840], 35840, 8) is None and layout_of([1, 1, 3, 32], 35840, 8) is None
    assert layout_of([1, 1, 4480, 96], 35840, 1) is None
    # the loop: ample time reads all 47 and takes inner points beyond block 0; never past the clock less the tail
    outs, inners, t, cut = simulate(47, 400.0, 0.3, 2.0, 30.0)
    assert outs == list(range(47)) and inners[0] == 0 and len(inners) > 1 and not cut and t <= 400.0 - TAIL_FIXED, (inners, t)
    outs, inners, t, cut = simulate(47, 200.0, 0.3, 2.0, 30.0)
    assert outs == list(range(47)) and inners[0] == 0 and 1 not in inners and not cut and t <= 200.0 - TAIL_FIXED, (inners, t)
    outs, inners, t, cut = simulate(47, 130.0, 0.3, 2.0, 30.0)
    assert 46 in outs and 3 < len(outs) < 47 and inners[0] == 0 and 1 not in inners and not cut and t <= 130.0, (outs, inners, t)
    outs, inners, t, cut = simulate(47, 75.0, 0.3, 2.0, 30.0)
    assert outs[:2] == [0, 1] and outs[-1] == 46 and not cut and t <= 75.0, (outs, t)
    outs, inners, t, cut = simulate(47, 45.0, 0.3, 2.0, 30.0)
    assert cut and outs == [0] and inners == [0], (outs, t)  # the clock ends the loop: the job is run again
    outs, inners, t, cut = simulate(47, 400.0, 0.3, 2.0, 30.0, mode="none")
    assert outs == list(range(47)) and inners == []
    outs, inners, t, cut = simulate(47, 400.0, 0.3, 2.0, 30.0, mode="list", inside={3, 20})
    assert outs == list(range(47)) and inners == [3, 20]
    outs, inners, t, cut = simulate(47, 200.0, 0.3, 2.0, 30.0, have=set(range(0, 47, 2)))  # a second job fills the gaps
    assert sorted(set(outs) | set(range(0, 47, 2))) == list(range(47)) and not cut, outs
    print("drive_blocks1577 selftest ok")


if SELFTEST:
    if "--selftest" not in sys.argv[1:]:
        sys.exit("usage: drive_blocks1577.py --selftest   (the driver itself runs under pytest, from run1577.sh)")
    _selftest()
    sys.exit(0)

# ---------------------------------------------------------------- the device run
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from loguru import logger  # noqa: E402
from PIL import Image  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as tm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import (  # noqa: E402
    FLASH_SIGMA_GRIDS,
    MiniMaxH3FlashPipeline,
)
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils import cache  # noqa: E402
from models.tt_dit.utils.tensor import bf16_tensor, bf16_tensor_2dshard, local_device_to_torch  # noqa: E402

OUT = Path(os.environ["T1577_OUT"])
DEADLINE = float(os.environ["T1577_DEADLINE"])
JOB = os.environ.get("T1577_JOB", "")
SHA = os.environ.get("T1577_SHA", "")
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]  # the folder that holds fl2va_bf16/
CASES = os.environ["T1577_CASES"]
FRAME = os.environ["T1577_FRAME"]
REF_PROMPT = os.environ.get("T1517_REF_PROMPT", "")
INSIDE_MODE, INSIDE = parse_inside(os.environ.get("T1577_INSIDE"))
FORCE = os.environ.get("T1577_FORCE", "").strip()
# Task 1623, Step C: the blocks whose attention-half ops are dumped (input and output of each op); the run ends
# after the last of them.
OPS = frozenset(int(x) for x in os.environ.get("T1623_OPS", "").split(",") if x.strip())
OPS_POINTS = ("x", "n1", "q", "k", "v", "qn", "kn", "att", "ares")
OPSNOTE = {}
COMPOSER_CHECK = os.environ.get("T1577_COMPOSER_CHECK", "1").strip() != "0"
TOKEN = "ex4s-n107-f6-a-s42"
SEED, FORWARDS = 42, 6
REQUEST = dict(num_frames=107, height=768, width=1344)
SMALL = 8_000_000  # per-device elements up to which a transformer input is copied into entry.pt
SKIP_INPUTS = ("video_1BVC", "audio_1BAC", "rope_cos", "rope_sin")  # hidden-in holds the first two, files the rest

STATE = {"armed": False, "fired": False, "done": False, "rec": {}, "notes": {}, "errors": []}


class Stop1577(BaseException):
    """Ends the request after forward 0's dumps; a BaseException so no `except Exception` on the way out keeps it."""


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_", "T1577_", "T1517_", "T1608_", "T1623_"))}


def _err(what, e):
    text = f"{what}: {type(e).__name__}: {e}"[:400]
    STATE["errors"].append(text)
    logger.warning(f"T1577 note: {text}")


def _plain(v, depth=0):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().clone() if v.numel() <= SMALL else f"tensor {tuple(v.shape)}"
    if isinstance(v, (list, tuple)) and depth < 4:
        return [_plain(x, depth + 1) for x in v]
    if isinstance(v, dict) and depth < 4:
        return {str(k): _plain(x, depth + 1) for k, x in v.items()}
    return repr(v)[:300]


def _describe(obj):
    if isinstance(obj, torch.Tensor):
        return {"shape": list(obj.shape), "dtype": str(obj.dtype).replace("torch.", "")}
    if isinstance(obj, dict):
        return {"keys": sorted(str(k) for k in obj)}
    return {"type": type(obj).__name__}


def _bits_equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.bfloat16:
        return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))
    if a.dtype == torch.float32:
        return bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))
    return bool(torch.equal(a, b))


def _host_dtype(t, x):
    """bf16 on the device -> torch.bfloat16 (exact), float32 -> float32, integers -> int64."""
    try:
        dt = x.dtype
    except Exception:  # noqa: BLE001
        dt = x.get_dtype()
    if dt == ttnn.bfloat16:
        return t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)
    if dt == ttnn.float32:
        return t.float()
    return t if t.is_floating_point() else t.to(torch.int64)


class Writer:
    """One thread that saves what the loop hands it: <name>.tmp, then rename."""

    def __init__(self, folder):
        self.folder, self.files, self.errors, self.samples = folder, {}, [], []
        self.q = queue.Queue(maxsize=QUEUE_MAX)
        self.thread = threading.Thread(target=self._run, name="t1577-writer", daemon=True)
        self.thread.start()
        self.open = True

    def put(self, name, obj):
        self.q.put((name, obj))

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            name, t0 = item[0], time.time()
            try:
                tmp = self.folder / (name + ".tmp")
                torch.save(item[1], tmp)
                os.replace(tmp, self.folder / name)
                self.files[name] = _describe(item[1]) | {"job": JOB}
                self.samples.append(time.time() - t0)
            except Exception as e:  # noqa: BLE001 - the loop goes on; meta.json lists the failure
                self.errors.append(f"{name}: {type(e).__name__}: {e}"[:300])
            del item

    def tail(self):
        return TAIL_FIXED + (QUEUE_MAX + 1) * (estimate(self.samples) or WRITE_GUESS)

    def close(self):
        if self.open:
            self.open = False
            self.q.put(None)
            self.thread.join()


class Reader:
    """Host copies of mesh tensors. A tensor's device shards (ttnn.get_device_tensors, placed by
    tensor_topology().mesh_coords() as the tree's utils/tensor.py does) are read one by one with ttnn.to_torch (what
    the pipeline's local_device_to_torch does for one shard) and joined: along the TP mesh axis on tensor dim tp_dim,
    along the SP mesh axis on sp_dim; a None dim means the same tensor on every device of that axis (index 0 read)."""

    def __init__(self, tr):
        self.mesh = tr.mesh_device
        self.shape = tuple(int(v) for v in tuple(self.mesh.shape))
        self.tp_axis, self.sp_axis = int(tr.tp_mesh_axis), int(tr.sp_mesh_axis)
        self.tp_n, self.sp_n = self.shape[self.tp_axis], self.shape[self.sp_axis]
        assert len(self.shape) == 2 and {self.tp_axis, self.sp_axis} == {0, 1}, (self.shape, self.tp_axis, self.sp_axis)
        assert (self.tp_n, self.sp_n) == (int(tr.tp_factor), int(tr.sp_factor)), (self.shape, tr.tp_factor, tr.sp_factor)

    def shards(self, x):
        tensors = ttnn.get_device_tensors(x)
        try:
            coords = [tuple(int(v) for v in c) for c in x.tensor_topology().mesh_coords()]
            if len(coords) != len(tensors) or len(set(coords)) != len(coords):
                raise ValueError(f"{len(coords)} coordinates for {len(tensors)} shards")
            STATE["notes"].setdefault("coords", "tensor_topology().mesh_coords()")
        except Exception as e:  # noqa: BLE001
            coords = [(r, c) for r in range(self.shape[0]) for c in range(self.shape[1])]
            if len(coords) != len(tensors):
                raise
            STATE["notes"]["coords"] = f"row-major order assumed ({type(e).__name__}: {e})"[:300]
        return dict(zip(coords, tensors))

    def coord(self, t, s):
        c = [0, 0]
        c[self.tp_axis], c[self.sp_axis] = t, s
        return tuple(c)

    def read(self, x, sp_dim=None, tp_dim=None):
        sh = self.shards(x)
        rows = []
        for s in range(self.sp_n if sp_dim is not None else 1):
            parts = [ttnn.to_torch(sh[self.coord(t, s)]) for t in range(self.tp_n if tp_dim is not None else 1)]
            rows.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=tp_dim))
        return _host_dtype(rows[0] if len(rows) == 1 else torch.cat(rows, dim=sp_dim), x)

    def composer(self, x):
        """The tests' way (test_agmm_pairs_minimax_h3.py): dims[mesh axis] = tensor dim."""
        dims = [0, 0]
        dims[self.tp_axis], dims[self.sp_axis] = 3, 2
        comp = ttnn.ConcatMesh2dToTensor(self.mesh, dims=tuple(dims), mesh_shape=self.shape)
        return _host_dtype(ttnn.to_torch(x, mesh_composer=comp), x)

    def hidden(self, x):
        """A hidden-state tensor (rows split on SP, width on TP) as (rows, width)."""
        try:
            out = self.read(x, sp_dim=2, tp_dim=3)
            STATE["notes"].setdefault("reader", "device shards joined by mesh coordinate")
        except Exception as e:  # noqa: BLE001
            out = self.composer(x)
            STATE["notes"]["reader"] = f"ConcatMesh2dToTensor (the shard read failed: {type(e).__name__}: {e})"[:300]
        return out.reshape(-1, out.shape[-1])

    def small(self, x, pad_to):
        """A small input: (host copy, layout record)."""
        shape = [int(v) for v in x.shape]
        sp_dim = layout_of(shape, pad_to, self.sp_n)
        rec = {"device_shape": shape, "dtype": str(x.dtype), "sp_dim": sp_dim}
        try:
            host = self.read(x, sp_dim=sp_dim)
        except Exception as e:  # noqa: BLE001
            rec["reader"] = f"local_device_to_torch (the shard read failed: {type(e).__name__})"
            return _host_dtype(local_device_to_torch(x), x), rec
        if sp_dim is None:
            try:
                far = _host_dtype(ttnn.to_torch(self.shards(x)[self.coord(self.tp_n - 1, self.sp_n - 1)]), x)
                rec["same_on_far_device"] = _bits_equal(host, far)
            except Exception as e:  # noqa: BLE001
                rec["same_on_far_device"] = f"not checked: {type(e).__name__}"
        return host, rec


# ---------------------------------------------------------------- hooks on the pipeline's own helpers (records only)
_orig_load_model = cache.load_model


def _load_model(tt_model, **kw):
    """drive_flash1526.py's wrapper: this job converts and writes nothing large."""
    sub = kw.get("subfolder", "")
    if sub.startswith(("transformer", "text_encoder")) and kw.get("get_torch_state_dict") is not None and not tt_model.is_loaded():

        def refuse():
            raise RuntimeError(f"T1577 no converted leaf for '{sub}': this job converts and writes nothing large")

        kw = kw | {"get_torch_state_dict": refuse}
    return _orig_load_model(tt_model, **kw)


def _recorder(pipeline, name, limit=16):
    """Put a recording wrapper over a bound helper of the pipeline; returns the function that takes it off."""
    orig = getattr(pipeline, name)
    calls = STATE["rec"].setdefault(name, [])

    def wrapper(*a, **k):
        out = orig(*a, **k)
        if not STATE["fired"] and len(calls) < limit:
            try:
                calls.append({"args": _plain(list(a)), "kwargs": _plain(k), "out": _plain(out)})
            except Exception as e:  # noqa: BLE001 - a record, never the run
                _err(f"record of {name}", e)
        return out

    object.__setattr__(pipeline, name, wrapper)
    return lambda: pipeline.__dict__.pop(name, None)


def _ref_prompt_hook(pipeline):
    """Task 1517's reference-prompt hook: the prompt rows the CPU run used go in place of the device's own text rows.
    Read and upload are the tree's own prompt-reuse pair (local_device_to_torch, bf16_tensor). A mismatch keeps the
    device's rows and is written to meta.json and the log instead of ending the job."""
    orig = pipeline._encode_request_prompt
    rec = STATE["rec"].setdefault("ref_prompt", {"path": REF_PROMPT, "used": False})

    def wrapper(*a, **k):
        emb, tags = orig(*a, **k)
        if not REF_PROMPT or STATE["fired"]:
            return emb, tags
        try:
            ref = np.load(REF_PROMPT)
            rows, rtags = torch.from_numpy(ref["rows"]).float(), ref["tags"].reshape(-1)
            host = local_device_to_torch(emb).float().contiguous().clone()
            flat, n = host.view(-1, host.shape[-1]), rows.shape[0]
            dtags = tags.reshape(-1).cpu().numpy()
            rec.update(rows=n, device_rows=int(flat.shape[0]), device_tags=int(dtags.shape[0]), device_shape=[int(v) for v in emb.shape])
            if flat.shape[0] < n or flat.shape[1] != rows.shape[1] or dtags.shape[0] < n or not (dtags[:n] == rtags).all():
                raise RuntimeError(f"device rows {tuple(flat.shape)} / tags {dtags.shape} do not match the reference {tuple(rows.shape)}")
            rec["device_rel_to_ref"] = float((flat[:n] - rows).norm() / rows.norm())
            flat[:n] = rows
            new = bf16_tensor(host, device=pipeline.mesh_device)
            back = local_device_to_torch(new).float().reshape(-1, host.shape[-1])
            rec["upload_rel_to_ref"] = float((back[:n] - rows).norm() / rows.norm())
            if [int(v) for v in new.shape] != [int(v) for v in emb.shape] or rec["upload_rel_to_ref"] > 0.01:
                raise RuntimeError(f"upload shape {list(new.shape)} against {list(emb.shape)}, rel {rec['upload_rel_to_ref']}")
            rec["used"] = True
            logger.info(f"T1577 reference prompt rows in place: {n} rows")
            return new, tags
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:400]
            logger.warning(f"T1577 REF_PROMPT NOT USED, the device's own text rows stay: {rec['error']}")
            return emb, tags

    object.__setattr__(pipeline, "_encode_request_prompt", wrapper)
    return lambda: pipeline.__dict__.pop("_encode_request_prompt", None)


def _hook_inner(block, i, grab, grab_mod, ops=None):
    """Instance attributes over the class methods of block.norm1 / attn / norm2 (tt_dit's Module.__call__ calls
    self.forward, so the instance attribute is what runs) and over the block's own _compute_adaln_projection.
    Returns the function that takes them off again."""
    placed = []

    def over(obj, name, after):
        orig = getattr(obj, name)

        def wrapper(*a, **k):
            out = orig(*a, **k)
            after(out)
            return out

        object.__setattr__(obj, name, wrapper)
        placed.append((obj, name))

    try:
        over(block.norm1, "forward", lambda out: grab(f"block{i:02d}-n1.pt", out))
        over(block.attn, "forward", lambda out: grab(f"block{i:02d}-ares.pt", out))
        over(block.norm2, "forward", lambda out: grab(f"block{i:02d}-n2.pt", out))
        over(block, "_compute_adaln_projection", lambda out: grab_mod(f"block{i:02d}-mod.pt", out))
        if ops is not None:
            tag = f"block{i:02d}"

            def pre(obj, name, before):
                orig = getattr(obj, name)

                def wrapper(*a, **k):
                    try:
                        before(a, k)
                    except Exception as e:  # noqa: BLE001 - a read never ends the run
                        _err(f"ops pre-hook {name} of block {i}", e)
                    return orig(*a, **k)

                object.__setattr__(obj, name, wrapper)
                placed.append((obj, name))

            def norm1_in(a, k):
                ops(f"{tag}-x.pt", a[0] if a else k.get("x"), "h")
                OPSNOTE[f"{tag}-norm1-kwargs"] = sorted(k)
                ops(f"{tag}-n1w.pt", k.get("dynamic_weight"), "h")
                ops(f"{tag}-n1b.pt", k.get("dynamic_bias"), "h")

            def attn_in(a, k):
                OPSNOTE[f"{tag}-attn-kwargs"] = sorted(kk for kk, vv in k.items() if vv is not None)
                ops(f"{tag}-gate.pt", k.get("addcmul_gate"), "h")

            def qkv_out(out):
                for nm, t in zip(("q", "k", "v"), out):
                    ops(f"{tag}-{nm}.pt", t, "h")

            def to_out_in(a, k):
                OPSNOTE[f"{tag}-to_out-kwargs"] = sorted(kk for kk, vv in k.items() if vv is not None)
                ops(f"{tag}-att.pt", a[0] if a else None, "h")

            def cfg(nm):
                def note(out):
                    OPSNOTE.setdefault(f"{tag}-{nm}", str(out)[:600])
                return note

            pre(block.norm1, "forward", norm1_in)
            pre(block.attn, "forward", attn_in)
            over(block.attn.to_qkv, "forward", qkv_out)
            over(block.attn.norm_q, "forward", lambda out: ops(f"{tag}-qn.pt", out, "heads"))
            over(block.attn.norm_k, "forward", lambda out: ops(f"{tag}-kn.pt", out, "heads"))
            pre(block.attn.to_out, "forward", to_out_in)
            for nm in ("_exp_sdpa_program_config", "_ring_sdpa_program_config", "_sdpa_program_config"):
                if hasattr(block.attn, nm):
                    over(block.attn, nm, cfg(nm))
            for nm in ("use_ring", "use_fused_agmm", "dynamic_length", "num_heads", "head_dim", "sdpa_compute_kernel_config"):
                OPSNOTE[f"{tag}-attn.{nm}"] = str(getattr(block.attn, nm, "absent"))[:400]
    except Exception as e:  # noqa: BLE001
        _err(f"inner hooks of block {i}", e)

    def undo():
        for obj, name in placed:
            obj.__dict__.pop(name, None)

    return undo


# ---------------------------------------------------------------- T1577_FORCE
def _load_force():
    """(device block, CPU tensor (rows, 5376) float32, the CPU run's layout) or None. Read before the device works."""
    if not FORCE:
        return None
    nn, path = FORCE.split(":", 1)
    obj = torch.load(path, map_location="cpu")
    cpu = obj["hidden"] if isinstance(obj, dict) else obj
    cpu = cpu.float().reshape(-1, cpu.shape[-1])
    lay = torch.load(Path(path).parent / "layout.pt", map_location="cpu")
    assert cpu.shape[1] == HIDDEN and cpu.shape[0] == lay["token_tags"].numel(), (tuple(cpu.shape), lay["token_tags"].shape)
    return int(nn), cpu, {k: lay[k].reshape(-1).long() for k in ("text_indices", "video_indices", "audio_indices")}


def _force_rows(lay, entry, logical_n):
    """(packed rows, the authors' rows) of the logical sequence: text in order, the start picture's rows after it,
    then each audio / video target row at the packed row the device's own out indices name."""
    calls = STATE["rec"].get("_assembly_indices") or []
    if len(calls) != 1 or len(calls[0]["args"]) < 6:
        raise RuntimeError(f"T1577_FORCE needs one recorded _assembly_indices call, got {len(calls)}")
    spec, _caps, l_len, a_len, v_len, _rung = calls[0]["args"][:6]
    vsa = calls[0]["args"][6] if len(calls[0]["args"]) > 6 else calls[0]["kwargs"].get("vsa_geometry")
    n_text, n_aud, vi = lay["text_indices"].numel(), lay["audio_indices"].numel(), lay["video_indices"]
    n_cond = vi.numel() - int(v_len)
    if vsa is not None or len(spec) != 1 or spec[0][0] != "video" or int(spec[0][1]) != n_cond:
        raise RuntimeError(f"T1577_FORCE: condition rows {spec} / vsa {vsa} are not one video block of {n_cond} rows")
    if (int(l_len), int(a_len)) != (n_text, n_aud) or n_text + n_cond + n_aud + int(v_len) != logical_n:
        raise RuntimeError(f"T1577_FORCE: counts {l_len}/{n_cond}/{a_len}/{v_len} against {n_text}/{n_aud}/{logical_n}")
    vout = entry["inputs"]["video_out_indices"].reshape(-1)[: int(v_len)].long()
    aout = entry["inputs"]["audio_out_indices"].reshape(-1)[:n_aud].long()
    packed = torch.cat([torch.arange(n_text), n_text + torch.arange(n_cond), aout, vout])
    author = torch.cat([lay["text_indices"], vi[:n_cond], lay["audio_indices"], vi[n_cond:]])
    if packed.unique().numel() != logical_n or int(packed.max()) != logical_n - 1 or author.unique().numel() != logical_n:
        raise RuntimeError("T1577_FORCE: the packed rows are not one row per logical row")
    return packed, author


# ---------------------------------------------------------------- forward 0
_forward_stock = tm.MiniMaxH3Transformer3DModel.forward


# ---------------------------------------------------------------- task 1608: fp32 accumulation in the ring SDPA
FP32 = os.environ.get("T1608_SDPA_FP32", "") == "1"
# Pairs tried, in turn, when the model's own (q, k) chunk pair does not fit on the op's fp32 path. Same k chunk first:
# the output is summed over the K chunks, so the k chunk sets the order of that sum; the q chunk only sets how many
# Q chunks a core walks.
PAIRS = [tuple(int(v) for v in p.split("x")) for p in os.environ.get("T1608_PAIRS", "128x512,128x256").split(",") if p]
T1608 = {"fp32": FP32, "armed_blocks": 0, "calls": 0, "fp32_calls": 0, "own_pair": None, "pair": None, "refused": [], "rows": None}
_T1608_PC = {"pc": None}
_ring_stock = ttnn.transformer.ring_joint_scaled_dot_product_attention


def _first_line(e):
    text = str(e).split("backtrace")[0]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return " | ".join(lines)[:900]


def _ring_fp32(*args, **kw):
    ck, pc = kw.get("compute_kernel_config"), kw.get("program_config")
    T1608["calls"] += 1
    if ck is None or pc is None or not ck.fp32_dest_acc_en:
        return _ring_stock(*args, **kw)
    T1608["fp32_calls"] += 1
    if T1608["pair"] is not None:  # settled by the first fp32 call
        if _T1608_PC["pc"] is not None:
            kw["program_config"] = _T1608_PC["pc"]
        return _ring_stock(*args, **kw)
    own = (int(pc.q_chunk_size), int(pc.k_chunk_size))
    T1608["own_pair"] = list(own)
    try:
        T1608["rows"] = [int(v) for v in kw["input_tensor_q"].shape]
    except Exception:  # noqa: BLE001
        pass
    last = None
    for pair in [own] + [p for p in PAIRS if p != own]:
        cfg = pc
        if pair != own:
            cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=pc.compute_with_storage_grid_size, q_chunk_size=pair[0], k_chunk_size=pair[1],
                exp_approx_mode=pc.exp_approx_mode, min_blocked_pack_tiles=pc.min_blocked_pack_tiles,
                matmul_math_fidelity=pc.matmul_math_fidelity,
            )  # fmt: skip
        try:
            out = _ring_stock(*args, **{**kw, "program_config": cfg})
            ttnn.synchronize_device(kw["mesh_device"])
        except Exception as e:  # noqa: BLE001 - the op refused this pair: log its first error line, try the next
            last = e
            T1608["refused"].append({"pair": list(pair), "error": _first_line(e)})
            logger.info(f"T1608 ring SDPA with fp32_dest_acc_en refused (q, k) chunks {pair} at q shape {T1608['rows']}: FIRST ERROR LINE: {_first_line(e)}")
            continue
        T1608["pair"] = list(pair)
        _T1608_PC["pc"] = None if pair == own else cfg
        logger.info(f"T1608 ring SDPA with fp32_dest_acc_en ran with (q, k) chunks {pair} (the model's own: {own}) at q shape {T1608['rows']}, fidelity {ck.math_fidelity}, matmul fidelity {pc.matmul_math_fidelity}")
        return out
    logger.info(f"T1608 ring SDPA with fp32_dest_acc_en: every pair refused {[r['pair'] for r in T1608['refused']]}: stop")
    raise last


def _arm_fp32(tr):
    """fp32_dest_acc_en=True on every block's attention (HiFi2 and approx off as the model sets them)."""
    for i, block in enumerate(tr.transformer_blocks):
        attn = block.attn
        if getattr(attn, "sdpa_matmul_fidelity", None) is not None:
            raise RuntimeError(f"T1608 block {i}: sdpa_matmul_fidelity is {attn.sdpa_matmul_fidelity}: unset MINIMAX_H3_SDPA_MM_FIDELITY (the op's fp32 path refuses a matmul fidelity)")
        if not attn.use_ring or getattr(attn, "use_exp_ring_sdpa", False):
            raise RuntimeError(f"T1608 block {i}: not the ring joint SDPA path (use_ring {attn.use_ring}, exp ring {getattr(attn, 'use_exp_ring_sdpa', None)})")
        attn.sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            tr.mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True
        )
        T1608["armed_blocks"] += 1
    ttnn.transformer.ring_joint_scaled_dot_product_attention = _ring_fp32
    logger.info(f"T1608 fp32_dest_acc_en=True set on the attention of {T1608['armed_blocks']} blocks; pairs after the model's own: {PAIRS}")


# ---- task 1623: which matmul-family calls accumulate in fp32, and fp32 forced on where it is off ---------------------
FF_FP32 = os.environ.get("T1623_FF_FP32", "") == "1"
T1623 = {"ff_fp32": FF_FP32, "census": {}, "forced": {}, "refused": [], "wrapped": [], "absent": []}
_T1623 = {"dev": None, "no": set(), "installed": False}
_MM_OPS = [("experimental", n) for n in ("minimal_matmul", "all_gather_minimal_matmul_async", "strided_all_gather_minimal_matmul_async", "minimal_matmul_strided_reduce_scatter_async", "minimal_matmul_split", "dit_minimal_matmul_addcmul_fused")]
_MM_OPS += [(None, "linear"), (None, "matmul")]
_NORM_OPS = [("experimental", n) for n in ("dit_fused_distributed_rmsnorm", "dit_rms_norm_unary_fused", "dit_fused_distributed_layernorm")] + [(None, "layer_norm")]


def _site():
    """The model-code callers of the op, innermost first (file:Class.function:line), at most three."""
    f, out = sys._getframe(2), []
    while f is not None and len(out) < 3:
        fn = f.f_code.co_filename
        if "/models/tt_dit/" in fn and "/tests/" not in fn:
            me = f.f_locals.get("self")
            out.append(f"{Path(fn).name}:{type(me).__name__ + '.' if me is not None else ''}{f.f_code.co_name}:{f.f_lineno}")
        f = f.f_back
    return " < ".join(out) or "?"


def _ck_tag(ck):
    if ck is None:
        return "no config (the op's default)"
    return f"fp32={getattr(ck, 'fp32_dest_acc_en', '?')} {str(getattr(ck, 'math_fidelity', '?')).split('.')[-1]} approx={getattr(ck, 'math_approx_mode', '?')}"


def _wrap_op(mod, name, force):
    holder = ttnn if mod is None else getattr(ttnn, mod, None)
    stock = getattr(holder, name, None) if holder is not None else None
    label = f"{mod + '.' if mod else ''}{name}"
    if stock is None:
        T1623["absent"].append(label)
        return

    def op(*args, **kw):
        ck = kw.get("compute_kernel_config")
        key = f"{label} | {_ck_tag(ck)} | {_site()}"
        T1623["census"][key] = T1623["census"].get(key, 0) + 1
        if not (force and FF_FP32 and ck is not None and getattr(ck, "fp32_dest_acc_en", True) is False) or key in _T1623["no"]:
            return stock(*args, **kw)
        cfg = ttnn.init_device_compute_kernel_config(
            _T1623["dev"].arch(),
            math_fidelity=ck.math_fidelity,
            math_approx_mode=ck.math_approx_mode,
            fp32_dest_acc_en=True,
            packer_l1_acc=bool(getattr(ck, "packer_l1_acc", False)),
        )
        try:
            out = stock(*args, **{**kw, "compute_kernel_config": cfg})
            ttnn.synchronize_device(_T1623["dev"])
        except Exception as e:  # noqa: BLE001 - the op refused fp32: its first line, then the model's own config
            _T1623["no"].add(key)
            T1623["refused"].append({"call": key, "error": _first_line(e)})
            logger.info(f"T1623 {key}: refused fp32_dest_acc_en: FIRST ERROR LINE: {_first_line(e)}")
            return stock(*args, **kw)
        T1623["forced"][key] = T1623["forced"].get(key, 0) + 1
        return out

    setattr(holder, name, op)
    T1623["wrapped"].append(label)


def _install_census(tr):
    _T1623["dev"] = tr.mesh_device
    if _T1623["installed"]:
        return
    _T1623["installed"] = True
    for mod, name in _MM_OPS:
        _wrap_op(mod, name, True)
    for mod, name in _NORM_OPS:
        _wrap_op(mod, name, False)
    logger.info(f"T1623 census on {T1623['wrapped']} (not in this ttnn: {T1623['absent']}); fp32 forced where off: {FF_FP32}")


def _forward_hook(self, *, traced: bool = False, **inputs):
    if not STATE["armed"] or STATE["fired"]:
        return _forward_stock(self, traced=traced, **inputs)
    STATE["fired"] = True
    _dump_forward(self, traced, inputs)
    raise Stop1577()


def _write_meta(folder, meta):
    tmp = folder / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1, default=str) + "\n")
    os.replace(tmp, folder / "meta.json")


def _dump_forward(tr, traced, inputs):
    folder = OUT / "blocks"
    folder.mkdir(parents=True, exist_ok=True)
    notes, force = STATE["notes"], STATE.get("force")
    rd = Reader(tr)
    n = int(tr.num_blocks)
    pad_to = int(inputs["pad_to"])
    if FP32:
        _arm_fp32(tr)
    _install_census(tr)
    old = {}
    try:
        old = json.loads((folder / "meta.json").read_text())
    except Exception:  # noqa: BLE001 - no earlier job
        pass
    meta = {
        "task": 1577, "token": TOKEN, "sha": SHA, "job": JOB, "jobs": list(old.get("jobs", [])) + [JOB],
        "switches": _switches(), "mesh": list(rd.shape), "tp": [rd.tp_axis, rd.tp_n], "sp": [rd.sp_axis, rd.sp_n],
        "traced_arg": bool(traced), "num_blocks": n, "pad_to": pad_to, "inside": os.environ.get("T1577_INSIDE", "auto"),
        "force": FORCE or None, "input_keys": sorted(inputs), "complete": False, "stop": None,
        "dynamic_length": bool(getattr(tr, "dynamic_length", False)),
    }  # fmt: skip
    if old and (old.get("force") or None) != (FORCE or None):
        raise RuntimeError(f"T1577 {folder} holds a dump with T1577_FORCE={old.get('force')}: another label is needed")
    writer = Writer(folder)
    undo = None
    try:
        # ---- what enters: the small inputs, read before prologue touches anything
        entry = {"inputs": {}, "layout": {}, "pad_to": pad_to, "token": TOKEN, "job": JOB}
        for name, val in inputs.items():
            try:
                if isinstance(val, ttnn.Tensor):
                    shape = [int(v) for v in val.shape]
                    if name in SKIP_INPUTS or math.prod(shape) > SMALL:
                        entry["layout"][name] = {"device_shape": shape, "dtype": str(val.dtype), "copied": False}
                    else:
                        entry["inputs"][name], entry["layout"][name] = rd.small(val, pad_to)
                else:
                    entry["inputs"][name] = _plain(val)
            except Exception as e:  # noqa: BLE001
                _err(f"entry read of {name}", e)
        ln = entry["inputs"].get("logical_n")
        logical_n = int(ln.reshape(-1)[0]) if isinstance(ln, torch.Tensor) else ln if isinstance(ln, int) else None
        entry["logical_n"] = meta["logical_n"] = logical_n

        hidden, carry = tr.prologue(traced=traced, **inputs)
        h_in = rd.hidden(hidden)
        meta["hidden_shape"], meta["hidden_device_shape"] = list(h_in.shape), [int(v) for v in hidden.shape]
        if tuple(h_in.shape) != (pad_to, HIDDEN):
            try:
                raw = {str(c): _host_dtype(ttnn.to_torch(t), hidden) for c, t in rd.shards(hidden).items()}
                writer.put("hidden-in-raw.pt", raw)
            except Exception as e:  # noqa: BLE001
                _err("raw copy of hidden-in", e)
            raise AssertionError(f"T1577 hidden-in read back as {tuple(h_in.shape)}, expected {(pad_to, HIDDEN)}")
        if COMPOSER_CHECK and old.get("composer_check") != "equal":
            try:
                meta["composer_check"] = "equal" if _bits_equal(rd.composer(hidden).reshape(-1, HIDDEN), h_in) else "DIFFERS"
                if meta["composer_check"] != "equal":
                    writer.put("hidden-in-composer.pt", rd.composer(hidden).reshape(-1, HIDDEN))
            except Exception as e:  # noqa: BLE001
                meta["composer_check"] = f"not run: {type(e).__name__}: {e}"[:300]
        else:
            meta["composer_check"] = old.get("composer_check", "off")
        logger.info(f"T1577 hidden-in {tuple(h_in.shape)} {h_in.dtype}, composer check: {meta['composer_check']}")

        # ---- a second job into the same folder keeps the block files only when what enters is bit-equal
        resume = False
        if (folder / "hidden-in.pt").exists():
            try:
                resume = _bits_equal(torch.load(folder / "hidden-in.pt", map_location="cpu"), h_in)
            except Exception as e:  # noqa: BLE001
                _err("read of the kept hidden-in.pt", e)
            if not resume:
                aside = OUT / f"blocks.before-{JOB or int(time.time())}"
                writer.close()
                os.rename(folder, aside)
                folder.mkdir()
                writer = Writer(folder)
                meta["jobs"], old = [JOB], {}
                notes["resume"] = f"hidden-in differs from the kept one: the earlier files are in {aside.name}"
            else:
                notes["resume"] = "hidden-in bit-equal to the kept one: block files that exist are kept"
        meta["resumed"] = resume
        writer.files.update(old.get("files", {}) if resume else {})
        if not resume:
            writer.put("hidden-in.pt", h_in)
        del h_in

        stack = carry.stack_args  # (logical_n, temb, adaln_idx, rope_cos, rope_sin): what every block gets
        for name, x in (("rope-cos.pt", stack[3]), ("rope-sin.pt", stack[4])):
            host = rd.read(x, sp_dim=2)
            meta[name[:-3].replace("-", "_") + "_shape"] = list(host.shape)
            writer.put(name, host.reshape(-1, host.shape[-1]))
        try:
            entry["temb"], entry["layout"]["temb"] = rd.small(carry.temb, pad_to)
            entry["stack_kwargs"] = {k: (None if v is None else [int(d) for d in v.shape]) for k, v in carry.stack_kwargs.items()}
        except Exception as e:  # noqa: BLE001
            _err("entry read of the carry", e)
        rec = STATE["rec"]
        entry.update(
            assembly=rec.get("_assembly_indices"), output_indices=rec.get("_output_indices"),
            timestep_rows=rec.get("_timestep_rows"), bucket=rec.get("_select_bucket"), noise=rec.get("noise"),
            ref_prompt=rec.get("ref_prompt"),
        )  # fmt: skip
        writer.put("entry.pt", entry)
        if "noise_rows" in rec:
            writer.put("noise.pt", rec.pop("noise_rows"))
        meta["ref_prompt"], meta["noise"] = rec.get("ref_prompt"), rec.get("noise")
        meta["stack_kwargs"] = entry.get("stack_kwargs")

        force_at, force_rows = -1, None
        if force is not None:
            force_at = force[0]
            assert 0 <= force_at < n, force_at
            force_rows = _force_rows(force[2], entry, logical_n)  # refuses here, before a block runs

        # ---- the blocks
        def have(name):
            return resume and (folder / name).exists()

        plan = Planner(n, INSIDE_MODE, INSIDE)
        need_all = [j for j in range(n) if j >= force_at and not have(f"block{j:02d}.pt")]
        verify_at = next((j for j in range(n) if have(f"block{j:02d}.pt")), None)
        inner_s = [0.0]
        fired = set()

        def grab(name, x):
            t0 = time.time()
            try:
                host = rd.hidden(x)
                if tuple(host.shape) != (pad_to, HIDDEN):
                    _err(f"shape of {name}", ValueError(f"{tuple(host.shape)}"))
                writer.put(name, host)
                fired.add(name)
            except Exception as e:  # noqa: BLE001 - an inner point never ends the run
                _err(f"read of {name}", e)
            plan.read(time.time() - t0)
            inner_s[0] += time.time() - t0

        def opgrab(name, x, kind):
            """One op tensor of the attention half: rows joined on SP; heads (kind heads, dim 1) or width (dim 3) on TP."""
            t0 = time.time()
            try:
                if x is None:
                    OPSNOTE[name] = "None"
                    return
                shape = [int(v) for v in x.shape]
                host = rd.read(x, sp_dim=2, tp_dim=1 if kind == "heads" else 3)
                OPSNOTE[name] = {"device_shape": shape, "device_dtype": str(x.dtype), "host_shape": list(host.shape), "host_dtype": str(host.dtype), "read_s": round(time.time() - t0, 2)}
                writer.put(name, host)
                fired.add(name)
            except Exception as e:  # noqa: BLE001 - an op read never ends the run
                _err(f"ops read of {name}", e)
            inner_s[0] += time.time() - t0

        if OPS:
            need_all = [j for j in need_all if j in OPS]

        def grab_mod(name, x):
            t0 = time.time()
            try:
                sh = rd.shards(x)
                parts = [_host_dtype(ttnn.to_torch(sh[rd.coord(t, 0)]), x) for t in range(rd.tp_n)]
                writer.put(name, torch.stack([p.reshape(p.shape[-2], p.shape[-1]) for p in parts]))
            except Exception as e:  # noqa: BLE001
                _err(f"read of {name}", e)
            inner_s[0] += time.time() - t0

        for i in range(n):
            left, tail = DEADLINE - time.time(), writer.tail()
            if left < tail:
                meta["stop"] = f"out of time before block {i}"
                break
            if i == force_at:
                host = rd.hidden(hidden)
                packed, author = force_rows
                host = host.float()
                host[packed] = force[1][author]
                new = bf16_tensor_2dshard(
                    host.reshape(1, 1, pad_to, HIDDEN), device=rd.mesh, shard_mapping={rd.sp_axis: 2, rd.tp_axis: 3}
                )
                if [int(v) for v in new.shape] != [int(v) for v in hidden.shape]:
                    raise RuntimeError(f"T1577_FORCE upload shape {list(new.shape)} against {list(hidden.shape)}")
                back = rd.hidden(new)
                notes["force_upload"] = "bit-equal to the CPU rows rounded to bf16" if _bits_equal(back, host.to(torch.bfloat16)) else "DIFFERS"
                writer.put(f"forced-in{i:02d}.pt", back)
                hidden = new
                del host, back
            need = [j for j in need_all if j >= i]
            inner_have = all(have(f"block{i:02d}-{p}.pt") for p in POINTS)
            read_out, inner = plan.choose(i, need, left, tail, inner_have)
            read_out = (read_out or i == verify_at) and i >= force_at
            inner = inner and i >= force_at
            if OPS:
                read_out, inner = i in OPS, i in OPS
            if inner:
                undo = _hook_inner(tr.transformer_blocks[i], i, grab, grab_mod, ops=opgrab if i in OPS else None)
            inner_s[0], t0 = 0.0, time.time()
            try:
                hidden, carry = tr.run_blocks(hidden, carry, start=i, end=i + 1)
                ttnn.synchronize_device(rd.mesh)
            finally:
                if undo is not None:
                    undo()
                    undo = None
            plan.ran(i, max(time.time() - t0 - inner_s[0], 0.0))
            if inner:
                missing = [p for p in POINTS if f"block{i:02d}-{p}.pt" not in fired]
                if missing:
                    _err(f"inner points of block {i}", RuntimeError(f"no read for {missing}: the hook did not run"))
            if read_out:
                t0 = time.time()
                host = rd.hidden(hidden)
                if tuple(host.shape) != (pad_to, HIDDEN):
                    raise AssertionError(f"T1577 block {i} read back as {tuple(host.shape)}, expected {(pad_to, HIDDEN)}")
                if i == verify_at:
                    same = _bits_equal(torch.load(folder / f"block{i:02d}.pt", map_location="cpu"), host)
                    notes["resume_check"] = f"block {i} reads back {'bit-equal to' if same else 'DIFFERENT from'} the kept file"
                    if not same:  # the earlier job's later files no longer stand: read every block from here on
                        need_all = [j for j in range(n) if j >= i]
                        notes["resume_stale"] = sorted(k for k in writer.files if k.startswith("block") and k > f"block{i:02d}")
                        resume = False
                        writer.put(f"block{i:02d}.pt", host)
                else:
                    writer.put(f"block{i:02d}.pt", host)
                del host
                plan.read(time.time() - t0)
            logger.info(f"T1577 block {i:02d}: output {'read' if read_out else 'not read'}, inner points {'yes' if inner else 'no'}, {len(need)} outputs still wanted")
            if OPS and i >= max(OPS):
                meta["ops_stop"] = f"ops run: ended after block {i}"
                break
        else:
            video, audio = tr.epilogue(hidden, carry)
            for name, x in (("v.pt", video), ("va.pt", audio)):
                host, lay = rd.small(x, pad_to)
                meta[name[:-3] + "_layout"] = lay
                writer.put(name, host.reshape(-1, host.shape[-1]))
    except KeyboardInterrupt as e:
        meta["stop"] = f"interrupted: {e}"
        raise
    finally:
        if undo is not None:
            undo()
        try:
            writer.close()
        finally:
            files = {k: v for k, v in sorted(writer.files.items()) if (folder / k).exists()}
            stale = set(notes.get("resume_stale", [])) - {k for k, v in files.items() if v.get("job") == JOB}
            wanted = ["entry.pt", "hidden-in.pt", "rope-cos.pt", "rope-sin.pt", "v.pt", "va.pt"]
            wanted += [f"block{j:02d}.pt" for j in range(n) if force is None or j >= force[0]]
            if OPS:
                wanted = ["entry.pt", "rope-cos.pt", "rope-sin.pt"] + [f"block{j:02d}-{p}.pt" for j in sorted(OPS) for p in OPS_POINTS]
                meta["t1623_ops"] = dict(OPSNOTE)
            missing = [k for k in wanted if k not in files or k in stale]
            meta["t1608"] = dict(T1608)
            meta["t1623_jobs"] = {**old.get("t1623_jobs", {}), str(JOB): {k: (sorted(v) if isinstance(v, set) else v) for k, v in T1623.items()}}
            meta.update(
                files=files, missing=missing, errors=STATE["errors"] + writer.errors, notes=notes,
                blocks_read=[j for j in range(n) if f"block{j:02d}.pt" in files],
                inner_blocks=[j for j in range(n) if all(f"block{j:02d}-{p}.pt" in files for p in POINTS)],
                mod_blocks=[j for j in range(n) if f"block{j:02d}-mod.pt" in files],
                complete=not missing and not writer.errors and meta["stop"] is None,
            )  # fmt: skip
            _write_meta(folder, meta)
            logger.info(f"T1577 dump: complete={meta['complete']} blocks read {len(meta['blocks_read'])}/{n}, inner {meta['inner_blocks']}, stop={meta['stop']}")
    STATE["done"] = True


# ---------------------------------------------------------------- the request
def _run(mesh_device):
    prompt = json.loads(Path(CASES).read_text())["ex4"]["video_prompt"]
    image = Image.open(FRAME).convert("RGB")
    assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"
    assert FORWARDS in FLASH_SIGMA_GRIDS, sorted(FLASH_SIGMA_GRIDS)
    STATE["force"] = _load_force()
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    undo = []
    draw0 = pm.draw_request_latents
    cache.load_model = _load_model
    try:
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH)
        logger.info(f"T1577 pipeline built, switches {_switches()}")

        def draw(*args, **kw):
            out = draw0(*args, **kw)
            if "noise" not in STATE["rec"]:  # the request's own draw is the first one
                try:
                    rows = [t.detach().float().cpu().clone() if isinstance(t, torch.Tensor) else None for t in out]
                    STATE["rec"]["noise"] = {
                        "generator": "torch.Generator().manual_seed(seed)", "seed": SEED,
                        "parts": [None if t is None else {"shape": list(t.shape), "sha256_of_float32_bytes": hashlib.sha256(np.ascontiguousarray(t.numpy()).tobytes()).hexdigest()} for t in rows],
                    }  # fmt: skip
                    STATE["rec"]["noise_rows"] = rows
                except Exception as e:  # noqa: BLE001 - a record, never the run
                    _err("record of the start noise", e)
            return out

        pm.draw_request_latents = draw
        for name in ("_assembly_indices", "_output_indices", "_timestep_rows", "_select_bucket"):
            try:
                undo.append(_recorder(pipeline, name))
            except Exception as e:  # noqa: BLE001
                _err(f"recorder on {name}", e)
        undo.append(_ref_prompt_hook(pipeline))

        def on_event(ev):
            if type(ev).__name__ == "DenoiseStep" and not STATE["fired"]:
                raise RuntimeError("T1577 a denoise step ended before the forward hook ran: the hook is not on the called path")

        tm.MiniMaxH3Transformer3DModel.forward = _forward_hook
        STATE["armed"] = True
        try:
            pipeline(prompt, seed=SEED, on_event=on_event, num_inference_steps=FORWARDS + 1, image=image, **REQUEST)
            if not STATE["done"]:
                raise RuntimeError("T1577 the pipeline call returned: the forward hook did not stop the request")
            logger.warning("T1577 the pipeline call returned after the dump: the stop was swallowed on the way out")
        except Stop1577:
            logger.info("T1577 request stopped after forward 0")
        except BaseException as e:  # noqa: BLE001
            if not STATE["done"] or isinstance(e, KeyboardInterrupt):
                raise
            logger.warning(f"T1577 request stopped after forward 0; the way out raised {type(e).__name__}: {e}"[:400])
    finally:
        STATE["armed"] = False
        tm.MiniMaxH3Transformer3DModel.forward = _forward_stock
        pm.draw_request_latents = draw0
        cache.load_model = _orig_load_model
        for f in undo:
            f()
    del pipeline
    gc.collect()


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1577(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stopped").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except KeyboardInterrupt as e:
        (OUT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1577 stopped: {type(e).__name__}: {e}")
    gc.collect()
