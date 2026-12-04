"""selftest1306.py: class Blocks of drive_t1306.py on fake device tensors (CPU only, no device opened).
Run: bash selftest1306.sh. Checks the shard joins, the keep list, the whole-or-nothing files and the restore."""
import importlib.util
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import torch

tmp = Path(tempfile.mkdtemp(prefix="selftest1306-", dir=os.environ["TMPDIR"]))
os.environ.update(T1306_ROOT=str(tmp / "root"), T1306_DEADLINE=str(time.time() + 530), T1306_BLOCKS=str(tmp / "blocks"), T1306_JOB="900")
spec = importlib.util.spec_from_file_location("drive_t1306", sys.argv[1])
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
real = d.ttnn
NTP, NSP, N, W = 4, 8, 16, 1344


class Fake:
    def __init__(self, parts, dtype):
        self.parts, self.dtype = parts, dtype

    def tensor_topology(self):
        return types.SimpleNamespace(mesh_coords=lambda: list(self.parts))


def shard(full, dtype=None):  # [NSP*N, NTP*W] -> device parts, TP on mesh axis 0, SP on mesh axis 1
    return Fake({(tp, sp): full[sp * N:(sp + 1) * N, tp * W:(tp + 1) * W].reshape(1, 1, N, W).clone() for tp in range(NTP) for sp in range(NSP)}, dtype or real.bfloat16)


d.ttnn = types.SimpleNamespace(bfloat16=real.bfloat16, get_device_tensors=lambda x: list(x.parts.values()), to_torch=lambda t: t)
d.pm = types.SimpleNamespace(local_device_to_torch=lambda v: v, MINIMAX_H3_MODALITY_NUM=3)
g = torch.Generator().manual_seed(1)
E = torch.randn(NSP * N, NTP * W, generator=g).to(torch.bfloat16)
OUT = {}


class Block:
    def forward(self, x, logical_n, **kw):
        k = self.k
        OUT[(self.owner.run, k)] = full = (E.float() * (k + 2) + self.owner.run).to(torch.bfloat16)
        return shard(full)

    def __call__(self, *a, **kw):
        return self.forward(*a, **kw)


class Block2(Block):
    pass


class Tr:
    def __init__(self):
        self.transformer_blocks, self.run = [], 0
        self.temb = torch.randn(1, 1, 4, 2688)
        self.cos = torch.randn(1, 1, NSP * N, 128)
        self.idx = torch.arange(NSP * N).reshape(1, 1, 1, -1)
        for k in range(50):
            b = (Block2 if k % 2 else Block)()
            b.k, b.owner = k, self
            self.transformer_blocks.append(b)

    def prologue(self, **kw):
        rep = lambda t: Fake({(tp, sp): t.clone() for tp in range(NTP) for sp in range(NSP)}, real.float32)
        sp_only = lambda t, dim: Fake({(tp, sp): t.narrow(dim, sp * N, N).clone() for tp in range(NTP) for sp in range(NSP)}, real.float32)
        carry = types.SimpleNamespace(stack_args=(rep(torch.tensor([[[[NSP * N - 3]]]])), rep(self.temb), sp_only(self.idx, 3), sp_only(self.cos, 2), sp_only(-self.cos, 2)))
        return shard(E), carry

    def forward(self):
        self.run += 1
        h, carry = self.prologue()
        for b in self.transformer_blocks:
            h = b(h, None)
        return h


class Pipe:
    tp_axis, sp_axis, adaln_slot_roles = 0, 1, ("video", "audio", "condition_video", "condition_audio")

    def __init__(self):
        self._transformer, self.before = Tr(), []
        self._tt_timestep = types.SimpleNamespace(value=torch.tensor([1.0]))

    def _before_step(self, transformer, step):
        self.before.append(step)


def bits(t):
    return t.contiguous().view(torch.int16).numpy()


def run(p, blocks):
    for i in range(4):
        p._before_step(p._transformer, i)
        p._transformer.forward()
        blocks.step(i + 1)


# 1: everything fits; a warm-up forward before the denoise loop is not taken for forward 1
p = Pipe()
root = Path(os.environ["T1306_BLOCKS"])
b = d.Blocks(p, root)
b.install()
b.layout(types.SimpleNamespace(sequence_length=125, num_condition_video_rows=4, num_condition_audio_rows=0, position_ids=torch.arange(6).reshape(2, 3),
                               token_tags=torch.arange(5), video_indices=torch.arange(4), audio_indices=torch.arange(2), text_indices=torch.arange(3)), torch.arange(7))
p._transformer.forward()  # a warm-up: run 1
run(p, b)  # forward 1 is run 2
b.restore()
m = b.finish()
assert not m["errors"], m["errors"]
assert m["prologue_call_of_forward_1"] == 2 and m["prologue_calls"] == 5 and m["kept"] == list(range(50)) and m["not_kept"] == [], m
assert np.array_equal(np.load(root / "E.npy"), bits(E)) and m["hidden"]["tp_fractured"] and m["hidden"]["saved_as"].startswith("bf16")
for k in range(50):
    a = np.load(root / f"B{k:02d}.npy")
    assert a.dtype == np.int16 and np.array_equal(a, bits(OUT[(2, k)])), k
assert np.array_equal(np.load(root / "T.npy"), p._transformer.temb.numpy()) and np.array_equal(np.load(root / "rope_cos.npy"), p._transformer.cos.numpy())
assert np.array_equal(np.load(root / "adaln_idx.npy"), np.arange(NSP * N)) and np.load(root / "logical_n.npy").tolist() == [NSP * N - 3]
assert np.load(root / "layout-position_ids.npy").shape == (2, 3) and m["layout"]["text_tokens"] == 7
assert p.before == [0, 1, 2, 3] and "_before_step" not in vars(p) and "prologue" in Tr.__dict__ and Tr.prologue.__name__ == "prologue"
assert Block.forward.__qualname__ == "Block.forward" and "forward" not in Block2.__dict__, "restore"
assert not list(root.glob(".*tmp")), "a temp file is left"
back = torch.from_numpy(np.load(root / "B07.npy")).view(torch.bfloat16).float()
assert torch.equal(back, OUT[(2, 7)].float())
# 2: a second job: nothing missing -> nothing read again, E beside the first job's
d.JOB = "901"
p = Pipe(); b = d.Blocks(p, root); b.install(); run(p, b); b.restore(); m = b.finish()
assert m["keep"] == [] and m["kept"] == [] and (root / "E-job901.npy").exists() and not m["errors"], m
# 3: little time: an even spread with the first and the last; then a job that keeps the rest
root3 = tmp / "blocks3"
d.JOB, d.RESERVE = "902", 0.0
p = Pipe(); b = d.Blocks(p, root3); b.install()
t0 = d.DEADLINE
orig_inputs = b._inputs
def short(this, out):
    d.DEADLINE = time.time() + 7 * 0.6  # about 7 reads of the least sized cost (0.5 s floor)
    orig_inputs(this, out)
    d.DEADLINE = time.time() + 1e6  # the reads themselves are instant here
b._inputs = short
run(p, b); b.restore(); m = b.finish(); d.DEADLINE = t0
assert 2 <= len(m["keep"]) <= 8 and m["keep"][0] == 0 and m["keep"][-1] == 49 and m["kept"] == m["keep"], m["keep"]
first = list(m["keep"])
d.JOB = "903"
p = Pipe(); b = d.Blocks(p, root3); b.install(); run(p, b); b.restore(); m = b.finish()
assert sorted(first + m["kept"]) == list(range(50)) and m["not_kept"] == [] and not m["errors"], m
# 4: out of time inside the stack: inner blocks give way, never a partial file
root4 = tmp / "blocks4"
d.JOB = "904"
p = Pipe(); b = d.Blocks(p, root4); b.install()
orig_block = b._block
def late(k, out):
    if k == 10:
        d.DEADLINE = time.time() - 1
    orig_block(k, out)
b._block = late
run(p, b); b.restore(); m = b.finish(); d.DEADLINE = t0
assert m["kept"] == list(range(10)) and len(m["skipped"]) == 40 and m["not_kept"] == list(range(10, 50)) and not m["errors"], (m["kept"], m["skipped"])
# 5: a read that raises never reaches the render
d.JOB = "905"
p = Pipe(); b = d.Blocks(p, tmp / "blocks5"); b.install()
b._hidden = lambda x: (_ for _ in ()).throw(RuntimeError("read failed"))
run(p, b); b.restore(); m = b.finish()
assert len(m["errors"]) == 1 and m["errors"][0].startswith("inputs: RuntimeError") and m["kept"] == [], m["errors"]
print("SELFTEST1306 ok:", len(first), "kept under the short clock:", first)
