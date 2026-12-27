"""Prefill of one chunk through the layers: the programs of frame.py in order, once per layer, as a trace.

What differs from chunk to chunk is data in DRAM, never an argument: token ids, engram rows, the chunk page (start, end, slot) and
the rotary tables. The attentions come from outside (`attention`), so that the chain also runs without them in tests."""
import time

import numpy as np, torch, ttnn

from ..decode.program import Hc
from ..weights import layout as L
from . import frame as F
from .device import dram
from .plan import plan


class Fixed:
    """what the chains of all chunk sizes share in DRAM: boundary constants, router biases, second copies of the down projections,
    constants of the engram layers"""

    def __init__(self, m, ck, W, layers=range(42), stop=None):
        self.w = lambda n: ck.raw(n).float().numpy()
        self.layers, self.stop, self.eng = list(layers), stop, [l for l in L.ENGRAM if l in layers]
        self.consts = F.constants(Hc(ck), m)
        self.down = {l: dram(m, F.shared_down(l) if l else F.dense_down(), F.PAGE) for l in self.layers if l != stop}
        moe = [l for l in self.layers if l]
        P1 = plan(moe[0], F.Mlp.NAMES, 6, W.off[moe[0]])[0] if moe else None
        self.bias = {l: dram(m, F.bias_image(P1, l, self.w), F.PAGE) for l in moe if l != stop}
        self.econ = dram(m, np.repeat(F.engram_constants(self.w, self.eng)[None], 4, 0), F.PAGE) if self.eng else None


class Chain:
    """one chunk size. attention: {"swa": a, "dsa": a}, a.names: segments of the first matmul, a.control(plan): its control block,
    a.home: where it leaves gate x values (offset in the block), a.end: end of its place, a.programs(layer) -> [(name, program, tensors)]"""

    def __init__(self, m, fixed, W, T, l1, size, attention, page):
        """l1: the shared block, `size` bytes per core. fixed.stop: the layer whose attention only leaves state behind"""
        self.m, self.W, self.T, self.att, self.layers, self.stop = m, W, T, attention, fixed.layers, fixed.stop
        self.consts, self.down, self.bias, self.econ = fixed.consts, fixed.down, fixed.bias, fixed.econ
        t0 = time.time()
        frame = lambda parked=False: F.Frame(m, T, size=size, l1=l1, parked=parked)
        kind = self.kind = lambda l: "dsa" if l in L.DSA else "swa"
        first = {k: next(l for l in self.layers if kind(l) == k) for k in {kind(l) for l in self.layers}}
        self.A, self.O, self.after_att, self.after_mlp, self.before, self.mlp, self.dense = {}, {}, {}, {}, {}, None, None
        if any(self.layers):
            l = next(l for l in self.layers if l)
            self.mlp = F.Mlp(frame(True), l, W.off[l])
        if 0 in self.layers:
            self.dense = F.Dense(frame(True), W.off[0], 50)
        for k, l in first.items():
            a = attention[k]
            f = frame()
            A = self.A[k] = F.AttnIn(f, l, W.off[l], a.control, 2)
            top = f.pp // 4096 * 4096  # above the shuffles' scratch where the shared experts' y leaves room, else below it
            tables = top - F.MIMG if top - F.MIMG >= f.top else f.top - 4 * F.PAGE - 65536 - F.MIMG
            assert a.end <= tables, hex(a.end)
            O = self.O[k] = F.Oproj(f, l, W.off[l], 5, home=a.home, tables=tables, t0=1)
            for d in ([False] if self.dense and k == "dsa" else []) + [True] * bool(self.mlp):
                h = (self.mlp if d else self.dense).m1.home
                loads = [(F.IMG, F.MIMG)] + ([(self.mlp.bias, F.PAGE)] if d else [])
                self.after_att[k, d] = F.Edge(f, O.out_at, O.end, h, 10 if d else 20, loads, fuse=T in F.FUSE and d)
        self.eng = F.Engram(frame(), 1, W.off[1], 11) if 1 in self.layers else None
        if self.eng is None and set(self.layers) & set(L.ENGRAM):
            l = min(set(self.layers) & set(L.ENGRAM))
            self.eng = F.Engram(frame(), l, W.off[l], 11)
        loads_of = lambda k: [(self.A[k].BASE, F.PAGE), (self.A[k].tables, F.MIMG), (self.O[k].m.base, F.MIMG)]
        for k in first:
            h, loads = self.A[k].home, loads_of(k)
            for n, s in (("moe", self.mlp), ("dense", self.dense)):
                if s:
                    self.after_mlp[n, k] = F.Edge(frame(), s.out_at, s.end, h, 60, loads, fuse=T in F.FUSE and n == "moe")
            if self.eng:
                self.before["engram", k] = F.Edge(frame(), None, self.eng.end, h, 60, loads)
        for n, s in (("moe", self.mlp), ("dense", self.dense)):
            if s:
                self.after_mlp[n, None] = F.Edge(frame(), s.out_at, s.end, None, 60)
        f = frame()
        self.start_edge = F.Edge(f, None, 0x96000, self.A[kind(self.layers[0])].home, 2, loads_of(kind(self.layers[0])))
        self.start = F.Start(f, self.start_edge, W.embedding(), 1)
        self.park = F.Park(f) if frame(True).parked else None
        el = fixed.eng
        self.vec = {l: dram(m, np.zeros((4, -(-T * 384 * 2 // F.PAGE) + -(-T // 512), F.PAGE), np.uint8), F.PAGE) for l in el}
        self.page = page  # DRAM, one page: start, end, slot, ring; the attentions read it
        self.progs, self.tids, self.late = self._list(kind, el), [], []
        # the second trace begins with the first program that reads the rows of the chain's second engram layer: until then the host may
        # still be preparing them and those of the layers behind it
        self.cut = next(i for i, (_, _, _, io) in enumerate(self.progs) if any(t is self.vec[el[1]] for t in io)) if len(el) > 1 else 0
        print(f"prefill chain T {T}: {len(self.progs)} programs for {len(self.layers)} layers described in {time.time() - t0:.1f} s", flush=True)

    def _into(self, l):
        """what the shuffle in front of layer l's attention brings along"""
        A, O, offs = self.A[self.kind(l)], self.O[self.kind(l)], self.W.off[l]
        return [*A.images(l, offs), (*O.tables(l, offs), O.m.base)]

    def _list(self, kind, el):
        W, ls = self.W, self.layers
        # a chain that does not begin at layer 0 (tests) finds the residual in L1, and zeros in the parts and post weights
        first = ls[0]
        out = [(first, *p) for p in self.start.programs()] if first == 0 else []
        out += [(first, *p) for p in self.start_edge.programs(self.consts, 2 * first - 1 if first else F.START, self._into(first))]
        for l, nxt in zip(ls, [*ls[1:], None]):
            k, o = kind(l), []
            o += self.A[k].programs(W.buf[l]) + (self.att[k].programs(l) if l != self.stop else self.att[k].programs(l, state_only=True))
            if l != self.stop:
                o += self.O[k].programs(W.buf[l])
                s = self.mlp if l else self.dense
                o += self.after_att[k, bool(l)].programs(self.consts, 2 * l, s.images(self.bias[l], l, W.off[l]) if l else s.images(), park=None if l else self.park)  # the MLP with experts parks itself
                o += s.programs(W.buf[l], self.down[l], W.off[l]["expert_base"], l, W.off[l], park=self.park) if l else s.programs(W.buf[0], self.down[0])
                n, back = "moe" if l else "dense", None if l else self.park
                if nxt is None:
                    o += self.after_mlp[n, None].programs(self.consts, 2 * l + 1, unpark=back)
                elif nxt in el:
                    e = self.before["engram", kind(nxt)]
                    o += self.after_mlp[n, None].programs(self.consts, 2 * l + 1, unpark=back)
                    o += self.eng.programs(W.buf[nxt], self.vec[nxt], self.econ, el.index(nxt), e.d["B_PART"], nxt, W.off[nxt])
                    o += e.programs(self.consts, F.START + 1 + L.ENGRAM.index(nxt), self._into(nxt))
                else:
                    o += self.after_mlp[n, kind(nxt)].programs(self.consts, 2 * l + 1, self._into(nxt), unpark=back)
            out += [(l, *p) for p in o]
        return out

    # ---- a chunk
    def put(self, t, a):
        """a: [4, bytes] -> the DRAM tensor t"""
        x = np.ascontiguousarray(a).reshape(-1).view(np.int32).reshape(4, 1, -1, F.PAGE // 4)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.from_numpy(x), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0)), t)

    def inputs(self, tokens, start, end, slot, tables, late=False):
        """tokens: ids of positions start - 2 .. end - 1; tables: the engram tables on the host. late: go() sends the rows of all engram
        layers but the first, when the first part of the trace is under way"""
        n = end - start
        assert start % 256 == 0 and 0 < n <= self.T and len(tokens) == n + 2
        ids = np.full(self.T, 120002, np.int32)
        ids[:n] = tokens[2:]
        self.start.tokens(ids)
        page = np.zeros((4, F.PAGE // 4), np.uint32)
        page[:, :4] = start, end, slot, slot  # the last: the ring's index within a layer
        self.put(self.page, page)
        if self.vec:
            rows = tables.tiles(np.r_[tokens[:2], ids].astype(np.int32))
            masks = F.engram_masks(ids)
            send = [lambda l=l, t=t: self.put(t, F.engram_input(rows[L.ENGRAM.index(l)], masks)) for l, t in self.vec.items()]
            n = 1 if late and len(self.tids) > 1 else len(send)
            for f in send[:n]:
                f()
            self.late = send[n:]
        for k in self.A:
            self.att[k].inputs(start, end)

    def run(self, each=None, before=None, part=slice(None)):
        """untraced; each(layer, name): called behind every program, before(layer, name): in front of it"""
        for l, name, p, io in self.progs[part]:
            if before:
                before(l, name)
            ttnn.generic_op(io, p)
            if each:
                ttnn.synchronize_device(self.m)
                each(l, name)

    def trace(self):
        self.tids = []
        for part in [slice(0, self.cut), slice(self.cut, None)] if self.cut else [slice(None)]:
            t = ttnn.begin_trace_capture(self.m, cq_id=0)
            self.run(part=part)
            ttnn.end_trace_capture(self.m, t, cq_id=0)
            self.tids.append(t)

    def go(self):
        ttnn.execute_trace(self.m, self.tids[0], cq_id=0, blocking=False)
        for f in self.late:  # wait on the command queue behind the first part, in front of the second
            f()
        self.late = []
        for t in self.tids[1:]:
            ttnn.execute_trace(self.m, t, cq_id=0, blocking=False)
