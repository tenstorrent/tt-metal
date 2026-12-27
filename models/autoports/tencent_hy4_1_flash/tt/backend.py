# SPDX-License-Identifier: Apache-2.0
"""The device model behind tt/generator_vllm.py. Interface: backend_api.py, rules: serve/CONTRACT.md."""
import collections
import os
import subprocess
import sys
import threading
import time

import numpy as np

import ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, Backend, BackendPlan
from models.autoports.tencent_hy4_1_flash.tt.decode import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.decode.snapshots import Snapshots
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

NONE = 0x1FFFF  # token of a row that is not in use


class OneUser:
    """The one-user decode step as a trace, fed by its own tokens through the host's engram loop.

    Feeds (engram.py): number f answers the token consumed by one step. A steady step takes the feed the step before it
    published; force() is a feed of its own, so the one published by the step before it goes unused."""

    def __init__(self, m, weights, tables, layers=range(42), slots=1, bail=0, start=True, pool_blocks=0, arena=None):
        self.m, self.layers = m, list(layers)
        self.d = D.Decode(m, weights.ck, D.half_layers(self.layers, start=start, head=True), weights=weights, rings=slots, bail=bail, arena=arena, **({"pool_blocks": pool_blocks} if pool_blocks else {}))
        self.d.upload()
        self.feed, self.forced, self.trace, self.loop = 0, 0, None, None  # feed: the last number given out
        if tables is None:  # tests of steps without engram layers
            return
        a = m.worker_core_from_logical_core(ttnn.CoreCoord(*self.d.r.root))  # one core: see dec.hpp, evw_at
        base = self.d.l1.buffer_address() + M.EVR
        self.loop = E.TokenLoop(tables, list(m.get_device_ids()), [(a.x, a.y, a.x, a.y, base + i * M.EVS) for i in range(4)], max_bucket=16)
        self.d.host_page = self.loop.host_addr(0)
        if arena:
            arena.settle = self.settle

    def settle(self, timeout_s=10.0):
        """with no step under way: until the host has answered the last feed given out, i.e. has written rows into L1 for the last time"""
        left, at = timeout_s, time.monotonic()
        while True:
            now = time.monotonic()  # the clock before the look: this thread may lose its CPU in between. A stand of the process counts as 0.1 s at most
            left, at = left - min(now - at, 0.1), now
            if self.loop.served >= self.feed:
                return
            if self.loop.failed or left < 0:
                raise RuntimeError(f"engram loop: feed {self.feed} not answered{' (loop failed)' if self.loop.failed else f' in {timeout_s} s'}, the last one was {self.loop.served}")
            time.sleep(2e-5)

    def force(self, last3, pos, slot=0, sampling=GREEDY):
        """the next step consumes last3[2] at pos"""
        if self.d.arena:
            self.d.arena.load("one")  # and waits: the host's rows must not come before the image that clears their flags
        self.feed += 1
        self.forced += 1
        if self.forced % 8 == 0:  # the host's loop holds a limited number of reloads
            ttnn.synchronize_device(self.m)
        if self.loop:
            self.loop.reload(self.feed, [[int(t) for t in last3]], [1])
        self.d.reload(int(last3[2]), pos, self.feed, slot, sampling.temperature, sampling.seed)

    def step(self, blocking=False):
        """submits one step; returns the feed number under which its token appears"""
        if self.trace is None:
            self.d.run()
        else:
            ttnn.execute_trace(self.m, self.trace, cq_id=0, blocking=blocking)
        self.feed += 1
        return self.feed

    def capture(self):
        """after one untraced step: the capture runs nothing"""
        t = ttnn.begin_trace_capture(self.m, cq_id=0)
        self.d.run()
        ttnn.end_trace_capture(self.m, t, cq_id=0)
        self.trace = t

    def token(self, feed, timeout_s=10.0):
        return int(self.loop.tokens(feed, timeout_s)[0])

    def close(self):
        if self.trace is not None:
            ttnn.release_trace(self.m, self.trace)
        if self.loop:
            self.loop.close()


class DeviceBackend(Backend):
    """tt/generator_vllm.py's device. Rows of a batch larger than the programs at hand run one after the other, and a prompt
    without a prefill program is read token by token: slow, same results."""

    @classmethod
    def plan(cls, text_config, num_chips, max_len, slots):
        buckets = tuple(b for b in (1, 16) if b < slots) + (slots,)
        return BackendPlan(slots=slots, kv_block=256, pool_tokens=max(max_len, int(os.environ.get("HY41_POOL_TOKENS", 3 << 19))), max_len=max_len, prefill_chunk=2048, decode_buckets=buckets, ring=1024, snapshots=int(os.environ.get("HY41_SNAPSHOTS", 48)))

    def __init__(self, mesh, model_path, text_config, plan):
        self.m, self.plan_, self.layers = mesh, plan, range(42)
        self.drafts, self.spec_users = int(os.environ.get("HY41_SPEC", 0)), int(os.environ.get("HY41_SPEC_USERS", 1))
        if self.drafts not in range(4) or self.spec_users not in (1, 2):  # 4 drafts: a second batch of rows, which only tests/test_dfly.py has run. Users 2: two running users, too, by rounds in turns
            raise ValueError(f"HY41_SPEC={self.drafts}: 0 to 3; HY41_SPEC_USERS={self.spec_users}: 1 or 2")
        self.ck = Checkpoint(model_path)
        self.weights = Weights(mesh, self.ck)
        self.tables = E.Tables()
        self.counts, self.rows, self.u = {}, None, None
        self.behind = None  # event behind the last prefill call that returned nothing
        self.last_ops, self.reported, self.reporting = collections.deque(maxlen=48), False, threading.Lock()  # for the report of a stop
        self.bail = int(os.environ.get("HY41_BAIL", 0))  # tests: cycles after which a wait inside a decode program gives up and says so

    def _count(self, k, n=1):
        self.counts[k] = self.counts.get(k, 0) + n

    def allocate(self, num_blocks):
        self.arena = Arena(self.m, M.PM_TOP + 4 * M.PM_GEN)
        self.u = OneUser(self.m, self.weights, self.tables, self.layers, slots=self.plan_.slots, bail=self.bail, pool_blocks=num_blocks, arena=self.arena)
        self.snaps = Snapshots(self.u.d, self.plan_.snapshots)
        self.sixteen = self.pre = None
        if os.environ.get("HY41_SIXTEEN", "1") == "1":
            from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers

            self.sixteen = SixteenUsers(self.u, bail=self.bail)
        self.spec = None
        if self.drafts:  # drafts per round: one running user's tokens come from tt/spec (SPECULATIVE.md)
            from models.autoports.tencent_hy4_1_flash.tt.spec.loop import Stream
            from models.autoports.tencent_hy4_1_flash.tt.spec.program import Verify

            self.verify = Verify(self.u, bail=self.bail, drafter=True)
            log = lambda feed, anchor, way: self.last_ops.append(("round", feed, "behind anchor", anchor, "with", way, "under way"))
            self.spec = Stream(self.verify, self.plan_.slots, self.plan_.max_len // self.plan_.kv_block + 1, drafts=self.drafts, log=log, users=self.spec_users, before=lambda: [" ".join(map(str, op)) for op in list(self.last_ops)[-6:]])
        sizes = os.environ.get("HY41_PREFILL", "128,512,2048")  # chunk sizes; empty: prompts through decode
        if sizes:
            from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill

            self.pre = Prefill(self.m, self.ck, self.weights, self.tables, self.u.d, self.arena, sizes=tuple(int(v) for v in sizes.split(",")))

    def warmup(self, trace):
        if trace:  # decode's captures run nothing; the prefill's runs each chunk size once, in slot 0
            self.u.capture()
            if self.sixteen:
                self.sixteen.capture()
            if self.spec:
                self.verify.capture_round()
            if self.pre:
                self.pre.capture()
            return
        self.u.force([PAD_ID, PAD_ID, PAD_ID], 0)
        self.u.step()
        if self.sixteen:
            self.sixteen.force([[PAD_ID] * 3] * 16, [-1] * 16, [0] * 16, [GREEDY] * 16)
            self.sixteen.step()
        if self.spec:
            self.verify.block([PAD_ID] * 3, 0, 0, drafts=self.spec.k, limit=self.plan_.kv_block)
            self.verify.round()
        self.snaps.save(0, 0)
        self.snaps.load(0, 0)
        ttnn.synchronize_device(self.m)

    def write_pages(self, slot, first_col, blocks):
        self.u.d.write_table(slot, first_col, np.asarray(blocks))
        if self.spec:
            self.spec.pages(slot, first_col, blocks)

    def prefill(self, slot, tokens, start, end, want, sampling):
        """tokens: ids of positions start - 2 .. end - 1. The prompt's last token goes through decode, which gives the first new one"""
        if self.spec:
            self.spec.stop()
            (self.spec.reading.add if want == "none" else self.spec.reading.discard)(slot)
        t, at, last, chunks = np.asarray(tokens), start, end if want == "none" else end - 1, 0
        while at < end:
            if self.pre and at < last and at % self.plan_.kv_block == 0:  # the only places where a chunk may start
                n = self.pre.take(last - at, at)
                self.last_ops.append(("chunk", slot, at, n))
                self.pre.chunk(slot, t[at - start : at - start + n + 2], at, n)
                chunks += 1
                self._count("prefill_tokens", n)
            else:
                n = 1
                self.u.force(t[at - start : at - start + 3], at, slot, sampling if at == end - 1 and want == "token" else GREEDY)
                feed = self.u.step()
                self.last_ops.append(("prompt token", slot, at, feed))
                self._count("prefill_tokens_by_decode", at < last)
            at += n
        self.rows = None
        if want == "token":
            return self._wait(lambda: self.u.token(feed, 10.0 + 2.0 * chunks))  # the chunks are only queued so far
        if want == "logits":
            return self.u.d.read_logits()
        # a prompt's next call lays out its engram rows while this chunk runs: wait for the call before only. All writes and programs
        # go through one queue in order, and Arena.load waits by itself where the boards have to be idle
        before, self.behind = self.behind, ttnn.record_event(self.m, 0)
        if before is not None:
            ttnn.event_synchronize(before)

    def decode(self, step):
        r, one = step.reload, step.bucket == 1
        self._count(f"decode_steps_{step.bucket}_{step.want}")
        ticket = self._wait(lambda: self.spec.decode(step)) if self.spec else None  # None: the ordinary way, and rounds that ran have been stopped
        if ticket:
            self.rows = None  # no ordinary step can go on from here without a reload
            return dict(ticket=ticket, out=np.zeros(step.bucket, np.int32), want=step.want)
        if r is not None:
            self.rows = [None if r.position[i] < 0 else dict(slot=int(r.slot_index[i]), pos=int(r.position[i]), last3=[int(x) for x in r.last3[i]], sampling=r.sampling[i]) for i in range(step.bucket)]
        elif self.rows is None or len(self.rows) != step.bucket:
            raise RuntimeError("the first step after a prefill or a change of bucket needs a reload")
        if not one and self.sixteen:
            if r is not None:
                rows = [w or dict(slot=0, pos=-1, last3=[PAD_ID] * 3, sampling=GREEDY) for w in self.rows]
                self.sixteen.force(*([w[k] for w in rows] for k in ("last3", "pos", "slot", "sampling")))
            feed = self.sixteen.step()
            self.last_ops.append(("16 users", step.want, feed, None if r is None else [(w["slot"], w["pos"]) for w in self.rows if w]))
            return dict(out=self.sixteen.read_logits() if step.want == "logits" else None, feed16=feed, want=step.want)
        out = np.zeros(step.bucket, np.int32) if step.want == "token" else np.zeros((step.bucket, self.plan_.vocab), np.float32)
        feeds = [None] * step.bucket
        for i, w in enumerate(self.rows):
            if w is None:
                continue
            if r is not None or not one:
                if r is None:
                    w["last3"], w["pos"] = w["last3"][1:] + [self.u.token(w["feed"])], w["pos"] + 1
                self.u.force(w["last3"], w["pos"], w["slot"], w["sampling"])
            feeds[i] = w["feed"] = self.u.step()
            self.last_ops.append(("one user", step.want, w["feed"], None if r is None else (w["slot"], w["pos"])))
            if step.want == "logits":
                out[i] = self.u.d.read_logits()
        return dict(out=out, feeds=feeds, want=step.want)

    def read_begin(self, handle):
        return handle, []

    def _wait(self, tokens):
        """tokens(), and if the device does not answer: where it stands, before the process ends and the chips lose their state"""
        try:
            return tokens()
        except TimeoutError as e:
            if self.reporting.acquire(timeout=self.REPORT_S):  # the other thread runs into its limit at about the same time: it must not end the process before the report is written
                try:
                    self._report(e)
                finally:
                    self.reporting.release()
            raise

    REPORT_S = 300.0  # longer than the parts of _report together: 60 + 150 + 60 s

    def _report(self, e):
        if not self.reported:
            self.reported = True
            print(f"STOPPED: {e}\nSTOPPED: arena holds {self.arena.now}; the last operations, oldest first:", file=sys.stderr)
            for op in list(self.last_ops):
                print("STOPPED:  ", *op, file=sys.stderr)
            sys.stderr.flush()
            to = os.environ.get("HY41_TRIAGE", "")  # a file: also tools/triage of tt-metal, about a minute
            if to:
                root = os.environ["TT_METAL_HOME"]
                env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
                words = [sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools/l1dump.py"), str(self.arena.l1.buffer_address())]
                with open(to, "w") as f:  # the programs' own words, the callstacks, the words again: does anything still move?
                    subprocess.run(["timeout", "60", *words, to + ".1.npz"], stdout=f, stderr=subprocess.STDOUT, env=env)
                    rc = subprocess.run(["timeout", "150", sys.executable, "tools/triage/triage.py"], cwd=root, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
                    subprocess.run(["timeout", "60", *words, to + ".2.npz"], stdout=f, stderr=subprocess.STDOUT, env=env)
                print(f"STOPPED: triage rc {rc} in {to}", file=sys.stderr, flush=True)

    def read_end(self, h):
        if h["want"] == "token":
            if "ticket" in h:
                t = self._wait(lambda: self.spec.token(h["ticket"]))
                h["out"][: np.size(t)] = t
                return h["out"]
            if "feed16" in h:
                return self._wait(lambda: self.sixteen.tokens(h["feed16"])).astype(np.int32)
            for i, f in enumerate(h["feeds"]):
                if f is not None:
                    h["out"][i] = self._wait(lambda: self.u.token(f))
        return h["out"]

    def snapshot_save(self, slot, pos, snap):
        self.snaps.save(slot, snap)

    def snapshot_load(self, snap, slot, pos):
        if self.spec:
            self.spec.stop()
        self.snaps.load(snap, slot)

    def release(self, slot):
        if self.spec:
            self.spec.release(slot)

    def stats(self):
        return dict(self.counts, **(self.spec.counts() if self.spec else {}))

    def close(self):
        if self.u:
            if self.spec:
                self.verify.close()
            if self.sixteen:
                self.sixteen.close()
            self.u.close()
