"""Speculative decoding for one running user behind a backend that is asked for one token per step (SPECULATIVE.md, "Serving: vLLM is not told").

start() sets position and history, every step() hands out a ticket for the next token, token(ticket) gives it, also after stop() and a later start(): a step that was
submitted before a request ended is read when the next one may be running. In between rounds run on the device: a verify
pass and the drafter, which prepares the next round itself; two under way at most. Each round publishes one line (tt/kernels/s.hpp L_ACC): the two tokens
before the anchor, the anchor, the drafts, how many rows of its pass were right, the anchor's position.

The device behind it (`dev`): tt/spec/program.py Verify, or the stand-in of tests/test_spec_loop.py. It has
  block(last3, pos, slot, sampling, drafts=, limit=)   the next round starts from the host's token at pos
  round() -> feed                                      submits one round
  raise_limit(limit)                                   rows below this position may be written from the next submitted round on
  line(feed, timeout_s) -> 16 ids                      the published line; timeout_s 0: None if it is not there yet"""
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY

DRAFTS, NONE, BLOCK, AHEAD = 4, 0x1FFFF, 256, 2


class Run:
    """from one start() to its stop()"""

    def __init__(self, dev, k, last3, pos, slot, sampling, blocks):
        self.dev, self.k, self.slot, self.on = dev, k, slot, True
        self.v = self.anchor = pos  # v: the position that the plugin's next step consumes
        self.limit = BLOCK * blocks
        self.tok, self.drafted, self.way, self.first = {}, [], [], True  # first: the round behind block() has one row
        self.rounds = self.given = 0  # for the statistics: rounds read, tokens they brought
        dev.block([int(t) for t in last3], pos, slot, sampling, drafts=k, limit=self.limit)
        self.submit()

    def step(self):
        self.v += 1
        while self.way and self.read(0.0):
            pass
        self.submit()
        return self.v

    def finish(self):
        """no more steps. What was handed out must come: rounds until that is certain, each brings one token at least"""
        while self.v > self.anchor + len(self.way):
            if self.way:
                self.read(10.0)
            else:
                self.submit(1)
        self.on = False

    def token(self, n, timeout_s):
        while n > self.anchor:
            if not self.way:
                self.submit()
            self.read(timeout_s)
            if self.on:
                self.submit()
        for q in [q for q in self.tok if q < n]:
            del self.tok[q]
        return self.tok[n]

    def submit(self, most=AHEAD):
        """rules: SPECULATIVE.md. The anchor of the round submitted next is `top` at most: each one under way moves it by drafts + 1 at most"""
        while len(self.way) < most:
            top = self.anchor + (self.k + 1) * len(self.way)
            pages = top < self.limit  # the device drops drafts beyond, but a round needs its anchor
            keys = top + self.k <= 4 * (self.v // 4) + 15  # raw keys of the group that an ordinary step at v would go on in
            if not (pages and keys):
                if not self.way and self.v > self.anchor:
                    raise RuntimeError(f"no round may run: v {self.v}, anchor {self.anchor}, limit {self.limit}")
                return
            self.way.append(self.dev.round())

    def read(self, timeout_s):
        t = self.dev.line(self.way[0], timeout_s)
        if t is None:
            return False
        self.way.pop(0)
        acc, pos = int(t[8]), int(t[9])
        p = self.anchor + acc + 1
        if acc > (0 if self.first else len(self.drafted)) or p & 0xFFFF != pos or (acc and int(t[1]) != self.drafted[acc - 1]):
            raise RuntimeError(f"line of a round does not follow the one before: anchor {self.anchor}, drafts {self.drafted}, line {[int(x) for x in t[:10]]}")
        for i in range(acc):
            self.tok[self.anchor + 1 + i] = self.drafted[i]
        self.tok[p] = int(t[2])
        self.rounds, self.given = self.rounds + 1, self.given + acc + 1
        self.anchor, self.drafted, self.first = p, [int(x) for x in t[3 : 3 + self.k] if x != NONE], False
        return True


class Stream:
    def __init__(self, dev, drafts=DRAFTS):
        self.dev, self.k, self.run, self.rounds, self.given = dev, drafts, None, 0, 0

    def start(self, last3, pos, slot, sampling=GREEDY, blocks=1):
        """the ordinary step's reload: last3[2] is consumed at pos. blocks: how many of the slot's page table are valid"""
        self.stop()
        self.run = Run(self.dev, self.k, last3, pos, slot, sampling, blocks)

    def stop(self):
        """drops what has not been handed out. What is under way still runs and writes only behind the last token handed out; the next program
        waits for it (Arena.load) and starts from a reload"""
        r, self.run = self.run, None
        if r:
            r.finish()
            self.rounds, self.given = self.rounds + r.rounds, self.given + r.given

    def blocks(self, slot, n):
        """the slot's page table has n valid entries now"""
        r = self.run
        if r and r.slot == slot and BLOCK * n != r.limit:
            r.limit = BLOCK * n
            self.dev.raise_limit(r.limit)

    def step(self):
        """one token more is wanted: -> its ticket"""
        return self.run, self.run.step()

    def token(self, ticket, timeout_s=10.0):
        """tickets of a run are asked for in order"""
        return ticket[0].token(ticket[1], timeout_s)
