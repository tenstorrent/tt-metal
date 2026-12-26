"""Speculative decoding for one running user behind a backend that is asked for one token per step (SPECULATIVE.md, "Serving: vLLM is not told").

start() sets position and history, every step() hands out the number of the next token, token(n) gives it. In between rounds run on the device: a verify
pass and the drafter, which prepares the next round itself; two under way at most. Each round publishes one line (tt/kernels/s.hpp L_ACC): the two tokens
before the anchor, the anchor, the drafts, how many rows of its pass were right, the anchor's position.

The device behind it (`dev`): tt/spec/program.py Verify, or the stand-in of tests/test_spec_loop.py. It has
  block(last3, pos, slot, sampling, drafts=, limit=)   the next round starts from the host's token at pos
  round() -> feed                                      submits one round
  raise_limit(limit)                                   rows below this position may be written from the next submitted round on
  line(feed, timeout_s) -> 16 ids                      the published line; timeout_s 0: None if it is not there yet"""
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY

DRAFTS, NONE, BLOCK, AHEAD = 4, 0x1FFFF, 256, 2


class Stream:
    def __init__(self, dev, drafts=DRAFTS):
        self.dev, self.k, self.on = dev, drafts, False
        self.rounds = self.given = 0  # for the statistics: rounds read, tokens they brought

    def start(self, last3, pos, slot, sampling=GREEDY, blocks=1):
        """the ordinary step's reload: last3[2] is consumed at pos. blocks: how many of the slot's page table are valid"""
        assert not self.on
        self.on, self.v, self.anchor, self.limit = True, pos, pos, BLOCK * blocks
        self.tok, self.drafted, self.way = {pos: int(last3[2])}, [], []
        self.dev.block([int(t) for t in last3], pos, slot, sampling, drafts=self.k, limit=self.limit)
        self.first = True  # the round behind block() has one row
        self._submit()

    def stop(self):
        """drops what has not been given out. What is under way still runs and writes only at positions from the last given one on; the next
        program waits for it (Arena.load) and starts from a reload at self.v"""
        self.on, self.way, self.tok = False, [], {}

    def blocks(self, n):
        """the slot's page table has grown"""
        if self.on and BLOCK * n != self.limit:
            assert BLOCK * n > self.limit, "a page table that shrinks belongs to another request"
            self.limit = BLOCK * n
            self.dev.raise_limit(self.limit)

    def step(self):
        """one token more is wanted: -> the position it will have"""
        self.v += 1
        self._harvest()
        self._submit()
        return self.v

    def token(self, n, timeout_s=10.0):
        """the token of position n; every number is asked for once, in order"""
        while n > self.anchor:
            if not self.way:
                self._submit(needed=True)
            self._read(timeout_s)
            self._submit()
        for q in [q for q in self.tok if q < n]:
            del self.tok[q]
        return self.tok[n]

    # ---- rounds
    def _span(self):
        """the highest position that the round submitted next can write: every round under way moves the anchor by drafts + 1 at most"""
        return self.anchor + (self.k + 1) * len(self.way) + self.k

    def _submit(self, needed=False):
        """rules: SPECULATIVE.md. needed: a token is waited for and nothing is under way"""
        while self.on and len(self.way) < AHEAD:
            top = self._span()
            pages = top - self.k < self.limit  # the anchor itself; the device drops drafts beyond
            keys = top <= 4 * (self.v // 4) + 15  # raw keys of the group that an ordinary step at v would go on in
            if not (pages and keys):
                if needed:
                    raise RuntimeError(f"no round may run: v {self.v}, anchor {self.anchor}, limit {self.limit}")
                return
            self.way.append(self.dev.round())
            needed = False

    def _harvest(self):
        while self.way and self._read(0.0):
            pass

    def _read(self, timeout_s):
        t = self.dev.line(self.way[0], timeout_s)
        if t is None:
            return False
        self.way.pop(0)
        acc, pos = int(t[8]), int(t[9])
        rows = 0 if self.first else len(self.drafted)
        p = self.anchor + acc + 1
        if acc > rows or p & 0xFFFF != pos or (acc and int(t[1]) != self.drafted[acc - 1]):
            raise RuntimeError(f"line of a round does not follow the one before: anchor {self.anchor}, drafts {self.drafted}, line {[int(x) for x in t[:10]]}")
        for i in range(acc):
            self.tok[self.anchor + 1 + i] = self.drafted[i]
        self.tok[p] = int(t[2])
        self.rounds, self.given = self.rounds + 1, self.given + acc + 1
        self.anchor, self.drafted, self.first = p, [int(x) for x in t[3 : 3 + self.k] if x != NONE], False
        return True
