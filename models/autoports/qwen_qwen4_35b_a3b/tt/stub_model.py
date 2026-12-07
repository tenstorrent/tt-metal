# SPDX-License-Identifier: Apache-2.0
"""Host-only STAND-IN for the Qwen4 TT model, so the vLLM adapter and server can be built and tested before the
real model exists.  NOTHING here is Qwen4: it is a deterministic toy language model with the same *interface and state
shape* as the real one.  The real model replaces this file's `Qwen4StubModel` (see PLUG-IN POINTS in generator_vllm.py).

What it keeps faithful, so serving bugs show up now:
  * attention "KV": a token-id cache addressed through the page table (block, offset).  The logits depend on the tokens
    read back through the page table, so a wrong page table, a wrong prefix-cache block or a wrong chunk resume changes
    the output (a cold run and a cache-hit run must agree for greedy requests).
  * recurrent (GDN) "state": a rolling hash per request that lives in vLLM state blocks (MambaSpec), read from
    `start_blocks` and written to `windows`, never in model-owned slots.  A start block whose token count does not
    match the row's `start_pos` raises, which is exactly the prefix-cache / resume bug the real model must not have.
  * on-device decode state: a resident token and position per slot advanced inside the model (steady async decode must
    not read the lagging host tokens / positions), moved by `slot_remap`.
  * a device sampler over 32 candidates with seeds keyed by the absolute position of the sampled token.
"""

import secrets

import torch

_MOD = (1 << 61) - 1
_MUL = 1000003


def _h(h, tok):
    return (h * _MUL + int(tok) + 1) % _MOD


class StubCache:
    """What `allocate_kv_cache_per_layer` returns for the stub (the real model returns ttnn K/V tensors)."""

    def __init__(self, num_blocks, block_size, num_state_groups):
        self.num_blocks, self.block_size = num_blocks, block_size
        # token id (+1; 0 = never written) per (block, offset): the stand-in for K/V.
        self.tokens = torch.zeros(num_blocks, block_size, dtype=torch.int64)
        # (group, block) -> (rolling hash, tokens covered): the stand-in for GDN state in KV blocks.
        self.state = {}
        self.num_state_groups = num_state_groups

    def zero_blocks(self, block_ids):
        ids = [int(b) for b in block_ids]
        if ids:
            self.tokens[ids] = 0
        for key in [k for k in self.state if k[1] in set(ids)]:
            del self.state[key]


class Qwen4StubModel:
    vocab_size = 248320
    _SEED_MODULUS = (1 << 31) - (1 << 20)  # explicit seeds are reduced to this before the position is added

    def __init__(self, max_batch_size, vocab_size=None):
        self.B = max_batch_size
        self.V = vocab_size or self.vocab_size
        # resident (on-device) decode inputs, per slot
        self.res_tok = torch.zeros(self.B, dtype=torch.int64)
        self.res_pos = torch.full((self.B,), -1, dtype=torch.int64)
        # resident sampling state per slot
        self.temp = torch.zeros(self.B)
        self.top_k = torch.ones(self.B, dtype=torch.int64)
        self.top_p = torch.ones(self.B)
        self.seed = [None] * self.B
        self.counters = dict(
            prefill_calls=0, decode_calls=0, host_logits_steps=0, device_token_steps=0, reloads=0, steady=0
        )

    # ---- attention + recurrent state, addressed like the real model must address them -------------------------------
    @staticmethod
    def _kv_write(cache, page_row, pos, tok):
        blk = int(page_row[pos // cache.block_size])
        if blk == 0:
            raise RuntimeError(
                f"KV write at position {pos} into the null block 0 (page table {page_row[:4].tolist()}...)"
            )
        cache.tokens[blk, pos % cache.block_size] = int(tok) + 1

    @staticmethod
    def _kv_sig(cache, page_row, n):
        """Signature of tokens [0, n) read back through the page table (the 'attention')."""
        nb = -(-n // cache.block_size)
        blocks = page_row[:nb].to(torch.int64)
        if (blocks == 0).any():
            raise RuntimeError("attention read through the null block 0 (page table too short or zero-filled)")
        toks = cache.tokens[blocks].reshape(-1)[:n]
        if (toks == 0).any():
            raise RuntimeError(f"attention reads {(toks == 0).sum().item()} KV positions never written (n={n})")
        w = torch.arange(1, n + 1, dtype=torch.int64)
        return int(((toks * w) % 2147483629).sum().item()) % _MOD

    def _logits(self, h, sig):
        g = torch.Generator().manual_seed((h ^ (sig * 7919)) % (1 << 62))
        z = torch.randn(self.V, generator=g)
        lo = 1000 if self.V > 4000 else 0
        target = lo + (h ^ sig) % min(150000, self.V - lo - 8)
        z[
            target
        ] += 4.5  # greedy is deterministic; sampled/penalised/seeded requests still vary (plugin tests need that)
        z[248040:] = float("-inf")  # no EOS / control tokens: requests end on max_tokens (or a stop string)
        return z

    # ---- PLUG-IN POINT 1: prefill ------------------------------------------------------------------------------------
    def prefill(self, cache, rows, page_table, mamba, kv_groups):
        """rows: list of (tokens[:end] (1-D int tensor), start, end, slot).  Computes tokens[start:end] at absolute
        positions, writes KV/state, returns last-token logits [len(rows), V] and the per-row final hash."""
        self.counters["prefill_calls"] += 1
        out = []
        for i, (toks, start, end, slot) in enumerate(rows):
            if start == 0:
                h = 0
            else:
                h = None
                for g, grp in enumerate(mamba):
                    sb = int(grp.start_blocks[i])
                    if sb == 0:
                        raise RuntimeError(f"row {i}: start_pos={start} but start block is 0 (no earlier state)")
                    hh, n = cache.state[(g, sb)] if (g, sb) in cache.state else (None, None)
                    if hh is None or n != start:
                        raise RuntimeError(
                            f"row {i} group {g}: start block {sb} holds {n} tokens, start_pos is {start}"
                        )
                    h = hh if h is None else h
                    if hh != h:
                        raise RuntimeError("state groups disagree")
            for pos in range(start, end):
                self._kv_write(cache, page_table[i], pos, toks[pos])
                h = _h(h, toks[pos])
            for g, grp in enumerate(mamba):
                wb = int(grp.windows[i, 0])
                if wb == 0:
                    raise RuntimeError(f"row {i}: prefill window block is the null block 0")
                cache.state[(g, wb)] = (h, end)
            sig = self._kv_sig(cache, page_table[i], end)
            out.append(self._logits(h, sig))
            self.res_tok[slot] = 0
            self.res_pos[slot] = end  # first decode reloads from the host anyway
        return torch.stack(out)

    # ---- PLUG-IN POINT 2: one decode step (traced on the real model) -------------------------------------------------
    def decode_step(self, cache, tok, pos, active, page_table, mamba):
        """tok/pos: int64 [B] inputs actually used (resident or reloaded).  Returns logits [B, V] (rows inactive: zeros)."""
        self.counters["decode_calls"] += 1
        B = tok.shape[0]
        logits = torch.zeros(B, self.V)
        for i in range(B):
            if not active[i]:
                continue
            p = int(pos[i])
            h = None
            for g, grp in enumerate(mamba):
                sb = int(grp.start_blocks[i])
                hh, n = cache.state.get((g, sb), (None, None))
                if hh is None or n != p:
                    raise RuntimeError(f"decode row {i} group {g}: start block {sb} holds {n} tokens, position is {p}")
                h = hh if h is None else h
            self._kv_write(cache, page_table[i], p, tok[i])
            h = _h(h, tok[i])
            for g, grp in enumerate(mamba):
                wb = int(grp.windows[i, 0])
                if wb == 0:
                    raise RuntimeError(f"decode row {i}: window block is the null block 0")
                cache.state[(g, wb)] = (h, p + 1)
            logits[i] = self._logits(h, self._kv_sig(cache, page_table[i], p + 1))
        return logits

    # ---- PLUG-IN POINT 3: device sampler ----------------------------------------------------------------------------
    def set_sampling(self, slots, temperature, top_k, top_p, seed):
        for s, t, k, p, sd in zip(slots, temperature, top_k, top_p, seed):
            self.temp[s], self.top_k[s], self.top_p[s] = float(t), int(k), float(p)
            self.seed[s] = None if sd is None else int(sd) % self._SEED_MODULUS

    def sample(self, logits, slots, sampled_index):
        """Draw one token per row.  `sampled_index[i]` is the absolute index of the token being drawn (seeded draws
        use seed + index, so a stream does not depend on batch composition, row moves or async timing).  Candidates:
        the top 32 only, like the device sampler (max_device_top_k)."""
        out = torch.zeros(len(slots), dtype=torch.int64)
        for r, s in enumerate(slots):
            z = logits[r]
            t, k, p = float(self.temp[s]), int(self.top_k[s]), float(self.top_p[s])
            if t == 0.0 or k == 1:
                out[r] = int(z.argmax())
                continue
            kk = 32 if (k < 1 or k > 32) else k
            vals, idx = z.topk(kk)
            pr = torch.softmax(vals / t, dim=0)
            if p < 1.0:
                keep = (pr.cumsum(0) - pr) < p
                pr = pr * keep
            gen = None
            if self.seed[s] is not None:
                gen = torch.Generator().manual_seed(int(self.seed[s]) + int(sampled_index[r]))
            else:
                gen = torch.Generator().manual_seed(secrets.randbelow(1 << 62))  # unseeded: fresh every step
            out[r] = int(idx[torch.multinomial(pr, 1, generator=gen)])
        return out
