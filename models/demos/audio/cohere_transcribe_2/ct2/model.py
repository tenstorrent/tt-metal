# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Model: a reference path that runs one audio chunk at a time, on one chip or on the two chips of a p300c board
(opened as a 1x2 mesh, split into two 1x1 submeshes). FastModel: the batched, traced path on one chip that the
vLLM model class (ct2/generator_vllm.py) serves.

Placement of Model on two chips (both chips do real work, weights about halved per chip):
  chip 0: subsampler, encoder blocks 0 .. split-1
  chip 1: encoder blocks split .. L-1, encoder out_norm, bridge, decoder (all layers), LM head
The activation [1, 1, Tp, d] fp32 moves from chip 0 to chip 1 once per audio chunk through the host
(ttnn.to_torch + ttnn.from_torch; about 2 MB).
Host only: audio loading, log-mel front end, chunking and joining, tokenizer, constant tables (RoPE, masks, shift
matrix), the greedy loop and its argmax over the logits read back from chip 1.
"""
import time

import torch
import ttnn

from ct2.config import ModelCfg
from ct2.frontend import FrontEnd
from ct2.weights import load_weights
from ct2.tt.consume import Consumer
from ct2.tt.ops import Chip
from ct2.tt.encoder import Subsampler, Block, block_context, FastEncoder
from ct2.tt.decoder import Decoder, FastDecoder


class Model:
    def __init__(self, model_dir, subs, split_at=None, log=print):
        t0 = time.time()
        self.cfg = cfg = ModelCfg.load(model_dir)
        sd, self.weight_report = load_weights(model_dir, cfg, verbose=False)
        cons = Consumer(sd)
        self.chips = [Chip(s, i) for i, s in enumerate(subs)]
        c0 = self.chips[0]
        c1 = self.chips[-1]
        n = cfg.enc.layers
        self.split_at = n // 2 if split_at is None else split_at
        self.sub = Subsampler(c0, cons, cfg)
        self.blocks = []
        for i in range(n):
            self.blocks.append(Block(c0 if i < self.split_at else c1, cons, cfg, i))
        self.out_norm = c1.put(cons("encoder.out_norm.weight", (cfg.enc.d,)).reshape(1, 1, 1, cfg.enc.d))
        self.dec = Decoder(c1, cons, cfg)
        self.n_weights = cons.check_all_taken()
        self.fe = FrontEnd(model_dir)
        self.load_s = time.time() - t0
        where = ("one chip: everything" if c0 is c1 else
                 f"chip 0: subsampler + blocks 0..{self.split_at - 1}; chip 1: blocks {self.split_at}..{n - 1}, "
                 f"out_norm, bridge, decoder, LM head")
        log(f"model {cfg.name}: {self.n_weights} weight tensors on the device in {self.load_s:.1f}s; {where}")

    # ---------------------------------------------------------------- encoder
    def encode(self, mel, L, taps=None):
        """mel [T, 128] host, L valid frames -> (encoder output [1,1,Tp,d] on chip 1, T_valid, Tp)."""
        x, T_valid, Tp = self.sub(mel, L)
        if taps is not None:
            taps["sub_out"] = self.chips[0].get(x)[0, 0, :T_valid]
        ctx = {}
        cur = self.chips[0]
        for i, blk in enumerate(self.blocks):
            if blk.chip is not cur:
                x = blk.chip.put(cur.get(x))  # chip 0 -> host -> chip 1
                cur = blk.chip
            if cur.index not in ctx:
                ctx[cur.index] = block_context(cur, self.cfg, T_valid, Tp)
            x = blk(x, ctx[cur.index])
            if taps is not None:
                taps[f"block_out.{i}"] = cur.get(x)[0, 0, :T_valid]
        c1 = self.chips[-1]
        if cur is not c1:
            x = c1.put(cur.get(x))
        x = c1.rmsnorm(ttnn.multiply(x, ctx[cur.index]["row_mask"]), self.out_norm, self.cfg.enc.eps)
        return x, T_valid, Tp

    # ---------------------------------------------------------------- decoder
    def generate(self, enc, T_valid, prompt, max_length=None, forced=None, on_step=None, on_token=None):
        """Greedy decoding. `forced`: teacher-forced continuation (ids after the prompt) instead of the argmax.
        `on_token(ids)`: called after every decoder step with the ids so far (streaming).
        Returns (ids incl. prompt, per-step records [(position, argmax, top1, top2 logit values)])."""
        max_length = max_length or self.cfg.max_length
        self.dec.start(enc, T_valid)
        ids = list(prompt)
        for t in prompt[:-1]:
            self.dec.step(t)
        logits = self.dec.step(prompt[-1])
        steps = []
        while len(ids) < max_length:
            top = torch.topk(logits, 2)
            nxt = int(torch.argmax(logits))
            steps.append((len(ids) - 1, nxt, float(top.values[0]), float(top.values[1]), int(top.indices[1])))
            if on_step is not None:
                on_step(len(ids) - 1, logits)
            if forced is not None:
                k = len(ids) - len(prompt)
                if k >= len(forced):
                    break
                nxt = forced[k]
            ids.append(nxt)
            if on_token is not None:
                on_token(ids)
            if nxt == self.cfg.eos_id or len(ids) >= max_length:
                break
            logits = self.dec.step(nxt)
        return ids, steps

    # ---------------------------------------------------------------- end to end
    def transcribe(self, audio, language, mode="verbatim", on_text=None):
        """audio: float32 numpy/torch [n] at 16 kHz. Returns (text, info).
        `on_text(text)`: called after every decoder step with the transcript so far (the finished chunks joined
        with the chunk being decoded, by the same rule as the final text). The decoding itself does not change."""
        wav = torch.as_tensor(audio, dtype=torch.float32)
        prompt = self.fe.prompt_ids(language, mode)
        texts, info = [], {"chunks": []}
        for ch in self.fe.split_chunks(wav):
            t0 = time.time()
            mel, L = self.fe.features(ch)
            enc, T_valid, Tp = self.encode(mel, L)
            t1 = time.time()
            part = None if on_text is None else (lambda cur, done=list(texts): on_text(self.fe.join(done + [self.fe.decode(cur)], language)))
            ids, steps = self.generate(enc, T_valid, prompt, on_token=part)
            t2 = time.time()
            texts.append(self.fe.decode(ids))
            info["chunks"].append({"samples": int(ch.shape[0]), "mel_frames": int(mel.shape[0]), "enc_frames": T_valid,
                                   "ids": ids, "encode_s": round(t1 - t0, 3), "decode_s": round(t2 - t1, 3),
                                   "new_tokens": len(ids) - len(prompt),
                                   "min_margin": min((s[2] - s[3] for s in steps), default=None)})
        return self.fe.join(texts, language), info


class FastModel:
    """Optimized single-chip traced batched FastEncoder (with in-trace bridge + cross-KV fill)
    + traced FastDecoder for high-throughput vLLM serving."""

    def __init__(self, model_dir, mesh, max_slots=96, enc_batch_size=8, tp_max=448,
                 enc_fidelity=ttnn.MathFidelity.LoFi, dec_fidelity=ttnn.MathFidelity.HiFi2,
                 kv_dtype=ttnn.bfloat8_b,
                 cross_kv_dtype=ttnn.bfloat8_b, cross_v_dtype=None, decode_k_steps=8, enc_buckets=None, log=print):
        t0 = time.time()
        self.mesh = mesh
        self.cfg = cfg = ModelCfg.load(model_dir)
        self.enc_batch_size = enc_batch_size
        self.tp_max = tp_max
        self.decode_k_steps = decode_k_steps
        sd, self.weight_report = load_weights(model_dir, cfg, verbose=False)
        cons = Consumer(sd)
        self.enc = FastEncoder(mesh, cons, cfg, B_enc=enc_batch_size, tp_max=tp_max,
                               w_dtype=ttnn.bfloat8_b, fidelity=enc_fidelity,
                               buckets=enc_buckets)
        self.dec = FastDecoder(mesh, cons, cfg, max_slots=max_slots, tp_max=tp_max,
                               w_dtype=ttnn.bfloat8_b, kv_dtype=kv_dtype,
                               cross_kv_dtype=cross_kv_dtype, cross_v_dtype=cross_v_dtype,
                               fidelity=dec_fidelity, decode_k_steps=decode_k_steps)
        self.n_weights = cons.check_all_taken()
        self.fe = FrontEnd(model_dir)
        self.load_s = time.time() - t0
        bk_str = ",".join(f"{bk.B_enc}x{bk.Tp}" for bk in self.enc.buckets)
        log(f"fast model {cfg.name}: {self.n_weights} weight tensors on device in {self.load_s:.1f}s "
            f"(buckets=[{bk_str}], B_dec={self.dec.B_dec}, K={decode_k_steps})")

    def warmup_and_capture(self, log=print):
        """Warm up BOTH encoder (+ bridge + cross-KV fill) and decoder before capturing static traces."""
        t0 = time.time()
        self.enc.warmup(self.dec)
        self.dec.warmup()
        ttnn.synchronize_device(self.mesh)
        t1 = time.time()
        self.enc.capture_trace(self.dec)
        self.dec.capture_trace()
        ttnn.synchronize_device(self.mesh)
        t2 = time.time()
        log(f"fast model warmup: compile={t1 - t0:.1f}s, traces={t2 - t1:.1f}s")

    def release_traces(self):
        self.enc.release_trace()
        self.dec.release_trace()
