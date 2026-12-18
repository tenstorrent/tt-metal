"""Stub TT adapter for NemoChonk-Nano: follows the vllm-tt-plugin model interface, computes nothing real.

Purpose: prove the serving path (config, tekken tokenizer, chat encoding with reasoning_effort and tools,
reasoning/tool parsers, streaming, sampling routing, API parameter tests) before the real model exists, and be
the template the real `tt/generator_vllm.py` replaces. Opens no device when run with serving/fake_ttnn on
PYTHONPATH (stub_serve.sh does that).

What it "generates" (greedy, temperature 0), per request, decided when the final prefill chunk arrives:
  - reasoning effort in {low, high, max} (read from the [MODEL_SETTINGS] block of the prompt):
        [THINK] stub reasoning [/THINK]
  - then, if the prompt has tools ([AVAILABLE_TOOLS]) and no tool result yet:
        [TOOL_CALLS]<first tool name>[ARGS]{<one string argument per required property>}
    else an echo of the last user message (so "repeat this verbatim" style checks pass), then EOS.
Distribution: the scripted token has logit STUB_GAP above 31 pseudo-random distractors (set STUB_GAP=40 for a
near-deterministic stream at temperature 1; the default 7 gives ~93% on the script so sampling tests vary).
Sampling on device is emulated on the CPU exactly as tt/generator.py + TTSampling do it (emulate_device_sample):
vLLM grammar bitmask applied to the full logits (-inf), the best BOUND (64) candidates, min_p on the candidates relative
to their max (after temperature), top-k (explicit <= 32; unset = all BOUND candidates), temperature, top-p, per-request seed + position. The device-grammar contract is
implemented like the real adapter (deferred decode and deferred final-prefill sampling). Anything else (penalties,
top_k > 32 or unset with temperature > 0, logit_bias, ...) arrives as host sampling and the stub returns logits.
Counters of host- vs device-sampled decode and prefill steps are logged every 20 steps and written to
$STUB_STATS_PATH (json) so the "share of steps sampled on the host" can be reported.
Env: NEMOCHONK_SNAPSHOT (tekken.json location), STUB_GAP, STUB_STATS_PATH, STUB_MAX_TOKENS, STUB_STEP_MS (fake
per-step latency), STUB_LEAK=1 (echo scripts try to emit [INST]/[SYSTEM_PROMPT]/<pad> mid-content), STUB_PREFIX_CACHING=1 (declare prefix caching), STUB_DEVICE_GRAMMAR=0 / STUB_DEVICE_MIN_P=0 (declare
the capability off: the previous host routing, for host-vs-device comparisons).
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

logger = logging.getLogger("nemochonk_stub")


class _Log:
    """vLLM engine processes do not configure our logger; print so lines reach the server log."""

    def info(self, msg, *a):
        print("[stub] " + (msg % a if a else msg), flush=True)


logger = _Log()

SNAPSHOT = os.environ.get(
    "NEMOCHONK_SNAPSHOT",
    "/home/ttuser/bringup-nemochonk-claude/hf/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"
    "734979ee6f2e51b194a223139ce58b00f7a6dde2",
)
# special ids from tekken.json (v15)
BOS, EOS, INST, END_INST = 1, 2, 3, 4
TOOLS_START, TOOLS_END, TOOL_RESULTS, TOOL_RESULTS_END, TOOL_CALLS = 5, 6, 7, 8, 9
ARGS, CALL_ID, THINK, END_THINK, SETTINGS, END_SETTINGS = 32, 33, 34, 35, 36, 37
VOCAB = 262144
HOST_STEPS = 0
DEV_STEPS = 0


def _load_params() -> dict:
    return json.loads((Path(SNAPSHOT) / "params.json").read_text())


def unpack_bitmask_row(words: torch.Tensor, vocab: int) -> torch.Tensor:
    """vLLM/xgrammar packing: word w bit j (LSB first) allows token 32*w + j. Returns bool [vocab]."""
    w = torch.as_tensor(words, dtype=torch.int32).to(torch.int64) & 0xFFFFFFFF
    bits = (w.unsqueeze(-1) >> torch.arange(32, dtype=torch.int64)) & 1
    return bits.reshape(-1)[:vocab].bool()


BOUND = int(os.environ.get("STUB_SAMPLER_CANDIDATES", "64"))  # tt/generator.py SAMPLER_CANDIDATES


def device_candidates(logits, temp, top_k, top_p, min_p=0.0, allowed=None, bound=None):
    """The device sampler's distribution for one row (tt/generator.py set_sampling + TTSampling): returns
    (candidate token ids, probabilities). Greedy (temp 0 / top_k 1) -> one candidate."""
    x = logits.float().clone()
    if allowed is not None:
        x = x.masked_fill(~allowed, float("-inf"))
    if temp is None or temp == 0 or (top_k is not None and int(top_k) == 1):
        return x.argmax().reshape(1), torch.ones(1)
    bound = BOUND if bound is None else bound
    k = max(1, min(int(top_k), bound)) if top_k and top_k > 0 else bound
    vals, idx = torch.topk(x, bound)  # the candidate set the sampler sees
    if min_p and min_p > 0:  # TTSampling._apply_min_p: logit - max >= T ln(min_p)
        vals = vals.masked_fill(vals - vals[0] < float(temp) * math.log(min_p), float("-inf"))
    vals, idx = vals[:k], idx[:k]
    probs = torch.softmax(vals / float(temp), -1)
    if top_p is not None and top_p < 1.0:
        csum = torch.cumsum(probs, -1)
        probs = probs * ((csum - probs) < top_p)
        probs = probs / probs.sum()
    return idx, probs


@dataclass
class _Deferred:
    kind: str
    positions: list
    slots: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    consumed: bool = False


class NemoChonkStubForCausalLM:
    """Registered as TTNemoChonkForCausalLM through TT_MODEL_CLASS_OVERRIDES."""

    model_capabilities = {
        "supports_prefix_caching": os.environ.get("STUB_PREFIX_CACHING", "0") == "1",
        "supports_chunked_prefill": True,
        "supports_async_decode": True,
        "supports_sample_on_device": True,
        "supports_device_penalties": False,
        "supports_original_prompt_lens": True,
        "supports_prefill_sampling_mask": True,
        "max_device_top_k": 32,
        "supports_device_grammar": os.environ.get("STUB_DEVICE_GRAMMAR", "1") == "1",
        "supports_device_grammar_prefill": os.environ.get("STUB_DEVICE_GRAMMAR", "1") == "1",
        "supports_device_min_p": os.environ.get("STUB_DEVICE_MIN_P", "1") == "1",
        "supports_device_min_p_unset_top_k": os.environ.get("STUB_DEVICE_MIN_P", "1") == "1",
        # real model: add "fabric_config" here (FABRIC_1D_RING) -- the stub has no fabric
    }
    decode_input_update_contract = 1
    # vLLM's registry only accepts a class with these three methods as a generative model ("does not support
    # --runner generate" otherwise); the TT plugin never calls them.
    def compute_logits(self, hidden_states, sampling_metadata=None):
        raise NotImplementedError("the TT plugin calls prefill_forward/decode_forward directly")

    def embed_input_ids(self, input_ids):
        raise NotImplementedError("the TT adapter owns the embedding")

    def forward(self, input_ids, positions):
        raise NotImplementedError("the TT plugin calls prefill_forward/decode_forward directly")

    # ------------------------------------------------------------------ class-level hooks
    @classmethod
    def get_max_tokens_all_users(cls, **kwargs) -> int:
        return int(os.environ.get("STUB_MAX_TOKENS", "1048576"))

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        """Only the full-attention blocks (8 of 40) hold a KV cache; GDP layers keep recurrent state in the model.

        Returns None here (homogeneous default spec) while the stub's num_hidden_layers in config.json counts blocks;
        see README: the real adapter either returns per-layer specs for the attention blocks only, or relies on the
        config's layers_block_type so vLLM counts 8 attention layers.
        """
        return None

    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len=None, tt_data_parallel=1,
                              optimizations=None, **kwargs):
        if tt_data_parallel != 1:
            raise ValueError("NemoChonk runs DP=1 on the whole mesh")
        return cls(hf_config, mesh_device, max_batch_size, max_seq_len)

    # ------------------------------------------------------------------ instance
    def __init__(self, hf_config, mesh_device, max_batch_size, max_seq_len, vllm_config=None):  # vllm_config kw: vLLM registry check
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.mesh_device = mesh_device
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.params = getattr(hf_config, "nemochonk_params", None) or _load_params()
        self.tok = MistralTokenizer.from_file(str(Path(SNAPSHOT) / "tekken.json")).instruct_tokenizer.tokenizer
        self.gap = float(os.environ.get("STUB_GAP", "7"))
        self.step_ms = float(os.environ.get("STUB_STEP_MS", "0"))
        self.stats_path = os.environ.get("STUB_STATS_PATH")
        # per-slot request state (slot = decode row; permuted by slot_remap)
        self.script: list[list[int] | None] = [None] * max_batch_size
        self.prompt_len = [0] * max_batch_size
        self.n_host_steps = 0
        self.n_dev_steps = 0
        self.n_prefill = 0
        self.n_prefill_host = 0
        self.n_prefill_dev = 0
        self.n_prefill_grammar = 0
        self.n_grammar = 0
        self.n_minp_watch = 0  # device-sampled draws with min_p > 0 and unbounded top-k (TTSampling bound watch)
        self.n_minp_bite = 0  # ... of which >= BOUND tokens passed min_p (the candidate bound may truncate)
        self._pending = None
        self._failed = None
        self.device_grammar_enabled = False
        self.last_sampling = None
        self.model_capabilities = dict(type(self).model_capabilities)
        logger.info("NemoChonk stub adapter up: batch=%d max_seq_len=%s vocab=%s", max_batch_size, max_seq_len,
                    self.params["vocab_size"])

    # --- KV: no storage, just shapes ----------------------------------------------------------------------------
    def allocate_kv_cache(self, shape, dtype, num_layers):
        logger.info("stub allocate_kv_cache shape=%s dtype=%s layers=%s (nothing allocated)", shape, dtype, num_layers)
        return [("stub-kv", shape, str(dtype), i) for i in range(num_layers)]

    # --- scripted generation ----------------------------------------------------------------------------------------
    def _enc(self, text):
        return self.tok.encode(text, bos=False, eos=False)

    def _build_script(self, ids: list[int]) -> list[int]:
        last_inst = max((i for i, t in enumerate(ids) if t == INST), default=-1)
        settings_text = ""
        if SETTINGS in ids and END_SETTINGS in ids:
            a, b = ids.index(SETTINGS), ids.index(END_SETTINGS)
            settings_text = self.tok.decode(ids[a + 1 : b])
        thinks = any(e in settings_text for e in ('"low"', '"high"', '"max"'))
        out: list[int] = []
        if thinks:
            out += [THINK] + self._enc("Stub reasoning step.") + [END_THINK]
        has_tools = TOOLS_START in ids
        if has_tools and TOOL_RESULTS not in ids:
            a, b = ids.index(TOOLS_START), ids.index(TOOLS_END)
            try:
                tools = json.loads(self.tok.decode(ids[a + 1 : b]))
                fn = tools[0]["function"]
                name = fn["name"]
                props = list((fn.get("parameters") or {}).get("properties", {}))
                args = {p: "stub" for p in (fn.get("parameters") or {}).get("required", props[:1])}
            except Exception:
                name, args = "stub_tool", {}
            out += [TOOL_CALLS] + self._enc(name) + [ARGS] + self._enc(json.dumps(args))
            return out + [EOS]
        # echo the last user message
        end = next((i for i in range(len(ids) - 1, -1, -1) if ids[i] == END_INST), len(ids))
        user = ids[last_inst + 1 : end] if last_inst >= 0 else ids[-16:]
        colon = self._enc(":")[-1]
        if colon in user and user.count(colon) >= 1 and "exactly" in self.tok.decode(user):
            user = user[len(user) - user[::-1].index(colon) :]  # 'repeat exactly: <sentence>' -> the sentence only
        user = user[:256]
        if os.environ.get("STUB_LEAK") == "1" and len(user) > 2:
            # grammar test: try to emit special tokens inside the content ([INST], [SYSTEM_PROMPT], <pad>); the mistral
            # grammar must forbid them, identically on the host and the device grammar paths
            user = user[:2] + [INST, 17, 11] + user[2:]
        out += user
        return out + [EOS]

    def _scripted_token(self, slot: int, k: int) -> tuple[int, bool]:
        s = self.script[slot]
        if s is None:
            return EOS, True
        return (s[k], False) if k < len(s) else (EOS, True)

    def _logits_row(self, tok: int, position: int, past_end: bool = False) -> torch.Tensor:
        g = torch.Generator().manual_seed(position * 7919 + tok)
        row = torch.randn(VOCAB, generator=g) * 0.3 - 15.0  # low background: full-vocab host sampling stays near the script
        # distractors: 31 pseudo-random ordinary ids
        d = torch.randint(1000, 60000, (31,), generator=g)
        row[d] = self.gap - 3.0
        # structural tokens (special ids, EOS after the script) are sticky so sampling noise cannot derail the
        # reasoning/tool-call framing or make a request run to max_model_len
        row[tok] = self.gap + (10.0 if (tok < 64 or past_end) else 0.0)
        return row

    def _sample_row(self, logits: torch.Tensor, temp, top_k, top_p, seed, position, min_p=0.0, allowed=None) -> int:
        idx, probs = device_candidates(logits, temp, top_k, top_p, min_p, allowed)
        if position >= 0 and temp and min_p and min_p > 0 and not (top_k and 0 < int(top_k) <= 32):
            # TTSampling bound watch: >= BOUND gathered candidates pass the cut <=> >= BOUND tokens pass overall
            x = logits.float() if allowed is None else logits.float().masked_fill(~allowed, float("-inf"))
            self.n_minp_watch += 1
            self.n_minp_bite += int(int((x - x.max() >= float(temp) * math.log(min_p)).sum()) >= BOUND)
        if idx.numel() == 1:
            return int(idx[0])
        g = torch.Generator()
        if seed is not None:
            g.manual_seed((int(seed) % (2**31 - 1)) + int(position))
        else:
            g.manual_seed(int(torch.randint(0, 2**31 - 1, ())))
        return int(idx[torch.multinomial(probs, 1, generator=g)])

    def _sample(self, rows_logits, sp, positions, bitmask=None):
        n = len(rows_logits)
        def pick(name, i, default):
            v = getattr(sp, name, None)
            return v[i] if isinstance(v, list) else default
        out = []
        for i in range(n):
            allowed = None
            if bitmask is not None and i < bitmask.shape[0]:
                allowed = unpack_bitmask_row(bitmask[i], VOCAB)
            out.append(self._sample_row(rows_logits[i], pick("temperature", i, 0.0), pick("top_k", i, 0),
                                        pick("top_p", i, 1.0), pick("seed", i, None), positions[i],
                                        pick("min_p", i, 0.0) or 0.0, allowed))
        return torch.tensor(out, dtype=torch.int32).reshape(n, 1)

    # --- device grammar contract (same shape as tt/generator_vllm.py) -----------------------------------------------
    def enable_device_grammar(self):
        self.device_grammar_enabled = True

    def _validate_deferred(self, payload, kind, sampling_params, grammar_bitmask):
        if self._failed:
            raise RuntimeError(f"stub failed during deferred sampling: {self._failed}")
        if not isinstance(payload, _Deferred) or payload.kind != kind or payload.consumed or payload is not self._pending:
            raise RuntimeError(f"stale or foreign deferred {kind} payload")
        lp = getattr(sampling_params, "enable_log_probs", None)
        if lp is not None and any(bool(x) for x in (lp if isinstance(lp, list) else [lp])):
            raise ValueError("deferred device sampling does not support logprobs")
        if grammar_bitmask is not None:
            gb = grammar_bitmask
            if not isinstance(gb, torch.Tensor) or gb.dtype != torch.int32 or gb.dim() != 2 or \
                    gb.shape[1] != (VOCAB + 31) // 32 or gb.shape[0] > 32:
                raise ValueError(f"bad grammar bitmask {getattr(gb, 'shape', None)} {getattr(gb, 'dtype', None)}")
            if not bool((gb != 0).any(dim=1).all()):
                raise ValueError("grammar bitmask has a row with no allowed token")

    def sample_deferred_decode(self, payload, sampling_params=None, *, grammar_bitmask=None):
        self._validate_deferred(payload, "decode", sampling_params, grammar_bitmask)
        payload.consumed, self._pending = True, None
        try:
            out = self._sample(payload.rows, sampling_params, payload.positions, grammar_bitmask)
            if grammar_bitmask is not None:
                self.n_grammar += 1
            self._count(device=True)
            return out
        except Exception as e:
            self._failed = repr(e)
            raise

    def sample_deferred_prefill(self, payload, sampling_params=None, *, grammar_bitmask=None):
        self._validate_deferred(payload, "prefill", sampling_params, grammar_bitmask)
        payload.consumed, self._pending = True, None
        try:
            out = self._sample(payload.rows, sampling_params, payload.positions, grammar_bitmask)
            self.n_prefill_dev += 1
            if grammar_bitmask is not None:
                self.n_prefill_grammar += 1
            return out
        except Exception as e:
            self._failed = repr(e)
            raise

    # --- plugin entry points ----------------------------------------------------------------------------------------
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table, kv_cache, enable_trace=False,
                        empty_slots=None, sampling_params=None, original_prompt_lens=None,
                        prefill_sampling_mask=None, page_tables_per_layer=None, defer_device_sampling=False,
                        **kwargs):
        if self._pending is not None:
            raise RuntimeError("a deferred forward is still awaiting its sample call")
        B = tokens.shape[0]
        slots = list(range(B)) if empty_slots is None else list(empty_slots)
        starts = [int(x) for x in start_pos]
        ends = [int(x) for x in prompt_lens]
        mask = [True] * B if prefill_sampling_mask is None else list(prefill_sampling_mask)
        origs = ends if original_prompt_lens is None else [int(x) for x in original_prompt_lens]
        self.n_prefill += 1
        rows = []
        for i in range(B):
            slot = slots[i]
            if self.step_ms:
                time.sleep(self.step_ms * (ends[i] - starts[i]) / 1000.0 / 64)
            if ends[i] >= origs[i]:  # final chunk: decide the script from the whole prompt
                ids = [int(t) for t in tokens[i, : ends[i]]]
                self.script[slot] = self._build_script(ids)
                self.prompt_len[slot] = origs[i]
            tok0, past = self._scripted_token(slot, 0) if mask[i] else (EOS, True)
            rows.append(self._logits_row(tok0, ends[i] - 1, past))
        if defer_device_sampling:
            self._pending = _Deferred("prefill", [e - 1 for e in ends], slots=slots, rows=rows)
            return self._pending
        if sampling_params is not None:
            self.n_prefill_dev += 1
            return self._sample(rows, sampling_params, [e - 1 for e in ends])
        self.n_prefill_host += 1
        return torch.stack(rows).reshape(B, 1, VOCAB)

    def decode_forward(self, tokens, start_pos, page_table, kv_cache, enable_trace=True, read_from_device=True,
                       sampling_params=None, reload_inputs=True, reload_page_table=False,
                       reload_sampling_params=True, reset_sampling_state=True, slot_remap=None,
                       page_tables_per_layer=None, prompt_tokens=None, output_tokens=None,
                       defer_device_sampling=False, **kwargs):
        if self._failed:
            raise RuntimeError(f"stub failed during deferred sampling: {self._failed}")
        if self._pending is not None:
            raise RuntimeError("a deferred forward is still awaiting its sample call")
        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract=1 requires reload_inputs, not reset_batch")
        if reset_sampling_state and not reload_inputs:
            raise ValueError("reset_sampling_state requires reload_inputs")
        if slot_remap is not None:
            r = [int(x) for x in slot_remap]
            n = len(r)
            old_s, old_p = list(self.script), list(self.prompt_len)
            for i in range(min(n, self.max_batch_size)):
                self.script[i], self.prompt_len[i] = old_s[r[i]], old_p[r[i]]
        if self.step_ms:
            time.sleep(self.step_ms / 1000.0)
        B = tokens.shape[0]
        pos = [int(x) for x in start_pos]
        rows = []
        for i in range(B):
            if pos[i] < 0:
                rows.append(torch.zeros(VOCAB))
                continue
            k = pos[i] - self.prompt_len[i] + 1
            tok_k, past = self._scripted_token(i, k)
            rows.append(self._logits_row(tok_k, pos[i], past))
        if defer_device_sampling:
            if sampling_params is not None or read_from_device:
                raise ValueError("defer_device_sampling: no sampling_params, read_from_device=False")
            self._pending = _Deferred("decode", pos, rows=rows)
            return self._pending
        if sampling_params is not None:
            out = self._sample(rows, sampling_params, pos)
        else:
            out = torch.stack(rows).reshape(B, 1, VOCAB)
        self._count(device=sampling_params is not None)
        return self.process_decode_output_host(out, is_tokens=sampling_params is not None) if read_from_device else out

    def _count(self, device):
        global HOST_STEPS, DEV_STEPS
        if device:
            self.n_dev_steps += 1
            DEV_STEPS += 1
        else:
            self.n_host_steps += 1
            HOST_STEPS += 1
        self._report(quiet=(self.n_dev_steps + self.n_host_steps) % 20 != 0)

    def _report(self, quiet=False):
        n = self.n_dev_steps + self.n_host_steps
        npf = self.n_prefill_dev + self.n_prefill_host
        rec = dict(decode_steps=n, host_sampled=self.n_host_steps, device_sampled=self.n_dev_steps,
                   host_share=self.n_host_steps / max(n, 1), device_grammar_steps=self.n_grammar,
                   prefill_calls=self.n_prefill, prefill_sampled_steps=npf, prefill_host=self.n_prefill_host,
                   prefill_device=self.n_prefill_dev, prefill_device_grammar=self.n_prefill_grammar,
                   prefill_host_share=self.n_prefill_host / max(npf, 1),
                   minp_unbounded_draws=self.n_minp_watch, minp_bound_may_bite=self.n_minp_bite)
        if not quiet:
            logger.info("stub stats %s", rec)
        if self.stats_path:
            Path(self.stats_path).write_text(json.dumps(rec))

    def read_decode_output(self, output, async_read=False):
        return output, []  # real adapter: non_blocking device-to-host copy + ttnn events

    def process_decode_output_host(self, output, is_tokens=True):
        return output

    def warmup_model_prefill(self, kv_cache=None, can_sample_on_device=None, enable_trace=False, **kwargs):
        logger.info("stub warmup_model_prefill trace=%s", enable_trace)

    def warmup_model_decode(self, kv_cache=None, max_batch_size=None, num_blocks=None, can_sample_on_device=None,
                            enable_trace=False, **kwargs):
        logger.info("stub warmup_model_decode batch=%s blocks=%s trace=%s", max_batch_size, num_blocks, enable_trace)

    def release_request(self, slot):
        self.script[slot] = None
        self._report(quiet=True)

    def note_state_slots_moved(self, moves):
        pass  # slot_remap in decode_forward already moved the (host) state

    def release_persistent_capture(self):
        self._report()
