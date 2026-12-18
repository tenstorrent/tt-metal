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
Sampling on device is emulated on the CPU (top-k <= 32, top-p, temperature, per-request seed + position); anything
else (penalties, top_k > 32 or unset with temperature > 0, min_p ...) arrives as host sampling and the stub returns
logits. Counters of host-sampled vs device-sampled decode steps are logged every 20 steps and written to
$STUB_STATS_PATH (json) so the "share of decode steps sampled on the host" can be reported.
Env: NEMOCHONK_SNAPSHOT (tekken.json location), STUB_GAP, STUB_STATS_PATH, STUB_MAX_TOKENS, STUB_STEP_MS (fake
per-step latency), STUB_PREFIX_CACHING=1 (declare prefix caching).
"""
from __future__ import annotations

import json
import logging
import os
import time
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
        out += user[:256]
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

    def _sample_row(self, logits: torch.Tensor, temp, top_k, top_p, seed, position) -> int:
        if temp is None or temp == 0:
            return int(logits.argmax())
        k = max(1, min(int(top_k), 32)) if top_k and top_k > 0 else 32
        vals, idx = torch.topk(logits.float() / float(temp), k)
        probs = torch.softmax(vals, -1)
        if top_p is not None and top_p < 1.0:
            csum = torch.cumsum(probs, -1)
            probs = probs * ((csum - probs) < top_p)
            probs = probs / probs.sum()
        g = torch.Generator()
        if seed is not None:
            g.manual_seed((int(seed) % (2**31 - 1)) + int(position))
        else:
            g.manual_seed(int(torch.randint(0, 2**31 - 1, ())))
        return int(idx[torch.multinomial(probs, 1, generator=g)])

    def _sample(self, rows_logits, sp, positions):
        n = len(rows_logits)
        def pick(name, i, default):
            v = getattr(sp, name)
            return v[i] if isinstance(v, list) else default
        out = [self._sample_row(rows_logits[i], pick("temperature", i, 0.0), pick("top_k", i, 0),
                                pick("top_p", i, 1.0), pick("seed", i, None), positions[i]) for i in range(n)]
        return torch.tensor(out, dtype=torch.int32).reshape(n, 1)

    # --- plugin entry points ----------------------------------------------------------------------------------------
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table, kv_cache, enable_trace=False,
                        empty_slots=None, sampling_params=None, original_prompt_lens=None,
                        prefill_sampling_mask=None, page_tables_per_layer=None, **kwargs):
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
        if sampling_params is not None:
            return self._sample(rows, sampling_params, [e - 1 for e in ends])
        return torch.stack(rows).reshape(B, 1, VOCAB)

    def decode_forward(self, tokens, start_pos, page_table, kv_cache, enable_trace=True, read_from_device=True,
                       sampling_params=None, reload_inputs=True, reload_page_table=False,
                       reload_sampling_params=True, reset_sampling_state=True, slot_remap=None,
                       page_tables_per_layer=None, prompt_tokens=None, output_tokens=None, **kwargs):
        global HOST_STEPS, DEV_STEPS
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
        if sampling_params is not None:
            self.n_dev_steps += 1
            DEV_STEPS += 1
            out = self._sample(rows, sampling_params, pos)
        else:
            self.n_host_steps += 1
            HOST_STEPS += 1
            out = torch.stack(rows).reshape(B, 1, VOCAB)
        n = self.n_dev_steps + self.n_host_steps
        if n % 20 == 0 or n == 1:
            self._report()
        return self.process_decode_output_host(out, is_tokens=sampling_params is not None) if read_from_device else out

    def _report(self):
        n = self.n_dev_steps + self.n_host_steps
        rec = dict(decode_steps=n, host_sampled=self.n_host_steps, device_sampled=self.n_dev_steps,
                   host_share=self.n_host_steps / max(n, 1), prefill_calls=self.n_prefill)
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

    def note_state_slots_moved(self, moves):
        pass  # slot_remap in decode_forward already moved the (host) state

    def release_persistent_capture(self):
        self._report()
