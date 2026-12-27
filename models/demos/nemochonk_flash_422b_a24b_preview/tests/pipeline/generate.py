# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Greedy local generation by replaying the full growing prefix on both Flash stages."""

import argparse
import json
from pathlib import Path

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words
from models.demos.common.prefill.runners.stage_layout import StageLayout
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.tests.validation_head import full_head, validation_params
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


class Chat:
    """Use only the local checkpoint's tokenizer, settings and special tokens."""

    def __init__(self, root):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.config = json.loads((root / "tokenizer_config.json").read_text())
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = env.from_string((root / "chat_template.jinja").read_text())
        self.eos = self.tokenizer.token_to_id(self.config["eos_token"])
        self.pad = self.tokenizer.token_to_id(self.config["pad_token"])
        if self.eos is None or self.pad is None:
            raise ValueError("Missing EOS or padding token")

    def encode(self, prompt):
        if not prompt.strip():
            raise ValueError("Expected a nonempty user prompt")
        rendered = self.template.render(
            messages=[{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            reasoning_effort="low",
            bos_token=self.config["bos_token"],
            eos_token=self.config["eos_token"],
        )
        # The template already supplies BOS.
        return self.tokenizer.encode(rendered, add_special_tokens=False).ids

    def reply(self, tokens):
        text = self.tokenizer.decode(tokens, skip_special_tokens=False)
        visible = text.rsplit("[/THINK]", 1)[-1]
        return visible.partition("[THINK]")[0].strip()


def last_position(length):
    """Return the SP chip, tile start and index of the last real token in an F1 prefix."""
    if not 1 <= length <= CHUNK:
        raise ValueError("The prefix must fit one chunk")
    sp, local = divmod(length - 1, CHUNK // 4)
    offset = local % 32
    return sp, local - offset, offset


def generate(prompt, eos, limit, step):
    """Feed each predicted ID directly into the next prefix, stopping before EOS."""
    if not prompt or not 1 <= limit <= CHUNK - len(prompt) + 1:
        raise ValueError("Each growing prefix must fit one chunk")
    ids = list(prompt)
    for index in range(limit):
        token = step(index, ids)
        if token == eos:
            return ids[len(prompt) :], True
        ids.append(token)
    return ids[len(prompt) :], False


class LastToken:
    """Project one 32-row tile per SP chip on the last rank and select from the complete vocabulary."""

    def __init__(self, mesh, head, vocab):
        self.head, self.vocab = head, vocab
        self.composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3))
        self.tile = None

    def capture(self, layer, streams):
        if layer == FlashConfig.NUM_LAYERS - 1:
            self.tile = ttnn.slice(
                streams, [0, 0, self.row, 0], [1, streams.shape[1], self.row + 32, streams.shape[-1]]
            )

    def predict(self, chip, offset):
        if self.tile is None:
            raise RuntimeError("Missing final residual")
        logits = ttnn.to_torch(self.head(self.tile), mesh_composer=self.composer)
        self.tile = None
        scores = logits.reshape(4, 32, self.vocab)[chip, offset]
        if not scores.isfinite().all():
            raise ValueError("Non-finite last-token logits")
        return int(scores.argmax())


def chunk_sender(runner, runtime, state, rank):
    """One eager F1 forward with the live two-stage boundaries."""
    mesh = runtime.mesh_device
    planes = runner.ADAPTER.pipeline_activation_planes(runtime.config.num_layers)
    ttnn.distributed_context_barrier()
    incoming, outgoing = runner.build_d2d_pipeline_endpoints(
        mesh, StageLayout.single_host(2), rank, CHUNK, FlashConfig.EMB_SIZE, planes, planes
    )
    inbound, outbound = runner.D2DBoundary(incoming), runner.D2DBoundary(outgoing)

    def send(index, start, ids, pad=0):
        chunks = [PrefillChunk(FlashConfig.MAX_USERS - 1, start, start + len(ids))]
        runner._lease_grant_receive(inbound)
        sockets = runner.SocketBuffers(None)
        if rank == 0:
            meta = runner._meta_from_words(forward_metadata_words(chunks, 1))
            x = runtime.make_forward_input([ids + [pad] * (CHUNK - len(ids))], [start])
        else:
            x, extras, meta = runner._d2d_recv(incoming, sockets)
            if extras or meta["chunks"] != chunks:
                raise RuntimeError("Unexpected stage handoff")
        runner._lease_reclaim(inbound, outbound)
        runner._compute_and_send(runtime, state, rank, index, x, meta, outbound, sockets)
        if rank == 0:
            runner._lease_reclaim(inbound, outbound)

    return send


def run_prompts(runner, runtime, state, rank, chat, prompts, limit):
    mesh = runtime.mesh_device
    readout = None
    if rank == 1:
        readout = LastToken(mesh, *full_head(mesh, runtime.weights))
        runtime._on_layer_hidden = readout.capture
    send = chunk_sender(runner, runtime, state, rank)

    def step(index, ids):
        chip, row, offset = last_position(len(ids))
        if readout is not None:
            readout.row = row
        send(index, 0, ids, chat.pad)
        token = readout.predict(chip, offset) if readout is not None else 0
        ttnn.synchronize_device(mesh)
        return int(ttnn.distributed_context_allgather_int(token)[1])

    try:
        for question, prompt in prompts:
            answer, stopped = generate(prompt, chat.eos, limit, step)
            if rank == 1:
                reply = dict(
                    prompt=question,
                    response=chat.reply(answer),
                    input_tokens=len(prompt),
                    generated_tokens=len(answer),
                    eos=stopped,
                )
                print("Flash reply", json.dumps(reply, ensure_ascii=False), flush=True)
        ttnn.distributed_context_barrier()
    finally:
        runtime._on_layer_hidden = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", action="append", help="Repeat for independent questions")
    mode.add_argument(
        "--capture-dsa",
        nargs=2,
        type=Path,
        metavar=("TOKEN_DIR", "OUTPUT_DIR"),
        help="Record the code_debug input shards for isolated DSA tests",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    from models.demos.common.prefill.runners import prefill_runner as runner

    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    adapter = runner.ADAPTER
    if not adapter or adapter.name != "mistral_5_flash" or int(ttnn.distributed_context_get_size()) != 2:
        raise ValueError("Run with the Flash two-stage Galaxy launcher")
    rank = int(ttnn.distributed_context_get_rank())
    p = validation_params(rank)
    if p.forward_chunks != 1 or runner.USE_TRACE or p.num_users != FlashConfig.MAX_USERS:
        raise ValueError("Use the full-capacity eager F1 manifest")
    cfg = adapter.load_hf_config()
    cfg.max_seq_len = p.max_seq_len
    chat = Chat(Path(adapter.hf_model_path)) if args.prompt else None
    prompts = [(q, chat.encode(q)) for q in args.prompt or ()]
    for _, ids in prompts:
        if not 1 <= args.max_new_tokens <= CHUNK - len(ids) + 1:
            parser.error("Each prompt and its generated input must fit in 2,560 tokens")
    with runner._runner_mesh(rank, 2) as mesh:
        runtime = adapter.build_runtime(mesh_device=mesh, hf_config=cfg, params=p)
        try:
            state = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=cfg, params=p)
            runtime.compile(state)
            if args.capture_dsa:
                from ..dsa_data import capture

                capture(runtime, rank, chunk_sender(runner, runtime, state, rank), *args.capture_dsa)
            else:
                run_prompts(runner, runtime, state, rank, chat, prompts, args.max_new_tokens)
        finally:
            runtime.release_trace()
            release_blocks(mesh)
            runtime.weights.ckpt.close()


if __name__ == "__main__":
    main()
