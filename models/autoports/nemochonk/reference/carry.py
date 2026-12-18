# SPDX-License-Identifier: Apache-2.0
"""Recover exact GDP carries from tokens or a sparse-block restart point."""

import argparse
import time
from functools import cache
from pathlib import Path

import torch
from fp32 import NATIVE, Carry, Checkpoint, gdp, read, snapshot_path
from stream import wait_for_ram


@torch.inference_mode()
def probe(ckpt, tokens, output, layer, residual, ends, chunk):
    """No dependence on the following FFN. Inputs span the full history."""
    assert ckpt.config["hybrid_layer_pattern"][layer] == "M"
    assert (layer == 0) == (residual is None)
    if layer == 0:
        embedding = ckpt.raw("tok_embeddings.weight")
    else:
        assert residual.shape == (len(tokens), 3, 3072) and residual.dtype == torch.float32

    @cache
    def w(name):
        return ckpt(f"layers.{layer}." + name)

    carry = Carry(len(tokens))
    started = time.perf_counter()
    directory = output / f"layer_{layer:02d}"
    directory.mkdir()
    # The checkpoint gets atomically replaced by a subsequent sparse layer.
    # Preserve the prompt kernel's exact BF16 inputs for isolated TT replays.
    file = directory / "input.bf16"
    for end in ends:
        assert carry.offset < end <= len(tokens)
        while carry.offset < end:
            wait_for_ram(48)
            start = carry.offset
            block = slice(start, min(end, start + chunk))
            if layer:
                x = residual[block]
                with file.open("ab") as f:
                    x.bfloat16().view(torch.uint16).numpy().tofile(f)
            else:
                x = embedding[tokens[block]].float()[:, None].expand(-1, 3, -1)
            a = read(x, w("attention_connection.reader.read_logit"), w("attention_norm.weight"))
            y = gdp(a, w, {}, carry)
            carry.offset += len(y)
            if not (torch.isfinite(y).all() and torch.isfinite(carry.state).all()):
                raise FloatingPointError(f"{layer=} {start=}")
            if start == 0 or carry.offset % 65536 == 0 or carry.offset == end:
                print(
                    f"{layer=} rows={carry.offset} elapsed={time.perf_counter()-started:.2f}s state_norm={carry.state.norm():.4g}",
                    flush=True,
                )
        history = torch.cat([carry.history[key].view(3, 24, -1) for key in "qkv"], -1).transpose(0, 1)
        torch.save(
            dict(history=history.contiguous(), state=carry.state.mT.contiguous(), update=y[-1].clone()),
            directory / f"{end}.pt",
        )
    if layer:
        assert file.stat().st_size == 2 * 3 * 3072 * ends[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=int, help="Index of the sparse block in saved.pt")
    parser.add_argument("--ends", type=int, nargs="+", default=[32768, 262144, 524288, 1046528, 1048064, 1048576])
    parser.add_argument("--chunk", type=int, default=8192)
    args = parser.parse_args()
    assert NATIVE and args.chunk > 0
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ckpt = Checkpoint(snapshot_path())
    tokens = torch.load(args.source / "tokens.pt", weights_only=True)["input_ids"]
    assert args.ends == sorted(set(args.ends)) and 0 < args.ends[0] <= args.ends[-1] <= len(tokens)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(tokens, args.output / "tokens.pt")
    if args.checkpoint is not None:
        saved = torch.load(args.source / "saved.pt", mmap=True, weights_only=True)
        assert saved["index"] == args.checkpoint
        pattern = ckpt.config["hybrid_layer_pattern"]
        assert pattern[args.checkpoint : args.checkpoint + 3] == "*EM"
        probe(ckpt, tokens, args.output, args.checkpoint + 2, saved["residual"], args.ends, args.chunk)
        del saved
    probe(ckpt, tokens, args.output, 0, None, args.ends, args.chunk)


if __name__ == "__main__":
    main()
