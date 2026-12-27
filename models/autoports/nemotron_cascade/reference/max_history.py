# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FP32 continuation from selected layer boundaries and earlier device or teacher context."""

import argparse
from pathlib import Path

import torch

from .max_context import ATTENTION, Inputs
from .max_initial_kv import scores
from .max_later import ROWS, TOTAL, emit, save, valid
from .max_mamba import propagate, rel
from .max_reconstruct import attention, load
from .streaming import streamed_block


class Reconstruction(Inputs):
    def __init__(self, a):
        super().__init__(a)
        self.restore_k = set(a.exact_key) | set(a.exact_kv)
        self.restore_v = set(a.exact_value) | set(a.exact_kv)
        self.restore_state = set(a.exact_state)
        assert (self.restore_k | self.restore_v) <= {i for i in ATTENTION if i > a.after}
        assert self.restore_state <= {
            i for i, kind in enumerate(self.types) if kind == "linear_attention" and i > a.after
        }
        emit(
            "arm",
            start_after=a.after,
            teacher_keys=sorted(self.restore_k),
            teacher_values=sorted(self.restore_v),
            teacher_states=sorted(self.restore_state),
            capture=str(a.captures),
        )

    def override(self, i):
        if i not in self.restore_k and i not in self.restore_v:
            return None
        k, v = self.teacher_kv(i)
        if i not in self.restore_k or i not in self.restore_v:
            dk, dv = self.device_kv(i, k, v)
            if i not in self.restore_k:
                k = dk
            if i not in self.restore_v:
                v = dv
        return dict(k=k, v=v)

    def carry(self, i):
        if i not in self.restore_state:
            return self.state(i)
        z = load(self.a.later / f"boundary-{i}.pt")
        assert z["count"] == ROWS and z["history"].shape == (1, 6144, 3)
        assert z["state"].shape == (1, 64, 64, 128)
        return z["history"], z["state"]

    def run(self):
        x = self.hidden(self.a.after).clone()
        if self.a.after == -1:
            z = torch.nn.functional.embedding(
                self.gold["tokens"][-ROWS:], self.model.weight("backbone.embeddings.weight")
            )
            assert torch.equal(x, z)
        for i in range(self.a.after + 1, len(self.types)):
            layer = self.model.block(i)
            kind = self.types[i]
            if kind == "linear_attention":
                x = propagate(layer, x, *self.carry(i))[0]
            elif kind == "moe":
                streamed_block(layer, x)
            else:
                assert i in ATTENTION
                x = attention(layer, x, self.capture(i), TOTAL, replacement=self.override(i))
            del layer
            assert x.shape == (ROWS, 2688) and valid(x)
            ref = self.hidden(i)
            diff = x - ref
            emit("error", layer=i, kind=kind, full=rel(diff, ref), scored=rel(diff[self.rows], ref[self.rows]))
        z = self.model.logits(x[-385:])
        result, large = scores(z, self.gold)
        if self.a.save_as is not None:
            save(self.a.later, self.a.save_as, z)
        device = load(self.a.captures / "observed.pt")
        base = load(self.a.boundaries / "reconstructed.pt")
        _, dev_large = scores(device, self.gold)
        _, base_large = scores(base, self.gold)
        emit(
            "result",
            **result,
            high=int(large.sum()),
            shared_device=int((large & dev_large).sum()),
            shared_base=int((large & base_large).sum()),
            choices_vs_base=int(((base.argmax(-1) != z.argmax(-1)) & self.active).sum()),
        )


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    Reconstruction(a).run()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("later", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("boundaries", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    p.add_argument("--after", type=int, choices=range(-1, 52), default=-1)
    p.add_argument("--save-as")
    for arg in ("exact-kv", "exact-key", "exact-value", "exact-state"):
        p.add_argument("--" + arg, nargs="+", type=int, default=[])
    return p.parse_args()


if __name__ == "__main__":
    run(arguments())
