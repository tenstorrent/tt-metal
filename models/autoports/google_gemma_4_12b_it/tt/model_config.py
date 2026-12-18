"""google/gemma-4-12B-it text model constants and the p300 (1x2, TP=2) sharding plan."""
import os
from dataclasses import dataclass, field

HF_MODEL = "google/gemma-4-12B-it"
HF_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"


def checkpoint_dir():
    if os.environ.get("GEMMA4_CKPT"):
        return os.environ["GEMMA4_CKPT"]
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    return os.path.join(hf_home, "hub", "models--google--gemma-4-12B-it", "snapshots", HF_REVISION)


@dataclass
class Gemma4Config:
    hidden: int = 3840
    inter: int = 15360
    vocab: int = 262144
    n_layers: int = 48
    n_heads: int = 16
    # sliding layers
    s_kv_heads: int = 8
    s_head_dim: int = 256
    s_rope_theta: float = 10000.0
    window: int = 1024
    # global layers (attention_k_eq_v: V = unscaled RMSNorm(k_proj x), K = rope(k_norm(k_proj x)))
    g_kv_heads: int = 1
    g_head_dim: int = 512
    g_rope_theta: float = 1_000_000.0
    g_partial_rotary: float = 0.25  # "proportional" rope: 64 of 256 frequency pairs rotate, the rest are identity
    eps: float = 1e-6
    final_softcap: float = 30.0
    embed_scale_bf16: float = 62.0  # HF: bf16(sqrt(3840)) = 62.0
    eos_ids: tuple = (1, 106, 50)
    tp: int = 2
    layer_types: list = field(default_factory=lambda: ["global" if i % 6 == 5 else "sliding" for i in range(48)])

    def is_global(self, i):
        return self.layer_types[i] == "global"

    # per-chip sizes
    def q_heads_per_chip(self):
        return self.n_heads // self.tp

    def kv_heads_per_chip(self, i):
        return 1 if self.is_global(i) else self.s_kv_heads // self.tp

    def head_dim(self, i):
        return self.g_head_dim if self.is_global(i) else self.s_head_dim


# Device worker L1 size the model is served with (vLLM override_tt_config "worker_l1_size"; every test that opens the
# mesh uses it too). The kernel-config ring is the L1 between KERNEL_CONFIG and the worker region: the default 69 KB
# made a large program (P2, P4) wait 6-9 us for its setup after the previous one; +32 KB removes the wait (decode
# -0.63 ms/step at b1 and b16; +96 KB gives no more). 1530976 = ttnn.get_max_worker_l1_unreserved_size() on Blackhole.
RING_EXTRA_KB = 32
WORKER_L1_SIZE = 1530976 - ((69 + RING_EXTRA_KB) << 10)
