"""fp32 CPU oracle for image input (workstream V): HF vision tower + HF 3D (M-RoPE) positions + the layer-streamed text
reference (model.py) with per-token 3D RoPE.

Ground truth = transformers 5.26.0 `qwen4_moe` Qwen4MoeForConditionalGeneration:
  * image embeddings: `model.visual` (Qwen4MoeVisionModel, 27 blocks) run as-is in fp32 (it is small, 0.4B);
  * 3D positions: Qwen4MoeModel.get_rope_index (text: t=h=w=index; image: t=start, h=start+row, w=start+col; the text
    after an image resumes at start + max(gh, gw)); decode positions = index + mrope_position_delta;
  * text stack: reference/model.py with `rope_cos_sin` swapped for the interleaved M-RoPE cos/sin of each token's 3D
    position (same function serves q/k RoPE and the indexer's group-start RoPE, as in HF where a compressed group key
    takes the cos/sin of the group's first token). PLE n-grams read the token ids incl. the <|image_pad|> placeholders
    (HF passes ple_input_ids = input_ids).
validate_vision.py checks this against the unmodified HF model (reduced to 4 layers).
"""

import json

import torch
import torch.nn.functional as F

from . import model as M
from .common import CKPT

IMAGE_TOKEN = 248056
VIDEO_TOKEN = 248057


def mrope_inv_freq(cfg):
    return 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rot_dim, 2, dtype=torch.float) / cfg.rot_dim))


def mrope_axis_map(cfg, section=(11, 11, 10)):
    """Axis (0 = t, 1 = h, 2 = w) of each of the rot_dim/2 frequencies (HF recomposition_frequencies, interleaved)."""
    n = cfg.rot_dim // 2
    ax = torch.zeros(n, dtype=torch.long)
    for dim, offset in ((1, 1), (2, 2)):
        ax[offset : section[dim] * 3 : 3] = dim
    return ax


def mrope_cos_sin(cfg, p3):
    """p3 [3, S] int positions -> cos, sin [S, rot_dim] (fp32), as Qwen4MoeTextRotaryEmbedding."""
    inv = mrope_inv_freq(cfg)
    ax = mrope_axis_map(cfg)
    freqs = p3.float()[:, :, None] * inv[None, None, :]  # [3, S, n]
    f = torch.gather(freqs, 0, ax.view(1, 1, -1).expand(1, freqs.shape[1], -1))[0]  # [S, n]
    emb = torch.cat((f, f), dim=-1)
    return emb.cos(), emb.sin()


class Rope3D:
    """Context manager: model.rope_cos_sin(cfg, token_indices) -> cos/sin of P3[:, token_indices] (P3 [3, L])."""

    def __init__(self, P3):
        self.P3 = P3

    def __enter__(self):
        self._orig = M.rope_cos_sin
        P3 = self.P3

        def f(cfg, idx):
            idx = torch.as_tensor(idx).long().reshape(-1)
            return mrope_cos_sin(cfg, P3[:, idx])

        M.rope_cos_sin = f
        return self

    def __exit__(self, *a):
        M.rope_cos_sin = self._orig


def vision_config():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig

    vc = json.load(open(f"{CKPT}/config.json"))["vision_config"]
    vc.pop("model_type", None)
    return Qwen4MoeVisionConfig(**vc)


def load_visual(ckpt, dtype=torch.float32):
    """HF Qwen4MoeVisionModel with the checkpoint's model.visual.* weights (fp32 by default)."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    cfg = vision_config()
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        vis = Qwen4MoeVisionModel(cfg)
    vis.to_empty(device="cpu")
    pre = "model.visual."
    sd = {k[len(pre) :]: ckpt.get(k, dtype) for k in ckpt.weight_map if k.startswith(pre)}
    missing, unexpected = vis.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, unexpected
    # non-persistent buffers (rotary inv_freq) were on meta: rebuild them
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionRotaryEmbedding

    vis.rotary_emb = Qwen4MoeVisionRotaryEmbedding(cfg)
    assert all("rotary" in m for m in missing), missing
    vis.eval()
    return vis.to(dtype)


def image_embeds(vis, pixel_values, grid_thw):
    """-> [N_img_tokens, 2048] (merger output, all images concatenated in order)."""
    with torch.no_grad():
        out = vis(pixel_values.to(next(vis.parameters()).dtype), grid_thw=grid_thw)
    return out.pooler_output


class _RopeIndexHost:
    """Minimal `self` for Qwen4MoeModel.get_rope_index (it reads only config + get_vision_position_ids)."""

    def __init__(self):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel

        class _C:
            pass

        self.config = _C()
        self.config.vision_config = vision_config()
        self._fn = Qwen4MoeModel.get_vision_position_ids
        self._ri = Qwen4MoeModel.get_rope_index

    def get_vision_position_ids(self, *a, **k):
        return self._fn(self, *a, **k)

    def __call__(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None):
        return self._ri(self, input_ids, mm_token_type_ids, image_grid_thw=image_grid_thw,
                        video_grid_thw=video_grid_thw)  # fmt: skip


def rope_index(input_ids, mm_token_type_ids, image_grid_thw):
    """HF get_rope_index for one sequence -> P3 [3, L] (int64), delta (int)."""
    pos, delta = _RopeIndexHost()(input_ids.view(1, -1), mm_token_type_ids.view(1, -1), image_grid_thw)
    return pos[:, 0], int(delta.reshape(-1)[0])


def extend_positions(P3, delta, n):
    """Append n text positions after the prompt (decode / teacher-forced continuation): index + delta on all axes."""
    L = P3.shape[1]
    t = torch.arange(L, L + n) + delta
    return torch.cat([P3, t.view(1, -1).expand(3, -1)], dim=1)


def ref_forward_mm(cfg, ckpt, table, head, ids, img_emb, P3, segments=None, keep_streams=False, layers_cb=None):
    """Layer-streamed fp32 forward with image embeddings scattered at the <|image_pad|> positions and 3D RoPE.
    ids [L] (with placeholders); img_emb [n_img, H] fp32; P3 [3, L]. segments: list of lengths (default one prefill).
    Returns logits [L, V] fp32 (and per-layer streams if keep_streams)."""
    ids = ids.reshape(-1)
    emb = head.embed[ids].clone()
    m = ids == IMAGE_TOKEN
    assert int(m.sum()) == img_emb.shape[0], (int(m.sum()), img_emb.shape)
    emb[m] = img_emb.float()
    stream = emb.repeat(1, cfg.hc)
    segments = segments or [ids.numel()]
    streams = []
    with Rope3D(P3):
        for L in range(cfg.num_layers):
            W = ckpt.layer(L)
            st, outs, pos = {}, [], 0
            for n in segments:
                outs.append(M.run_layer(cfg, L, W, stream[pos : pos + n], ids[pos : pos + n], pos, st, table))
                pos += n
            stream = torch.cat(outs)
            if keep_streams:
                streams.append(stream)
            if layers_cb:
                layers_cb(L)
            del W
    logits = head.logits(stream)
    return (logits, streams) if keep_streams else logits


def kl_top1(ref_logits, test_logits):
    """Per-position KL(ref || test) and top-1 agreement."""
    lp = F.log_softmax(ref_logits.float(), -1)
    lq = F.log_softmax(test_logits.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return kl, (ref_logits.argmax(-1) == test_logits.argmax(-1))
