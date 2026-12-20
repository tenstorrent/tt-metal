# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole

from ...models.transformers.minimax_h3 import attention_minimax_h3
from ...utils.tensor import from_torch
from ...utils.tracing import StateTensor
from .c2s_minimax_h3 import (
    C2S_COARSE_FORWARDS,
    C2S_ENV,
    C2S_RATIO,
    C2S_SOUND_HOLD_ENV,
    c2s_mode,
    c2s_noise_rows,
    c2s_restore_rows,
    c2s_sound_hold,
    coarse_size,
    coarse_window,
    local_block_mask,
    local_device_tensors,
    local_mask_key,
    local_mask_stats,
    local_radius,
)
from .hyperflow_minimax_h3 import MiniMaxH3HyperFlow
from .packing import MINIMAX_H3_FPS
from .pipeline_minimax_h3 import _TRANSFORMER_FILE_ENV, AUDIO_SHIFT, VIDEO_SHIFT, MiniMaxH3Pipeline
from .pipeline_minimax_h3_turbo import _TIME_EMBEDDER_KEYS, HYPERFLOW_HOST_PREFIXES
from .scheduler import MiniMaxH3Scheduler
from .weights_minimax_h3 import ALLOW_DOWNLOAD_ENV, WeightsNotFoundError

FLASH_REPO_ID = "VideoRebirthAI/hyperflow-h3-flash"
FLASH_PATH_ENV = "MINIMAX_H3_FLASH_PATH"
# The ladder rungs, by (task, TP, SP) of a Blackhole mesh, where Flash reads the fused-matmul block table with its
# floor: each was measured there, on first + last clips, to save 0.2 s or more a clip with the picture held.
# TABLE_FLOOR_FLAG=0 turns them all off.
# 77824 serves the 10 s first + last request at 1344x768, 113664 the 15 s one. 79872 is the same 10 s request with a
# prompt too long for 77824 (a host's ladder has the rung, 2048 rows apart, and Flash's own gets it): 26 tiles a core.
# A reference job (ref2va) packs its 10 s request with a start and a last picture there too, with a voice (78025
# tokens) or a picture sheet (79700): it reads the floor at that rung, but for a sheet job of `FLASH_DENSE_FORWARDS`
# forwards, whose sound came out more than 1 dB quieter under it.
FLASH_TABLE_FLOOR_RUNGS = {("t2va", 4, 8): (77824, 79872, 113664), ("ref2va", 4, 8): (79872,)}
# The floor rungs a first + last request does not take, by its canvas in pixels (height, width): it packs to the next
# rung it has. At 768x1344 the 10 s clip repainted its background under 77824 where 82688 held it; the 15 s
# clip there keeps 113664. FLOOR_EVERY_CANVAS_FLAG=1 takes this table away.
FLASH_NO_FLOOR_RUNGS = {(1344, 768): (77824,)}
FLOOR_EVERY_CANVAS_FLAG = "MINIMAX_H3_FLASH_FLOOR_EVERY_CANVAS"
# The rungs only a Flash request without a keyframe (text alone) reads, by the same key, measured on such clips:
# 109568 serves the 15 s one at 1344x768 in place of 111616. Its 36 tiles a core take the table's 12-tile block as it
# is, so it reads no floor: the gain is that block and the shorter length. TABLE_FLOOR_FLAG=0 turns it off as well.
# 73728 serves the 10 s one in place of 76800 while its prompt has 342 tokens or fewer (the request packs to 73386
# tokens and the prompt's); a longer prompt keeps 76800. The gain is the 3072 tokens of padding it leaves out.
FLASH_TEXT_RUNGS = {("t2va", 4, 8): (73728, 109568)}
# The shortest packed request a text rung serves. A 9 s request with a prompt of 2879 tokens or more also fits under
# 73728, and no clip was rendered there, so it keeps 76800. Only 14 s and 15 s reach 109568: it needs none.
FLASH_TEXT_RUNG_MIN_TOKENS = {73728: 73386}
# The floor rungs, by the same key, whose to_qkv and ff1 fused matmuls run the BALANCED pins while no all-gather matmul
# mode is asked (the `agmm_mode` argument or MINIMAX_H3_AGMM_MODE; `accurate` there keeps the table on every request).
# 77824 was measured on 10 s first + last clips at 1344x768: 0.48 s a call saved with the picture held on three seeds.
# Text clips missed flicker, pulse and luma with these pins, so no text rung is here. The 10 s first + last request
# packs to 77824 at 1536x672 too and to 79872 at 768x1344 (82688 when measured): each canvas was rendered with these
# pins on three seeds and missed a picture line on a seed, so both keep the table.
FLASH_BALANCED_RUNGS = {("t2va", 4, 8): (77824,)}
FLASH_BALANCED_CANVAS = (768, 1344)
# The other served canvas whose 10 s first + last request packs to that rung, where it reads the table: warmup runs the
# rung on it as well, so its first request finds those programs made.
FLASH_TABLE_CANVAS = (672, 1536)
# The floor rungs read with their floor on `FLASH_BALANCED_CANVAS` alone, gated as those pins are: 79872 has picture
# rows at 1344x768 only, and 768x1344 repainted its background under the floor at 77824. Any other canvas keeps the
# rung and reads the table without its floor, as a sheet job of `FLASH_DENSE_FORWARDS` forwards does.
FLASH_FLOOR_ONE_CANVAS_RUNGS = {("t2va", 4, 8): (79872,), ("ref2va", 4, 8): (79872,)}
TABLE_FLOOR_FLAG = "MINIMAX_H3_AGMM_TABLE_FLOOR"
# The text rungs, by the same key, where SDPA_LOFI_FORWARDS_FLAG takes effect, on the canvas below (pixels, height by
# width) and with FLASH_DEFAULT_FORWARDS forwards: the 10 s text clip at 1344x768, the one request it was rendered on.
FLASH_LOFI_RUNGS = {("t2va", 4, 8): (73728,)}
FLASH_LOFI_CANVAS = (768, 1344)
# The forwards of that request, counted from 1 and comma-separated, that run their ring joint SDPA multiplies at LoFi.
# Unset or "0": every forward of every request as built. No default names one: forward 6, the last, held every picture
# line on three seeds and read slightly lower on VBench on each; forward 1 gave another scene. TABLE_FLOOR_FLAG=0
# empties the table above, so the key does nothing there.
SDPA_LOFI_FORWARDS_FLAG = "MINIMAX_H3_SDPA_LOFI_FORWARDS"

FLASH_SUBFOLDERS = {"t2va": "fl2va_bf16", "ref2va": "ref2va_bf16"}

FLASH_SIGMA_GRIDS: dict[int, tuple[float, ...]] = {
    4: (1.0, 0.681872, 0.205019, 0.036496, 0.0),
    6: (1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0),
    8: (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0),
}
FLASH_DEFAULT_FORWARDS = 6
# A job sends "4" (the card's 4-step grid) or "6": its forwards, whatever step count the request passes.
FLASH_STEPS_JOB_ENV = "MINIMAX_H3_FLASH_STEPS_JOB"
# A request of this many forwards runs each of them dense, as `H3_SOL_DENSE_JOB=1` does, whatever sparse forwards the
# worker's or the job's keys name: with forwards 2-4 sparse, still text flickered 11.7-15.7x the 6-forward dense clip.
FLASH_DENSE_FORWARDS = 4
# `MINIMAX_H3_FLASH_LOWRES_6=1`: a text job of 6 forwards also takes the low-res first stage that
# `MINIMAX_H3_LOWRES_STEPS` and `MINIMAX_H3_LOWRES_SCALE` ask for. Unset: only a text job of 4 forwards does.
FLASH_LOWRES_6_ENV = "MINIMAX_H3_FLASH_LOWRES_6"

_FLASH_CONFIG_KEYS = ("hyperflow_gate", "dropped_blocks", "lowrank_ranks", "quantization", "auto_map")
_BLOCK_KEY = re.compile(r"^transformer_blocks\.(\d+)\.(.*)$")
# What `adopt` overwrites on a built pipeline, and what `_load_flash` adds to one: `release` undoes both.
_ADOPT_SAVES = (
    "video_shift audio_shift transformer_file transformer_layout _adaln_t_table _pdd _pdd_active bucket_ladder".split()
)
_FLASH_STATE = "flash_subfolder flash_dir flash_layout _flash_config _flash_digest _flash_time_embedding".split()
_C2S_STATE = "_c2s _c2s_late _c2s_sound_hold _c2s_host _c2s_held _c2s_bound _c2s_warm".split()


@dataclass(frozen=True)
class MiniMaxH3FlashLayout:
    gate: float
    num_layers: int
    dropped_blocks: tuple[int, ...]
    time_embed_dim: int

    @classmethod
    def from_config(cls, config: dict) -> MiniMaxH3FlashLayout:
        if "hyperflow_gate" not in config:
            raise ValueError("not a HyperFlow H3 Flash config: no `hyperflow_gate`")
        num_layers = int(config["num_layers"])
        dropped = tuple(sorted(int(b) for b in config.get("dropped_blocks") or ()))
        if any(not 0 <= b < num_layers for b in dropped):
            raise ValueError(f"dropped_blocks {list(dropped)} out of range for {num_layers} layers")
        return cls(
            gate=float(config["hyperflow_gate"]),
            num_layers=num_layers,
            dropped_blocks=dropped,
            time_embed_dim=int(config["time_embed_dim"]),
        )

    @property
    def kept_blocks(self) -> tuple[int, ...]:
        dropped = set(self.dropped_blocks)
        return tuple(b for b in range(self.num_layers) if b not in dropped)

    @property
    def padded_time_embed_dim(self) -> int:
        return -(-self.time_embed_dim // ttnn.TILE_SIZE) * ttnn.TILE_SIZE

    def base_config(self, config: dict) -> dict:
        base = {k: v for k, v in config.items() if k not in _FLASH_CONFIG_KEYS}
        base["num_layers"] = len(self.kept_blocks)
        base["time_embed_dim"] = self.padded_time_embed_dim
        base["temb_from_host"] = True
        return base


@dataclass(frozen=True)
class MiniMaxH3FlashTimeEmbedding:
    """Flash's two-time `temb` on host in float64: `emb_t + gate * (emb_r - emb_t)`, padded to `width`.

    The two embeddings are hundreds of units apart and the mix is what is left of them (tens), so the mix
    loses about two digits: float64 on host keeps the 16 channels every block reads exact to float32.
    """

    time: dict[str, torch.Tensor]
    endpoint: dict[str, torch.Tensor]
    gate: float
    width: int
    freq_dim: int = 256
    max_period: float = 10000.0

    def project(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-torch.log(torch.tensor(self.max_period, dtype=torch.float64)) * torch.arange(half) / half)
        arg = t.double().reshape(-1, 1) * freqs
        return torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)

    @staticmethod
    def _embed(state: dict[str, torch.Tensor], freq: torch.Tensor) -> torch.Tensor:
        hidden = torch.nn.functional.silu(freq @ state["linear_1.weight"].double().T + state["linear_1.bias"].double())
        return hidden @ state["linear_2.weight"].double().T + state["linear_2.bias"].double()

    def __call__(self, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        emb_t = self._embed(self.time, self.project(t))
        emb_r = self._embed(self.endpoint, self.project(r))
        temb = emb_t + self.gate * (emb_r - emb_t)
        return torch.nn.functional.pad(temb, (0, self.width - temb.shape[1])).float()


def densify_lowrank(state: dict[str, torch.Tensor]) -> None:
    downs = [key[: -len(".down.weight")] for key in state if key.endswith(".down.weight")]
    for name in downs:
        down = state.pop(f"{name}.down.weight")
        up = state.pop(f"{name}.up.weight", None)
        if up is None:
            raise KeyError(f"{name}.down.weight has no matching {name}.up.weight")
        state[f"{name}.weight"] = (up.float() @ down.float()).to(down.dtype)
    stray = [key for key in state if key.endswith(".up.weight")]
    if stray:
        raise KeyError(f"factored weights without a `down` half: {stray[:4]}")


def compact_blocks(state: dict[str, torch.Tensor], layout: MiniMaxH3FlashLayout) -> None:
    renumber = {old: new for new, old in enumerate(layout.kept_blocks)}
    moved = {}
    for key in [key for key in state if _BLOCK_KEY.match(key)]:
        index, rest = _BLOCK_KEY.match(key).groups()
        index = int(index)
        if index not in renumber:
            raise KeyError(f"{key} belongs to dropped block {index}")
        moved[f"transformer_blocks.{renumber[index]}.{rest}"] = state.pop(key)
    state.update(moved)


def pad_time_embed_dim(state: dict[str, torch.Tensor], width: int) -> None:
    for key, tensor in list(state.items()):
        if not re.fullmatch(r"(transformer_blocks\.\d+\.adaln_proj|norm_out)\.linear\.weight", key):
            continue
        if tensor.shape[1] > width:
            raise ValueError(f"{key} {tuple(tensor.shape)} is wider than the padded time_embed_dim {width}")
        state[key] = torch.nn.functional.pad(tensor, (0, width - tensor.shape[1]))


def flash_state_to_base(state: dict[str, torch.Tensor], layout: MiniMaxH3FlashLayout) -> dict[str, torch.Tensor]:
    """The base module's state. Neither time embedder is a child of it: `_timestep_rows` reads both itself."""
    for key in [key for key in state if key.startswith(HYPERFLOW_HOST_PREFIXES)]:
        del state[key]
    pad_time_embed_dim(state, layout.padded_time_embed_dim)
    densify_lowrank(state)
    compact_blocks(state, layout)
    return state


def resolve_flash_dir(
    subfolder: str, *, flash_path: str | os.PathLike | None = None, allow_download: bool | None = None
) -> Path:
    explicit = flash_path or os.environ.get(FLASH_PATH_ENV)
    if explicit:
        directory = Path(explicit)
        if not (directory / subfolder / "config.json").is_file():
            raise WeightsNotFoundError(f"{directory} holds no Flash partition {subfolder}/")
        return directory

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import LocalEntryNotFoundError

    patterns = [f"{subfolder}/*"]
    try:
        directory = Path(snapshot_download(repo_id=FLASH_REPO_ID, allow_patterns=patterns, local_files_only=True))
        if (directory / subfolder / "config.json").is_file():  # a cache may hold the other partition only
            return directory
    except LocalEntryNotFoundError:
        pass
    if allow_download is None:
        allow_download = os.environ.get(ALLOW_DOWNLOAD_ENV) == "1"
    if not allow_download:
        raise WeightsNotFoundError(
            f"HyperFlow H3 Flash partition {subfolder}/ not found. Point {FLASH_PATH_ENV} at a clone of "
            f"{FLASH_REPO_ID}, or re-run with {ALLOW_DOWNLOAD_ENV}=1."
        )
    logger.info(f"Downloading {FLASH_REPO_ID} {subfolder}/ (~28 GB)")
    return Path(snapshot_download(repo_id=FLASH_REPO_ID, allow_patterns=patterns))


def _own_rungs(pipeline: MiniMaxH3Pipeline, table: dict) -> tuple[int, ...]:
    """Flash's own rungs from `table` on this pipeline's task and mesh: none off Blackhole or with the flag at 0."""
    # The unpadded path is not served and was never measured with them.
    if os.environ.get(TABLE_FLOOR_FLAG) == "0" or not is_blackhole() or not pipeline.bucket_denoise:
        return ()
    return table.get((pipeline.task, pipeline.tp_factor, pipeline.sp_factor), ())


def lofi_steps(
    flag: str | None, rungs: tuple[int, ...], rung: int, pixels: tuple[int, int] | None, steps: int, warming: bool
) -> frozenset[int]:
    """The steps (0-based) of a request whose forwards run their ring joint SDPA multiplies at LoFi: the forwards
    `SDPA_LOFI_FORWARDS_FLAG` (`flag`: its value) names, on a request `FLASH_LOFI_RUNGS` stands for (`rungs`: the
    pipeline's own of that table). No steps with the key unset or at "0", on any other request, and on a low-res stage,
    which says no pixels. Warmup runs the rung with two forwards, whatever the served count: with a forward named, its
    first stands in, so both programs are made there. A value that is not such a list raises on every request."""
    names = (flag or "0").split(",")
    if not all(name.strip().isdecimal() and int(name) <= FLASH_DEFAULT_FORWARDS for name in names):
        raise ValueError(
            f"{SDPA_LOFI_FORWARDS_FLAG} lists forwards 1 to {FLASH_DEFAULT_FORWARDS}, comma-separated, or is 0, "
            f"not {flag!r}"
        )
    forwards = {int(name) for name in names} - {0}
    if not forwards or rung not in rungs or pixels != FLASH_LOFI_CANVAS:
        return frozenset()
    if warming:
        return frozenset({0})
    return frozenset(forward - 1 for forward in forwards) if steps == FLASH_DEFAULT_FORWARDS else frozenset()


FLASH_VOICE_OWN_LENGTH_ENV = "MINIMAX_H3_FLASH_VOICE_OWN_LENGTH"
FLASH_AUDIO_LIMIT_ENV = "MINIMAX_H3_FLASH_AUDIO_LIMIT"
FLASH_AUDIO_LIMIT_MODES = ("off", "scale")
FLASH_AUDIO_LEVEL_ENV = "MINIMAX_H3_FLASH_AUDIO_LEVEL"
FLASH_AUDIO_LEVEL_MIN_DB = -60.0
# `MINIMAX_H3_FLASH_START_PRIOR=<share, 0 to 0.006>`: the share of the start picture a start-picture job's video starts
# with (see `_denoise_and_decode`). Unset or 0: none. The range stops before the first forward's end on every grid
# (0.0061 on the 8-forward one), so that forward always has a step to take.
FLASH_START_PRIOR_ENV = "MINIMAX_H3_FLASH_START_PRIOR"
FLASH_START_PRIOR_MAX = 0.006


def start_prior(env) -> float:
    raw = env.get(FLASH_START_PRIOR_ENV, "").strip()
    try:
        share = float(raw or 0)
    except ValueError:
        share = float("nan")
    if not 0.0 <= share <= FLASH_START_PRIOR_MAX:
        raise ValueError(f"{FLASH_START_PRIOR_ENV} is a share from 0 to {FLASH_START_PRIOR_MAX:g}, got {raw!r}")
    return share


def limit_waveform(waveform: torch.Tensor, mode: str) -> torch.Tensor:
    """The audio vocoder's output with no sample past full scale. `scale` divides a waveform whose peak is over 1.0 by
    that peak and leaves every other waveform as it is, bit for bit; `off` is the hard clamp alone, as before."""
    if mode == "scale":
        peak = waveform.abs().max()
        if peak > 1.0:
            waveform = waveform / peak
    return waveform.clamp(-1.0, 1.0)


def level_waveform(waveform: torch.Tensor, level_db: float | None) -> torch.Tensor:
    """`waveform` turned down to a mean-square level of `level_db` dB below full scale (all samples of all channels,
    no weighting, no gate) when it is louder. A waveform at or under that level is returned as it is, bit for bit, and
    so is every waveform when `level_db` is None."""
    if level_db is None:
        return waveform
    power = waveform.double().square().mean()
    target = 10.0 ** (level_db / 10.0)
    if not power > target:  # a quieter clip, and one a bad sample made NaN, stay as they are
        return waveform
    return waveform * float((target / power).sqrt())


# Flash follows a reference voice on a cartoon speaker only when the prompt names a matching voice (tasks 2089, 2091,
# seeds 42-44: likeness 0.52-0.54 with "in an adult man's calm low voice" on the man's file, 0.42-0.48 with "an adult
# woman's calm voice" on a woman's, 0.02 unnamed, 0.01-0.31 "the voice of <Audio 1>", 0.06-0.14 the other sex's words).
# `MINIMAX_H3_FLASH_VOICE_WORDS=1` puts those words, picked by the voice file's pitch, before the first spoken line.
FLASH_VOICE_WORDS_ENV = "MINIMAX_H3_FLASH_VOICE_WORDS"
FLASH_VOICE_WORDS = ("an adult man's calm low voice", "an adult woman's calm voice")
FLASH_VOICE_SPLIT_HZ = 165.0  # a median pitch under it is the man's words
_SPOKEN = re.compile(r"\b(say|says|said|saying|speaks|asks|replies|shouts|whispers|tells)\b", re.IGNORECASE)
_NAMED_VOICE = re.compile(r"\b(man's|woman's|male|female|boy's|girl's|child's)\b|<Audio", re.IGNORECASE)


def voice_pitch(waveform: torch.Tensor, sample_rate: int) -> float | None:
    """Median pitch in Hz of a waveform's voiced 40 ms frames (autocorrelation, 60-400 Hz); None with none voiced."""
    signal = torch.as_tensor(waveform, dtype=torch.float32)
    size, low, high = int(0.04 * sample_rate), int(sample_rate / 400), int(sample_rate / 60)
    if signal.shape[-1] < size:
        return None
    signal = signal.reshape(-1, signal.shape[-1]).mean(0)
    frames = signal.unfold(0, size, size // 4)
    frames = frames - frames.mean(1, keepdim=True)
    energy = frames.square().sum(1)
    frames = frames[energy > 0.1 * energy.max()]
    if not len(frames):  # silence
        return None
    corr = torch.fft.irfft(torch.fft.rfft(frames, 2 * size).abs().square(), 2 * size)
    lag = corr[:, low:high].argmax(1) + low
    voiced = corr.gather(1, lag[:, None])[:, 0] > 0.5 * corr[:, 0]
    return float((sample_rate / lag[voiced].float()).median()) if voiced.any() else None


def voice_worded(prompt: str, words: str) -> str:
    """`prompt` with `<words>` for its first spoken line, the quote after a speaking verb in the same sentence: in
    place of that sentence's last `in a ... voice` when it names no speaker, else as `, in <words>:` before the quote.
    A prompt with no such line, or whose line's sentence names a speaker's voice or `<Audio`, is returned as it is."""
    quote = re.search(r"[\"“„«]", prompt)
    if quote is None:
        return prompt
    head = prompt[: quote.start()]
    sentence = re.split(r"[.!?]\s", head)[-1]
    if not _SPOKEN.search(sentence) or _NAMED_VOICE.search(sentence):
        return prompt
    named = list(re.finditer(r"\bin an? (?:(?!\bin an? )[^,:;\"“„«])*?\bvoice\b", sentence))
    if named:
        at = len(head) - len(sentence)
        return f"{prompt[: at + named[-1].start()]}in {words}{prompt[at + named[-1].end():]}"
    return f"{head.rstrip().rstrip(':,').rstrip()}, in {words}: {prompt[quote.start():]}"


FLASH_QUIET_PROMPT_ENV = "MINIMAX_H3_FLASH_QUIET_PROMPT"
FLASH_QUIET_PROMPT_HEAD = "One short spoken line, then silence. "
FLASH_QUIET_PROMPT_TAIL = (
    " Then a long silent pause until the end: no speech, no voice, no humming, only quiet ambient sound."
)
FLASH_QUIET_PROMPT_WORDS_A_SECOND = 1.5
FLASH_QUIET_PROMPT_MAX_CHARS = 2000
_QUOTED_LINE = re.compile(r'"([^"]*)"|“([^”]*)”')


def quiet_prompt(environ) -> bool:
    """`FLASH_QUIET_PROMPT_ENV`: unset or 0 leaves every prompt as given; 1 turns `quiet_worded` on."""
    value = environ.get(FLASH_QUIET_PROMPT_ENV, "").strip() or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{FLASH_QUIET_PROMPT_ENV}={value!r} is not 0 or 1")
    return value == "1"


def quiet_worded(prompt: str, seconds: float) -> str:
    """The prompt of a clip whose one spoken line is much shorter than the clip, told to stay silent after it.

    Flash fills the whole clip with speech: a 10-word line in a 10 s clip came with 9 to 14 made-up words before,
    between and after it on 8 of 9 seeds. With these two sentences around the prompt the made-up words went to 0 on
    4 of 4 seeds (one recognizer; the other heard 0 to 2). Returned as given: a prompt with no quoted line or with
    several, with a line of `FLASH_QUIET_PROMPT_WORDS_A_SECOND` words a second or more, with a quote no speaking verb
    leads to (a sign), with a line in a script without spaces, or over `FLASH_QUIET_PROMPT_MAX_CHARS` letters (the two
    sentences must not take a long prompt over the text limit).
    """
    lines = list(_QUOTED_LINE.finditer(prompt))
    if len(lines) != 1 or re.search("[„«»]", prompt) or len(prompt) > FLASH_QUIET_PROMPT_MAX_CHARS:
        return prompt
    line = lines[0].group(1) or lines[0].group(2) or ""
    words = len(line.split())
    sentence = re.split(r"[.!?]\s", prompt[: lines[0].start()])[-1]
    # A line with over 12 letters a word is in a script without spaces: its length is not known here.
    if not words or len(line) > 12 * words or words >= FLASH_QUIET_PROMPT_WORDS_A_SECOND * seconds:
        return prompt
    if not _SPOKEN.search(sentence):
        return prompt
    return FLASH_QUIET_PROMPT_HEAD + prompt + FLASH_QUIET_PROMPT_TAIL


class MiniMaxH3FlashPipeline(MiniMaxH3Pipeline):
    _lofi_steps: frozenset[int] = frozenset()  # 0-based steps of the request at hand, set by `_before_denoise`
    _all_dense = False  # whether the request at hand has `FLASH_DENSE_FORWARDS` forwards, set by `__call__`
    _text_job = False  # whether the request at hand has no picture and no reference, set by `__call__`
    _sheet_job = False  # whether it has a picture reference that is no start or last picture, set by `__call__`
    _c2s = "off"  # the C2S mode (`C2S_ENV`) the request at hand runs, set by `__call__`
    _c2s_late = False  # mode full: whether the request at hand has its coarse stage, so its late forwards run local
    _c2s_sound_hold = False  # `C2S_SOUND_HOLD_ENV` for the request at hand: its sound waits for the full grid
    _start_prior = 0.0  # `FLASH_START_PRIOR_ENV` for the request at hand, 0 unless it has a start picture
    _c2s_host = None  # mode full: (`local_mask_key`, host mask, host counts) of the latest full-grid stage
    _c2s_held = None  # mode full: buffer shapes -> the mask's and the counts' device buffers, one pair per rung
    _c2s_bound = False  # mode full: whether the transformer holds a local routing from an earlier stage
    _c2s_warm: frozenset[int] = frozenset()  # mode full: the rungs whose local attention programs are compiled

    # A reference voice is encoded zero-padded to the fixed 604 hops, as the base pipeline does. Its own-length rows
    # (the authors' encode, commit 0ef5cfaa8ead) made Flash's voice clips unintelligible from the same noise (task
    # 2003: words understood 0 of 11 against 11 of 11 with the pad). `MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1` brings
    # the own-length rows back.
    @property
    def _reference_audio_pad_to_max_duration(self) -> bool:
        return os.environ.get(FLASH_VOICE_OWN_LENGTH_ENV, "").strip() != "1"

    # The vocoder's output is clamped to [-1, 1]; the voice form's waveform runs past it (task 2003: 51-113 samples at
    # full scale a clip), which is a flat-topped crackle. The clamp is left off in the decoder and the waveform is
    # scaled by its peak instead, `MINIMAX_H3_FLASH_AUDIO_LIMIT=off` gives the hard clamp back. Export sets the level.
    @property
    def _audio_limit(self) -> str:
        mode = os.environ.get(FLASH_AUDIO_LIMIT_ENV, "").strip().lower() or "scale"
        if mode not in FLASH_AUDIO_LIMIT_MODES:
            raise ValueError(f"{FLASH_AUDIO_LIMIT_ENV} is one of {FLASH_AUDIO_LIMIT_MODES}, got {mode!r}")
        return mode

    @contextlib.contextmanager
    def _clamp_left_off(self):
        """The audio decoder with the vocoder's clamp left off, put back as it was after: it is the base pipeline's
        too after `release`. Warm-up and trace capture run under it as well, so they build the graph that serves.
        Yields the limit mode and the level; both keys are read here, so a bad one fails at warm-up."""
        mode, level = self._audio_limit, self._audio_level
        decoder = self._prepare_audio_decoder()
        decoder.pre_clamp = mode != "off"
        try:
            yield mode, level
        finally:
            decoder.pre_clamp = False

    def _warm_audio_decode(self) -> None:
        with self._clamp_left_off():
            super()._warm_audio_decode()

    def _capture_audio(self, trace_audio: bool) -> None:
        with self._clamp_left_off():
            super()._capture_audio(trace_audio)

    # `MINIMAX_H3_FLASH_AUDIO_LEVEL=<dB, -60 to 0>` turns a louder clip down to that mean-square level after the limit.
    @property
    def _audio_level(self) -> float | None:
        raw = os.environ.get(FLASH_AUDIO_LEVEL_ENV, "").strip()
        if not raw:
            return None
        try:
            level = float(raw)
        except ValueError:
            level = float("nan")
        if not FLASH_AUDIO_LEVEL_MIN_DB <= level <= 0.0:
            raise ValueError(
                f"{FLASH_AUDIO_LEVEL_ENV} is a level in dB from {FLASH_AUDIO_LEVEL_MIN_DB:g} to 0, got {raw!r}"
            )
        return level

    def _decode_audio(self, audio_decoder, *args, **kwargs) -> torch.Tensor:
        with self._clamp_left_off() as (mode, level):
            waveform = super()._decode_audio(audio_decoder, *args, **kwargs)
        return level_waveform(limit_waveform(waveform, mode), level)

    # On the 4x8 mesh a reference voice's encoder runs unsharded unless `MINIMAX_H3_AUDIO_T_SHARD=1`. An encoder a
    # pipeline built with the other split before `adopt` or `release` is built again at its next use.
    _audio_t_shard_off_meshes = frozenset({(4, 8)})

    def __init__(self, *, flash_path: str | os.PathLike | None = None, **kwargs) -> None:
        if os.environ.get(_TRANSFORMER_FILE_ENV, "").strip():
            raise ValueError(f"Flash builds from its own folder: unset {_TRANSFORMER_FILE_ENV}")
        self._load_flash(kwargs.get("task", "t2va"), flash_path)
        for name, value, expected in (
            ("video_shift", kwargs.get("video_shift"), VIDEO_SHIFT),
            ("audio_shift", kwargs.get("audio_shift"), AUDIO_SHIFT),
        ):
            if value is not None and float(value) != expected:
                raise ValueError(f"Flash grids were distilled at {name} {expected:g}, got {value}")
        super().__init__(**kwargs)

    @classmethod
    def adopt(cls, pipeline: MiniMaxH3Pipeline, *, flash_path: str | os.PathLike | None = None) -> None:
        """Make a built H3 pipeline a Flash one in place, for a server that swaps models on a live pipeline. The
        caller then swaps the transformer as for any other weights switch: `_build_transformer`, `release_traces`,
        the load. A folder that cannot be read raises and leaves the pipeline's class as it was. `release` is the
        way back."""
        previous = pipeline.__class__
        pipeline.__class__ = cls
        try:
            pipeline._load_flash(pipeline.task, flash_path)
        except Exception:
            pipeline.__class__ = previous
            raise
        if previous is not cls:  # a second adopt (another Flash folder) keeps what the first one saved
            pipeline._adopted_from = previous, {name: getattr(pipeline, name) for name in _ADOPT_SAVES}
        pipeline.video_shift, pipeline.audio_shift = VIDEO_SHIFT, AUDIO_SHIFT
        # Flash builds from its folder: a single-file model's file, time table and step heads do not carry over.
        pipeline.transformer_file, pipeline.transformer_layout = None, "diffusers"
        pipeline._adaln_t_table = pipeline._pdd = pipeline._pdd_active = None
        # Flash's ladder has its table-floor and text rungs: without one served there, none of its requests reads it.
        pipeline.bucket_ladder = pipeline._ladder_with_floor_rungs(pipeline.bucket_ladder)

    def _table_floor_rungs(self) -> tuple[int, ...]:
        return _own_rungs(self, FLASH_TABLE_FLOOR_RUNGS)

    def _pixels(self, canvas: tuple[int, int]) -> tuple[int, int]:
        """A latent canvas (height, width) in pixels."""
        ratio = self.vae_config.spatial_compression_ratio
        return canvas[0] * ratio, canvas[1] * ratio

    def _balanced_pin_rows(self) -> frozenset[int]:
        if self.agmm_mode is not None or os.environ.get("MINIMAX_H3_AGMM_MODE"):
            return frozenset()
        return frozenset(rung // self.sp_factor for rung in _own_rungs(self, FLASH_BALANCED_RUNGS))

    def _one_canvas_rows(self) -> frozenset[int]:
        """The rows per device read as measured on `FLASH_BALANCED_CANVAS` alone: those pins' and the floor's."""
        floor = _own_rungs(self, FLASH_FLOOR_ONE_CANVAS_RUNGS)
        return self._balanced_pin_rows() | {rung // self.sp_factor for rung in floor}

    def _balanced_pins_at(self, rung: int, canvas: tuple[int, int]) -> bool:
        """Off only at a rung of `_one_canvas_rows`, on another canvas than the measured one or for a sheet job of
        `FLASH_DENSE_FORWARDS` forwards, so any other rung keeps one trace for every request."""
        if rung // self.sp_factor not in self._one_canvas_rows():
            return True
        return self._pixels(canvas) == FLASH_BALANCED_CANVAS and not (self._all_dense and self._sheet_job)

    def _table_key_request(self, rung: int, request: dict) -> dict | None:
        if rung // self.sp_factor not in self._one_canvas_rows():
            return None
        height, width = FLASH_TABLE_CANVAS
        return dict(request, height=height, width=width)

    def _own_ladder_rungs(self) -> tuple[int, ...]:
        return self._table_floor_rungs() + _own_rungs(self, FLASH_TEXT_RUNGS)

    def _request_ladder(
        self, keyframe_anchors: Sequence[str], seq_len: int, canvas: tuple[int, int] | None = None
    ) -> tuple[int, ...]:
        """The served rungs and, under the top one, the rungs of this request's kind alone: the table-floor rungs for
        first + last and for a reference job, whose pictures are references and not keyframes, the text rungs for a
        request without a keyframe that packs to their shortest length or more.
        Each was measured on clips of its kind only, so any other request keeps the rung it had, and so does a
        first + last one on a latent `canvas` (height, width) that `FLASH_NO_FLOOR_RUNGS` names."""
        floor, text = self._table_floor_rungs(), _own_rungs(self, FLASH_TEXT_RUNGS)
        reads_floor = self.task == "ref2va" or {"first", "last"} <= set(keyframe_anchors)
        own = floor if reads_floor else () if keyframe_anchors else text
        if canvas is not None and os.environ.get(FLOOR_EVERY_CANVAS_FLAG) != "1":
            no_floor = FLASH_NO_FLOOR_RUNGS.get(self._pixels(canvas), ())
            own = tuple(rung for rung in own if rung not in no_floor)
        skipped = set(floor + text) - {rung for rung in own if seq_len >= FLASH_TEXT_RUNG_MIN_TOKENS.get(rung, 0)}
        return tuple(rung for rung in self.bucket_ladder[:-1] if rung not in skipped) + self.bucket_ladder[-1:]

    @classmethod
    def release(cls, pipeline: MiniMaxH3Pipeline) -> None:
        """Undo `adopt`: the pipeline's class, shifts, transformer file and that file's tables are what they were,
        and Flash's own state is gone. The caller then swaps the transformer as after `adopt`."""
        previous, overwritten = pipeline._adopted_from
        for name in (*_FLASH_STATE, "_adopted_from"):
            delattr(pipeline, name)
        for name in _C2S_STATE:  # mode full's host mask, its device buffers and what it bound: set only once it ran
            vars(pipeline).pop(name, None)
        attention_minimax_h3.dispatch_record = None
        for name, value in overwritten.items():
            setattr(pipeline, name, value)
        pipeline.__class__ = previous
        if hasattr(pipeline, "_time_embedder_states"):
            # A HyperFlow adapter's fused embedders went with the transformer Flash replaced: the adapter fuses and
            # attaches them again on the transformer the caller builds next.
            pipeline._time_embedder_states = None

    def _load_flash(self, task: str, flash_path: str | os.PathLike | None) -> None:
        """What a Flash pipeline holds beside the base's state: its folder and layout."""
        if task not in FLASH_SUBFOLDERS:
            raise ValueError(f"task must be one of {sorted(FLASH_SUBFOLDERS)}, got {task!r}")
        subfolder = FLASH_SUBFOLDERS[task]
        flash_dir = resolve_flash_dir(subfolder, flash_path=flash_path)
        directory = flash_dir / subfolder
        config = json.loads((directory / "config.json").read_text())
        layout = MiniMaxH3FlashLayout.from_config(config)
        digest = hashlib.sha256(
            b"".join(
                (directory / name).read_bytes()
                for name in ("config.json", "diffusion_pytorch_model.safetensors.index.json")
                if (directory / name).is_file()
            )
        ).hexdigest()
        # Set together, after everything that can raise: a folder that cannot be read leaves the fields as they were.
        self.flash_subfolder, self.flash_dir, self._flash_config = subfolder, flash_dir, config
        self.flash_layout, self._flash_digest = layout, digest
        self._flash_time_embedding: MiniMaxH3FlashTimeEmbedding | None = None

    @classmethod
    def _base_partitions(cls, task: str) -> tuple[str, ...]:
        return ("text_encoder", "vae", "audio_vae")

    def contract(self, num_forwards: int) -> MiniMaxH3HyperFlow:
        if num_forwards not in FLASH_SIGMA_GRIDS:
            raise ValueError(f"Flash samples {sorted(FLASH_SIGMA_GRIDS)} forwards, got {num_forwards}")
        return MiniMaxH3HyperFlow(
            version="flash",
            gate=self.flash_layout.gate,
            sigmas=FLASH_SIGMA_GRIDS[num_forwards],
            video_shift=VIDEO_SHIFT,
            audio_shift=AUDIO_SHIFT,
        )

    def __call__(self, prompt: str, *, num_inference_steps: int | None = None, **kwargs):
        job_forwards = os.environ.get(FLASH_STEPS_JOB_ENV)
        if job_forwards and job_forwards not in ("4", "6"):
            raise ValueError(f"{FLASH_STEPS_JOB_ENV}={job_forwards!r}: expected 4 or 6")
        if job_forwards and not self._warming:
            num_inference_steps = int(job_forwards) + 1
        if num_inference_steps is None:
            num_inference_steps = FLASH_DEFAULT_FORWARDS + 1
        self._all_dense = num_inference_steps - 1 == FLASH_DENSE_FORWARDS
        self._text_job = all(kwargs.get(name) is None for name in ("image", "last_image", "references"))
        references = kwargs.get("references") or ()
        self._sheet_job = any(reference.kind == "image" and not reference.anchor for reference in references)
        self._c2s = "off" if self._warming else c2s_mode(os.environ)
        self._c2s_late = False
        if self._c2s != "off":
            # C2S runs on the 6-forward grid of a request with a voice whose pictures are start or last pictures.
            reason = None
            if num_inference_steps - 1 != FLASH_DEFAULT_FORWARDS:
                reason = f"it has {num_inference_steps - 1} forwards, not {FLASH_DEFAULT_FORWARDS}"
            elif not any(reference.kind == "audio" for reference in references):
                reason = "it has no voice reference"
            elif not all(reference.kind == "audio" or reference.anchor for reference in references):
                reason = "it has a reference that is no voice and no start or last picture"
            if reason:
                logger.info(
                    f"{C2S_ENV}={self._c2s} does not run for this request: {reason}; it runs as with the key off"
                )
                self._c2s = "off"
        self._c2s_sound_hold = self._c2s != "off" and c2s_sound_hold(os.environ)
        # Read for every call, so a worker begun with a bad value never serves. It runs for a start picture, alone or
        # with a last picture (whose own rows still end the clip on it).
        prior = start_prior(os.environ)
        self._start_prior = prior if kwargs.get("image") is not None and not self._warming else 0.0
        voices = [reference for reference in references if reference.kind == "audio"]
        if os.environ.get(FLASH_VOICE_WORDS_ENV, "").strip() == "1" and len(voices) == 1 and not self._warming:
            pitch = voice_pitch(voices[0].audio, voices[0].sample_rate or self.audio_sampling_rate)
            if pitch is not None:
                worded = voice_worded(prompt, FLASH_VOICE_WORDS[pitch >= FLASH_VOICE_SPLIT_HZ])
                logger.info(
                    f"{FLASH_VOICE_WORDS_ENV}: voice file at {pitch:.0f} Hz, prompt changed: {worded != prompt}"
                )
                prompt = worded
        if quiet_prompt(os.environ) and not references and not self._warming:
            quiet = quiet_worded(prompt, (kwargs.get("num_frames") or 124) / MINIMAX_H3_FPS)
            logger.info(f"{FLASH_QUIET_PROMPT_ENV}: prompt changed: {quiet != prompt}")
            prompt = quiet
        return super().__call__(prompt, num_inference_steps=num_inference_steps, **kwargs)

    def _denoise_and_decode(self, *, layout, video_rows, scheduler, num_latent_frames, **kwargs):
        """With `FLASH_START_PRIOR_ENV` the video of a job with a start picture starts as a still clip of the picture at
        sigma `1 - prior`, not as noise alone: each latent frame's noise takes that share of the picture's condition
        rows, and the first forward is told the sigma. Started from noise alone, about 1 clip in 10 left the
        picture's scene or its light within the first second (first + last: 3 of 12 dimmed until the last picture). Unset, the rows and the schedule are the request's.
        """
        prior = self._start_prior
        if prior:
            anchors = layout.num_condition_video_rows
            block = (len(video_rows) - anchors) // num_latent_frames  # the rows of one latent frame
            still = video_rows[:block].repeat(num_latent_frames, 1)
            video_rows = torch.cat([video_rows[:anchors], scheduler.scale_noise(still, prior, video_rows[anchors:])])
            sigmas = scheduler.sigmas.clone()
            sigmas[0] = 1.0 - prior
            scheduler.set_timesteps(sigmas=sigmas)
            logger.info(f"{FLASH_START_PRIOR_ENV}={prior}: the video starts on sigmas {scheduler.sigmas.tolist()}")
        return super()._denoise_and_decode(
            layout=layout,
            video_rows=video_rows,
            scheduler=scheduler,
            num_latent_frames=num_latent_frames,
            **kwargs,
        )

    def _lowres_stage(self, *request: int) -> tuple[int, int, int] | str | None:
        if self._c2s != "off":
            size = coarse_size(*request[2:])
            # Mode full's late local attention follows its coarse stage only: with no coarse grid every forward is dense.
            self._c2s_late = self._c2s == "full" and size is not None
            return (C2S_COARSE_FORWARDS, *size) if size else f"{C2S_ENV} has no coarse grid for this latent"
        # Only a text job: with first + last pictures the smaller first forward made sign edges swim. Of 4 forwards,
        # or of 6 under its own key.
        six = request[0] == FLASH_DEFAULT_FORWARDS and os.environ.get(FLASH_LOWRES_6_ENV) == "1"
        return super()._lowres_stage(*request) if (self._all_dense or six) and self._text_job else None

    def _lowres_keyed(self) -> bool:
        return self._c2s != "off" or super()._lowres_keyed()

    def _lowres_noise_rows(self, rows: torch.Tensor, *video_shape) -> torch.Tensor:
        if self._c2s != "off":
            return c2s_noise_rows(rows, *video_shape)
        return super()._lowres_noise_rows(rows, *video_shape)

    def _lowres_window(self, scheduler: MiniMaxH3Scheduler, steps: int) -> MiniMaxH3Scheduler:
        if self._c2s == "off":
            return super()._lowres_window(scheduler, steps)
        part = coarse_window(scheduler, steps, C2S_RATIO[0] / C2S_RATIO[1])
        logger.info(
            f"C2S coarse stage: {steps} forwards on video sigmas {part.sigmas.tolist()} of the coarse grid "
            f"(full grid {scheduler.sigmas[: steps + 1].tolist()}); the audio schedule is unchanged"
        )
        return part

    def _lowres_handoff(
        self, lowres_rows: torch.Tensor, noise_rows: torch.Tensor, sigma: float, video_shape: tuple, last: bool
    ) -> torch.Tensor:
        if self._c2s == "off":
            return super()._lowres_handoff(lowres_rows, noise_rows, sigma, video_shape, last)
        logger.info(f"C2S: the video returns to the full grid at sigma {sigma} with the start noise's high band")
        return c2s_restore_rows(lowres_rows, noise_rows, sigma, *video_shape)

    def _denoise_lowres(self, transformer, layout, prompt_embeds, video_rows, audio_rows, *args, stage, **kwargs):
        """With `C2S_SOUND_HOLD_ENV` the sound of a C2S request waits for the full grid. The coarse stage runs as it
        does without the key, so its picture is the same; the sound it stepped beside the coarse picture is dropped,
        and the full-size forwards step the start noise on the audio grid of their own count."""
        hold = self._c2s_sound_hold and isinstance(stage, tuple)
        start = audio_rows.clone() if hold else None
        video_rows, audio_rows, scheduler, audio_scheduler = super()._denoise_lowres(
            transformer, layout, prompt_embeds, video_rows, audio_rows, *args, stage=stage, **kwargs
        )
        if not hold:
            return video_rows, audio_rows, scheduler, audio_scheduler
        forwards = len(scheduler.timesteps)
        held = MiniMaxH3Scheduler(shift=self.audio_shift)
        held.set_timesteps(sigmas=self.contract(forwards).modality_sigmas(self.audio_shift))
        logger.info(
            f"{C2S_SOUND_HOLD_ENV}: the sound starts on the full grid, {forwards} forwards on audio sigmas "
            f"{held.sigmas.tolist()}, not on the request's from {float(audio_scheduler.sigmas[0]):.4f}"
        )
        return video_rows, start, scheduler, held

    def _is_sol_dense_step(self, step: int, first_stage: bool = False, **kwargs) -> bool:
        if self._all_dense and self._sol_schedule is not None:
            return True
        return super()._is_sol_dense_step(step, first_stage, **kwargs)

    def _before_denoise(self, rung: int, canvas: tuple[int, int] | None, steps: int) -> None:
        super()._before_denoise(rung, canvas, steps)
        if self._c2s_late != (attention_minimax_h3.dispatch_record is not None):
            attention_minimax_h3.dispatch_record = [] if self._c2s_late else None
        self._lofi_steps = lofi_steps(
            os.environ.get(SDPA_LOFI_FORWARDS_FLAG),
            _own_rungs(self, FLASH_LOFI_RUNGS),
            rung,
            canvas and self._pixels(canvas),
            steps,
            self._warming,
        )

    def _tile_layout(self) -> bool:
        return self._c2s_late

    def _tile_warm(self, geometry) -> bool:
        """Mode `full`: the local attention's programs are not the dense ones, and its routing is a trace key of its
        own. The first full-grid stage at a rung compiles them untraced, as a cold rung does, before `block_stack`
        captures that key."""
        return not self._c2s_late or geometry is None or geometry.padded_len in self._c2s_warm

    def _tile_stage(self, transformer, geometry, traced: bool) -> None:
        """Mode `full`: bind the late local attention's block mask for a full-grid stage, unbind it for any other.

        The mask depends only on the geometry, so the host form of the latest geometry is kept. It is written to the
        device again at every stage, into the one buffer pair of its rung: a buffer written once could have been
        overwritten by a trace replay (see `StateTensor`), and a pair or a trace per prompt length would never be
        freed.
        """
        if not self._c2s_late or geometry is None:
            if self._c2s_bound:  # a coarse stage, or a request with the mode off after one with it on
                transformer.set_local_routing(None)
                self._c2s_bound = False
            return
        radius = local_radius(geometry.video_grid)
        key = local_mask_key(geometry, radius)
        if self._c2s_host is None or self._c2s_host[0] != key:
            mask = local_block_mask(geometry, radius)
            heads = self.transformer_config["num_attention_heads"] // self.tp_factor
            self._c2s_host = (key, *local_device_tensors(mask, geometry.valid_counts, self.sp_factor, heads))
            stats = local_mask_stats(geometry, mask)
            self._log(f"C2S local window: tile radius {radius} (rows, columns) in every frame: {stats}")
        _key, mask, counts = self._c2s_host
        shapes = (tuple(mask.shape), tuple(counts.shape))  # set by the rung alone, so it is the trace key too
        if self._c2s_held is None:
            self._c2s_held = {}
        mask_state, counts_state = self._c2s_held.setdefault(shapes, (StateTensor(), StateTensor()))
        for state, host, axes in ((mask_state, mask, [self.sp_axis, None, None, None]), (counts_state, counts, None)):
            on_device = from_torch(
                host, device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=axes
            )
            state.update(on_device, traced=traced)
        transformer.set_local_routing({"block_mask": mask_state.value, "block_counts": counts_state.value}, shapes)
        self._c2s_bound = True
        self._c2s_warm |= {geometry.padded_len}
        self._log(
            f"C2S full-grid stage at rung {geometry.padded_len}: local attention bound ({'traced' if traced else 'untraced'})"
        )

    def _before_step(self, transformer, step: int) -> None:
        super()._before_step(transformer, step)
        # Every forward sets it, so a request after a LoFi forward is back at the built value.
        transformer.set_sdpa_matmul_fidelity(ttnn.MathFidelity.LoFi if step in self._lofi_steps else None)

    def _read_config(self, subfolder: str) -> dict:
        if subfolder != self.transformer_subfolder:
            return super()._read_config(subfolder)
        config = {k: v for k, v in self._flash_config.items() if not k.startswith("_")}
        return self.flash_layout.base_config(config)

    def _partition_dir(self, subfolder: str) -> Path:
        if subfolder == self.transformer_subfolder:
            return self.flash_dir / self.flash_subfolder
        return super()._partition_dir(subfolder)

    def _read_safetensors(self, subfolder: str) -> dict[str, torch.Tensor]:
        state = super()._read_safetensors(subfolder)
        if subfolder != self.transformer_subfolder:
            return state
        logger.info(
            f"flash {self.flash_subfolder}: factored linears densified, blocks "
            f"{list(self.flash_layout.dropped_blocks)} dropped ({len(self.flash_layout.kept_blocks)} kept), "
            f"time_embed_dim {self.flash_layout.time_embed_dim} -> {self.flash_layout.padded_time_embed_dim}"
        )
        return flash_state_to_base(state, self.flash_layout)

    def _dit_weight_mode(self) -> str:
        return f"{super()._dit_weight_mode()}_flash_{self.flash_subfolder}_{self._flash_digest[:12]}"

    def _lowres_weights(self) -> str:
        """Flash's own name in the tables of per-weights defaults: the plain model's rows are not Flash's."""
        return self._flash_digest

    def _timestep_rows(
        self, timestep: torch.Tensor, endpoint: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if endpoint is None:
            raise ValueError("Flash has no single-time mode: every step needs its endpoints")
        if self._flash_time_embedding is None:
            # Read from the checkpoint and not from the converted cache, so it is there on a cache hit too.
            keys = [prefix + key for prefix in HYPERFLOW_HOST_PREFIXES for key in _TIME_EMBEDDER_KEYS]
            stored = self._read_checkpoint_tensors(keys)
            time, endpoint_time = ({k: stored[p + k] for k in _TIME_EMBEDDER_KEYS} for p in HYPERFLOW_HOST_PREFIXES)
            self._flash_time_embedding = MiniMaxH3FlashTimeEmbedding(
                time=time,
                endpoint=endpoint_time,
                gate=self.flash_layout.gate,
                width=self.flash_layout.padded_time_embed_dim,
                freq_dim=int(self._flash_config["freq_dim"]),
            )
        return self._flash_time_embedding(timestep, endpoint), None

    def _build_schedulers(self, num_inference_steps: int) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler]:
        if self._warming:
            return super()._build_schedulers(num_inference_steps)
        contract = self.contract(int(num_inference_steps) - 1)
        scheduler = MiniMaxH3Scheduler(shift=self.video_shift)
        audio_scheduler = MiniMaxH3Scheduler(shift=self.audio_shift)
        scheduler.set_timesteps(sigmas=contract.modality_sigmas(self.video_shift))
        audio_scheduler.set_timesteps(sigmas=contract.modality_sigmas(self.audio_shift))
        return scheduler, audio_scheduler

    def _step_endpoints(
        self, scheduler: MiniMaxH3Scheduler, audio_scheduler: MiniMaxH3Scheduler
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hyperflow = self.contract(FLASH_DEFAULT_FORWARDS)  # the endpoint rule is the same on every grid
        # The video's last low-res forward is asked for its own interval of the grid: only its step lands on clean.
        return hyperflow.endpoints(scheduler.grid_sigmas), hyperflow.endpoints(audio_scheduler.sigmas)


__all__ = [
    "FLASH_DEFAULT_FORWARDS",
    "FLASH_PATH_ENV",
    "FLASH_SIGMA_GRIDS",
    "FLASH_STEPS_JOB_ENV",
    "FLASH_SUBFOLDERS",
    "MiniMaxH3FlashLayout",
    "MiniMaxH3FlashPipeline",
    "MiniMaxH3FlashTimeEmbedding",
    "compact_blocks",
    "densify_lowrank",
    "flash_state_to_base",
    "pad_time_embed_dim",
    "resolve_flash_dir",
]
