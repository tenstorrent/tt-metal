# SPDX-License-Identifier: Apache-2.0
"""Image input errors -> 4xx, never 500 (coordinator Q4.3, OpenRouter): vLLM 0.33 maps every image error it raises
itself to 400/422, but these reach the API as 500 (tools/image_error_probe.py, sync + async paths):
  - upstream image host answers 5xx / 408 / 429, connection refused, DNS failure, timeout, truncated body: vLLM keeps
    them as "transient" after its own fetch retries -> here 422 (the client's URL is not fetchable right now)
  - PIL DecompressionBombError (image > 2 x 178.9 MP) -> 400
  - file:// URL without --allowed-local-media-path (RuntimeError) -> 400
  - non-base64 data: URL (vLLM NotImplementedError "Only base64 data URLs are supported" -> 501) -> 400
  - a request whose own mm_processor_kwargs (max_pixels / size / min_pixels ...) override the server cap produces an
    image larger than the device encoder's biggest warmed bucket; the engine would raise during prefill and DIE (every
    request fails): rejected here with 400 by the per-image token count after processing (QWEN4_VENC_MAX_TOKENS, 8192)
install() must run in the API server process (where requests are parsed) BEFORE the renderer is built (its async
wrapper binds _process_multimodal at construction): call it from the vLLM general-plugin hook (loads at startup).
Idempotent. Covers chat (OpenAI + Anthropic) since all go through MediaConnector / ImageMediaIO."""

_installed = False


def install():
    global _installed
    if _installed:
        return
    from PIL import Image

    from vllm.exceptions import VLLMClientError, VLLMUnprocessableEntityError, VLLMValidationError
    from vllm.multimodal.media import connector as C
    from vllm.multimodal.media import image as I  # noqa: E741

    orig_wrap = C._wrap_media_fetch_error

    def wrap(url, exc):
        w = orig_wrap(url, exc)
        if isinstance(w, VLLMClientError) or isinstance(exc, (MemoryError, VLLMClientError)):
            return w
        # retries are done when we get here (vllm.connections retries transient errors before raising)
        return VLLMUnprocessableEntityError(
            f"Failed to fetch media from URL: {type(exc).__name__}: {str(exc)[:200]}", parameter="image_url", value=url)

    C._wrap_media_fetch_error = wrap

    orig_file = C.MediaConnector._load_file_url

    def load_file_url(self, url_spec, media_io):
        try:
            return orig_file(self, url_spec, media_io)
        except RuntimeError as e:
            raise VLLMValidationError(str(e), parameter="image_url") from e

    C.MediaConnector._load_file_url = load_file_url

    orig_data = C.MediaConnector._load_data_url

    def load_data_url(self, url, media_io):
        try:
            return orig_data(self, url, media_io)
        except NotImplementedError as e:  # non-base64 data: URL (data:image/png,<urlencoded>, ;utf8): vLLM -> 501
            raise VLLMValidationError(f"Unsupported data URL: {e}", parameter="image_url") from e

    C.MediaConnector._load_data_url = load_data_url

    orig_load = I.ImageMediaIO.load_bytes

    def load_bytes(self, data):
        try:
            return orig_load(self, data)
        except Image.DecompressionBombError as e:
            raise VLLMValidationError(f"Image too large: {e}", parameter="image_url") from e

    I.ImageMediaIO.load_bytes = load_bytes

    import os

    from vllm.renderers.base import BaseRenderer

    cap = int(os.environ.get("QWEN4_VENC_MAX_TOKENS", "8192"))
    orig_pm = BaseRenderer._process_multimodal

    def process_multimodal(self, *args, **kw):
        out = orig_pm(self, *args, **kw)
        for mod, ranges in (out.get("mm_placeholders") or {}).items():
            for i, r in enumerate(ranges):
                n = r.get_num_embeds()
                if mod == "video":  # the encoder takes a video one temporal group at a time: the cap is per group
                    n = _video_group_tokens(out, i)
                    if n is None:
                        continue
                if n > cap:
                    raise VLLMValidationError(
                        f"{mod} {i} is {n} tokens after processing; this server accepts at most {cap} per {mod} "
                        f"(do not raise max_pixels / size above the server's limits)", parameter="mm_processor_kwargs")
        return out

    def _video_group_tokens(out, i):
        try:
            g = out["mm_kwargs"]["video"][i]["video_grid_thw"].data
            return int(g.reshape(-1)[1]) * int(g.reshape(-1)[2]) // 4
        except Exception:  # noqa: BLE001  (layout differs: no per-group check)
            return None

    BaseRenderer._process_multimodal = process_multimodal
    _install_video_decode_fit()
    _installed = True


def _install_video_decode_fit():
    """QWEN4_VIDEO_DECODE_FIT (default 0.9): the Qwen3-VL video loader samples 2 fps (<= 768 frames) and decodes every
    sampled frame at the source resolution, so a 720p video over ~2:09 (1080p over ~58 s) exceeds
    VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES and gets a 400. Thin the sampled frames uniformly (even count) so that
    frames * W * H * 3 <= FIT * limit (the rest stays for images in the same request). Timestamps follow the frames
    actually read. The frames are resized to the same token budget afterwards, so fewer, larger frames."""
    import logging
    import os

    import numpy as np

    frac = float(os.environ.get("QWEN4_VIDEO_DECODE_FIT", "0.9"))
    if frac <= 0:
        return
    try:
        import cv2
        from vllm import envs
        from vllm.multimodal import video as Vmod

        QB = Vmod.Qwen3VLVideoBackend
        orig = QB.read_frames.__func__
    except Exception as e:  # noqa: BLE001  (vLLM layout differs: keep stock behaviour)
        logging.getLogger(__name__).warning("qwen4 video decode fit not installed: %r", e)
        return
    log = logging.getLogger(__name__)

    def read_frames(cls, cap, frame_idx, total_frames_num, *, frame_recovery=False):
        lim = envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        uniq = sorted(set(frame_idx))
        if lim > 0 and w > 0 and h > 0:
            fit = int(lim * frac) // (w * h * 3)
            fit -= fit % 2
            if len(uniq) > fit >= 4:
                sel = np.linspace(0, len(uniq) - 1, fit).round().astype(int)
                log.info("qwen4 video decode fit: %d -> %d frames (%dx%d, budget %.0f MB)", len(uniq), fit, w, h,
                         lim * frac / 1e6)  # fmt: skip
                frame_idx = [uniq[i] for i in sel]
        return orig(cls, cap, frame_idx, total_frames_num, frame_recovery=frame_recovery)

    QB.read_frames = classmethod(read_frames)
