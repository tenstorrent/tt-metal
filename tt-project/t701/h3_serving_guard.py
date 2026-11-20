# sulphur's H3 audio trace guard, copied unchanged from ltx-server 84a47672f7b1 ltx_server/worker.py
# lines 1231-1456 (_h3_device_state .. _h3_guard_audio_trace). build_h3_pipeline installs it on every
# build (worker.py:742). FastH3's A/B drivers (t701, t702) call _h3_guard_audio_trace(pipeline) right after
# create_pipeline, as the worker does: without it the audio trace captured at the first clip is replayed
# over buffers a later clip of another mode or length allocated (fl2v after t2v: 'video conditioning rows
# changed'), and a length switch raises 'audio CCL is not prepared for this decoder/shape' (FastH3 #704).
# Only this header and the three imports are ours.
import contextlib
import time


def _h3_device_state(pipeline):
    """What a job adds on the device that a captured trace does not know of: compiled programs, and bound
    rung buckets (a cold rung binds its _BucketState buffers)."""
    mesh = getattr(pipeline, "mesh_device", None)
    count = getattr(mesh, "num_program_cache_entries", None)
    return (count() if count else None, len(getattr(pipeline, "_buckets", None) or ()))


def _h3_allocated(pipeline):
    """Device memory in use (bytes allocated per DRAM and L1 bank): a buffer a job keeps that the audio trace's
    capture did not see shows here, compiled or not. Totals only: where same-shape jobs
    place their buffers shifts after each capture, the total does not."""
    try:
        import ttnn
        return tuple(ttnn.get_memory_view(pipeline.mesh_device, getattr(ttnn.BufferType, kind))
                     .total_bytes_allocated_per_bank for kind in ("DRAM", "L1"))
    except Exception:
        return None


def _h3_track_job_shape(pipeline) -> None:
    """Keep the shape of the job being encoded: the padded prompt embedding, the keyframe count and the
    reference kinds. Two jobs that differ here bind different buffers even when neither compiles."""
    encode = getattr(pipeline, "encode_prompt", None)
    if encode is None or getattr(encode, "_h3_tracks_shape", False):
        return

    def tracked(*args, **kwargs):
        out = encode(*args, **kwargs)
        first = out[0] if isinstance(out, tuple) else out
        pipeline._h3_job_shape = (tuple(getattr(first, "shape", ())), len(kwargs.get("keyframes") or ()),
                                  tuple(getattr(r, "kind", "?") for r in kwargs.get("references") or ()))
        return out
    tracked._h3_tracks_shape = True
    pipeline.encode_prompt = tracked


class _h3_keep_vocoder_state:
    """The vocoder's lazily built device state a capture needs (its tail masks and prepared CCL records), as the
    guard's untraced decodes left it. Its release_trace drops both, though the masks an eager decode computed
    stay valid as long as they stay allocated. save() after an untraced decode; restore() after
    the guard's release puts back what is missing and says whether every kept mask is still allocated on the
    same vocoder. A CCL record whose pairs were since replaced is dropped by the tree itself
    (audio_buffers_current), which then warms eagerly before its capture, as with no record."""

    def __init__(self, pipeline):
        self.pipeline, self.owner, self.masks, self.ccl = pipeline, None, {}, {}

    def _vocoder(self):
        voc = getattr(getattr(self.pipeline, "_audio_decoder", None), "decoder", None)
        if isinstance(getattr(voc, "_tpad_mask_cache", None), dict) and \
                isinstance(getattr(voc, "_prepared_audio_ccl", None), dict):
            return voc
        return None

    def save(self) -> None:
        voc = self._vocoder()
        if voc is not self.owner:
            self.owner, self.masks, self.ccl = voc, {}, {}
        if voc is not None:
            self.masks.update(voc._tpad_mask_cache)
            self.ccl.update(voc._prepared_audio_ccl)

    def restore(self) -> bool:
        voc = self._vocoder()
        if voc is None or voc is not self.owner or not self.masks or \
                not all(_h3_allocated_value(v) for v in self.masks.values()):
            self.owner, self.masks, self.ccl = None, {}, {}
            return False
        for k, v in self.masks.items():
            voc._tpad_mask_cache.setdefault(k, v)
        for k, v in self.ccl.items():
            voc._prepared_audio_ccl.setdefault(k, v)
        return True


def _h3_allocated_value(value) -> bool:
    """Whether a cached device value (a tensor, or a tuple or list of them) is still allocated."""
    if isinstance(value, (tuple, list)):
        return all(_h3_allocated_value(v) for v in value)
    check = getattr(value, "is_allocated", None)
    return bool(check()) if callable(check) else True


def _h3_clock() -> float:
    return time.perf_counter()


def _h3_guard_audio_trace(pipeline) -> None:
    """Drop the audio trace before a decode that would replay it over programs or buffers made since it
    was captured. A served shape spans several denoise rungs (prompts up to 3008 tokens, fl2v keyframes,
    1-9 reference images and video/audio references) and h3_shape_warm compiles a few; on a 4x8 mesh
    (trace_denoise off) the tree releases no trace at a cold rung, so the first job there would bind
    buffers and compile programs under the live audio trace, which tt-metal warns may corrupt its replay.
    Warming every reachable rung instead does not fit a cold load: ref2va's caps reach nearly the whole
    17-rung ladder. A job that compiles nothing can still keep buffers under the trace: a one-reference clip
    after a two-reference warm capture compiled nothing, replayed, and every later clip came out as noise. So
    the trace is also dropped when the job's shape (_h3_track_job_shape) differs from the traced decode it was
    captured or last replayed at. A job matching it replays as before; any other pays one audio capture (about
    1.6 s), logged as PERF|audio_trace_release. So does a job whose device memory in use at entry moved since
    the last traced decode's entry (changed=memory): after the long-prompt warm-up the first clips compile
    nothing, so the warm's trace was replayed over new buffers and came out grey or striped, while a clip with
    unchanged memory was clean. The release costs only the clips whose memory moved. The memory compared is
    the one the last traced decode left, taken after it: a capture keeps the trace's own buffers, so memory
    before it never matches the next clip, and every second ref2v clip after a ref2va warm (which captures
    nothing) would drop its trace.
    Untraced decodes leave the reference as it is. Installed once per pipeline.
    The trace captures with no prep run, and dropping it also drops the vocoder's lazily built tail masks, so a
    capture at a length no untraced decode has built since the last drop writes them under the capture and
    TT_FATALs ('Writes are not supported during trace capture'). Such a decode runs untraced, keeping its CCL
    pairs, and the next one at that length captures.
    The masks and prepared CCL records an untraced decode built are kept here and put back after the guard's
    own release (_h3_keep_vocoder_state): they are computed eagerly, stay allocated, and the tree re-checks the
    CCL records against its live pairs, so the first clip after a drop may capture instead of decoding untraced
    and capturing on the next clip. An untraced decode takes about 0.4 s and a capture about 1.7 s. Where the
    decoder's state is not reachable, or a mask was freed (an eviction), a drop forgets the built lengths as
    before; without the kept state every mode switch in mixed traffic would make the next clip capture again.
    A capture is not always cheaper than the decode it replaces: in steady mixed t2v / fl2v traffic every mode
    switch drops the trace, and a t2v clip that captures runs about 1 s longer than one decoded untraced. So the
    guard times each way per job kind (keyframes, references and length, the prompt bucket left out) and, after
    a drop, decodes the way it measured cheaper: one capture and one untraced decode per kind are tried first,
    the lowest time of each is kept, and the capture wins a tie. The untraced way serves only the first clip of
    a kind after a drop: the next clip of that kind in a row captures and later ones replay, so steady
    same-mode traffic keeps the audio replay (a warm's slow first capture would otherwise leave every steady
    clip untraced)."""
    decode = getattr(pipeline, "_decode_audio", None)
    release = getattr(pipeline, "release_traces", None)
    if decode is None or release is None or getattr(decode, "_h3_guarded", False):
        return
    _h3_track_job_shape(pipeline)
    seen = [None, None]           # (programs, shape, length) and memory after the last traced decode
    built = set()                 # audio lengths an untraced decode built the lazy device state for since a drop
    kept = _h3_keep_vocoder_state(pipeline)
    cost = {}                     # (job kind, length) -> {"capture": s, "untraced": s}, the lowest of each seen
    cheap = [None]                # the job kind the last decode served untraced as the cheaper way, else None

    def kind(latents):
        shape = getattr(pipeline, "_h3_job_shape", None)
        return (shape[1:] if shape else None, latents)

    def timed(way, key, run):
        start = _h3_clock()
        out = run()
        spent = _h3_clock() - start
        seen_ways = cost.setdefault(key, {})
        seen_ways[way] = min(spent, seen_ways.get(way, spent))
        return out

    def capture_is_cheaper(key):
        ways = cost.get(key, {})
        if "capture" not in ways or kept._vocoder() is None:      # no kept state: the old rule, capture next
            return True
        return "untraced" in ways and ways["capture"] <= ways["untraced"]    # one untraced try per kind

    def state(latents):
        return (_h3_device_state(pipeline), getattr(pipeline, "_h3_job_shape", None), latents)

    def untraced(*args, **kwargs):
        own = vars(pipeline).get("_audio_ccl_transient")
        pipeline.trace_audio = False
        if callable(getattr(pipeline, "_audio_ccl_transient", None)):
            pipeline._audio_ccl_transient = contextlib.nullcontext      # keep the pairs the capture will use
        try:
            return decode(*args, **kwargs)
        finally:
            pipeline.trace_audio = True
            if own is not None:
                pipeline._audio_ccl_transient = own
            else:
                vars(pipeline).pop("_audio_ccl_transient", None)

    def guarded(*args, **kwargs):
        traced = getattr(pipeline, "trace_audio", True)
        # the clip's audio length: an in-process length switch (hotswap.h3_length_switch) changes only this
        latents = kwargs.get("num_audio_latents", args[2] if len(args) > 2 else None)
        if traced and seen[0] is not None:
            memory = _h3_allocated(pipeline)
            changed = [n for n, a, b in zip(("programs", "shape", "length"), state(latents), seen[0]) if a != b]
            if changed or memory != seen[1]:
                why = "+".join(changed) if changed else f"memory was={seen[1]} now={memory}"
                print(f"PERF|audio_trace_release changed={why}", flush=True)
                release()
                seen[:] = [None, None]
                if not kept.restore():
                    built.clear()
        if not traced and seen[0] is not None:
            # an untraced decode under a captured audio trace raises in ltx-rt's vocoder ('release audio traces
            # before eager warmup'): an in-process turn to an unwarmed length warms with trace_audio off after the
            # first clip captured, and would crash the worker. Drop the trace here, so the next traced decode
            # captures afresh
            print("PERF|audio_trace_release changed=untraced", flush=True)
            release()
            seen[:] = [None, None]
            if not kept.restore():
                built.clear()
        key = kind(latents)
        again, cheap[0] = cheap[0] == key, None
        if traced and seen[0] is None and latents not in built:
            print(f"PERF|audio_trace_untraced length={latents}", flush=True)
            out = untraced(*args, **kwargs)
            built.add(latents)
            kept.save()
            return out
        if traced and seen[0] is None:
            if not again and not capture_is_cheaper(key):
                ways = cost[key]
                print(f"PERF|audio_trace_untraced length={latents} "
                      f"{'cheaper' if 'untraced' in ways else 'try'} capture={ways['capture']:.2f}s "
                      f"untraced={ways.get('untraced', float('nan')):.2f}s", flush=True)
                out = timed("untraced", key, lambda: untraced(*args, **kwargs))
                kept.save()
                cheap[0] = key
                return out
            out = timed("capture", key, lambda: decode(*args, **kwargs))
        elif traced:
            out = decode(*args, **kwargs)
        else:
            out = timed("untraced", key, lambda: decode(*args, **kwargs))      # a warm's eager gen counts
        if traced:
            seen[:] = [state(latents), _h3_allocated(pipeline)]
        else:
            built.add(latents)
            kept.save()
        return out
    guarded._h3_guarded = True
    pipeline._decode_audio = guarded
