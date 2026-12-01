#!/usr/bin/env python
"""Sigma lists of the 10Eros-Max two-pass ComfyUI workflow (task 1094).

Own re-implementation of the few ComfyUI functions that build the lists.
Nothing from ComfyUI is imported or executed; the source was only read as text.
Each function names the ComfyUI file and function it follows.

ComfyUI commit: 3b9177116cf537d4b31b5d09662743767dc60fa6 (master, 2026-12-01)

Run: python_env/bin/python tt-project/t1094/sigmas1094.py
"""

import torch

COMFY_SHA = "3b9177116cf537d4b31b5d09662743767dc60fa6"

# Workflow values (H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json)
SHIFT_VIDEO = 12.0  # MiniMaxH3SigmaShift node 38, widget 1 (shift_video)
SHIFT_AUDIO = 3.0  # MiniMaxH3SigmaShift node 38, widget 2 (shift_audio)
PASS1 = ("simple", 8, 1.0)  # BasicScheduler node 24
PASS2 = ("linear_quadratic", 3, 0.3)  # BasicScheduler node 102

# Values recorded earlier, to compare against.
REC_P1_VIDEO = [1, 0.9882, 0.973, 0.9524, 0.9231, 0.878, 0.8, 0.6316, 0]
REC_P1_AUDIO = [1, 0.9546, 0.9, 0.8333, 0.75, 0.6429, 0.5, 0.3, 0]
REC_P2_FULL = [1, 0.995, 0.99, 0.985, 0.98, 0.975, 0.932, 0.813, 0.618, 0.347, 0]
REC_P2_VIDEO = [0.813, 0.618, 0.347, 0]


def time_snr_shift(alpha, t):
    # comfy/model_sampling.py: time_snr_shift
    if alpha == 1.0:
        return t
    return alpha * t / (1 + (alpha - 1) * t)


def flow_sigma_table(shift, timesteps=1000, multiplier=1000):
    # comfy/model_sampling.py: ModelSamplingDiscreteFlow.set_parameters + .sigma
    # (ModelSamplingAV.set_parameters passes shift=shift_video to it)
    ts = (torch.arange(1, timesteps + 1, 1) / timesteps) * multiplier
    return time_snr_shift(shift, ts / multiplier)


def simple_scheduler(table, steps):
    # comfy/samplers.py: simple_scheduler
    sigs = []
    ss = len(table) / steps
    for x in range(steps):
        sigs += [float(table[-(1 + int(x * ss))])]
    sigs += [0.0]
    return torch.FloatTensor(sigs)


def linear_quadratic_schedule(table, steps, threshold_noise=0.025, linear_steps=None):
    # comfy/samplers.py: linear_quadratic_schedule
    # The shift enters only through sigma_max = table[-1], which is 1.0.
    if steps == 1:
        sigma_schedule = [1.0, 0.0]
    else:
        if linear_steps is None:
            linear_steps = steps // 2
        linear_sigma_schedule = [i * threshold_noise / linear_steps for i in range(linear_steps)]
        threshold_noise_step_diff = linear_steps - threshold_noise * steps
        quadratic_steps = steps - linear_steps
        quadratic_coef = threshold_noise_step_diff / (linear_steps * quadratic_steps**2)
        linear_coef = threshold_noise / linear_steps - 2 * threshold_noise_step_diff / (quadratic_steps**2)
        const = quadratic_coef * (linear_steps**2)
        quadratic_sigma_schedule = [
            quadratic_coef * (i**2) + linear_coef * i + const for i in range(linear_steps, steps)
        ]
        sigma_schedule = linear_sigma_schedule + quadratic_sigma_schedule + [1.0]
        sigma_schedule = [1.0 - x for x in sigma_schedule]
    return torch.FloatTensor(sigma_schedule) * table[-1]


SCHEDULERS = {"simple": simple_scheduler, "linear_quadratic": linear_quadratic_schedule}


def basic_scheduler(table, scheduler, steps, denoise):
    # comfy_extras/nodes_custom_sampler.py: BasicScheduler.execute
    # Returns (list the sampler gets, full list before the cut, total_steps).
    total_steps = steps
    if denoise < 1.0:
        if denoise <= 0.0:
            return torch.FloatTensor([]), torch.FloatTensor([]), 0
        total_steps = int(steps / denoise)
    full = SCHEDULERS[scheduler](table, total_steps)
    return full[-(steps + 1) :], full, total_steps


def time_shift_sigma(sigma, from_shift, to_shift):
    # comfy/ldm/minimax/model.py: time_shift_sigma
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def audio_sigmas(video_sigmas):
    # comfy/ldm/minimax/model.py: MiniMaxH3Model.forward / ._forward
    #   sigma_v = (timestep / 1000).float().clamp(min=1e-6); timestep = sigma * 1000
    #   sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
    # The model is never called at the closing sigma 0; its audio value is 0.
    out = []
    for s in video_sigmas:
        if float(s) == 0.0:
            out.append(0.0)
            continue
        sigma_v = ((s * 1000.0) / 1000.0).float().clamp(min=1e-6)
        out.append(float(time_shift_sigma(sigma_v, SHIFT_VIDEO, SHIFT_AUDIO)))
    return torch.FloatTensor(out)


def audio_sigmas_f64(video_sigmas):
    # Same formula in float64, to show how much of the last digit is float32 rounding.
    return [0.0 if float(s) == 0.0 else time_shift_sigma(float(s), SHIFT_VIDEO, SHIFT_AUDIO) for s in video_sigmas]


def pdd_grid(n, flow_shift):
    # comfy/ldm/minimax/model.py: pdd_grid
    return [float(time_shift_sigma(k / n, 1.0, flow_shift)) for k in range(n, -1, -1)]


def pdd_heads(sample_sigmas, n):
    # comfy/ldm/minimax/model.py: FinalLayer.forward (only when the checkpoint has n > 1 stacked heads)
    grid = pdd_grid(n, SHIFT_VIDEO)
    spans = []
    for i in range(len(sample_sigmas) - 1):
        sigma, sigma_next = float(sample_sigmas[i]), float(sample_sigmas[i + 1])
        start, stop = (min(range(n + 1), key=lambda k: abs(grid[k] - s)) for s in (sigma, sigma_next))
        start = min(start, n - 1)
        stop = max(stop, start + 1)
        spans.append((start, stop))
    return grid, spans


def fmt(values):
    return ", ".join("%.6f" % float(v) for v in values)


def compare(name, got, recorded, decimals):
    worst = max(abs(float(g) - float(r)) for g, r in zip(got, recorded))
    same_len = len(got) == len(recorded)
    rounded_equal = same_len and all(
        round(float(g), decimals) == round(float(r), decimals) for g, r in zip(got, recorded)
    )
    verdict = "MATCH" if rounded_equal else "DIFFERS"
    print("  %-22s %s at %d decimals (largest gap %.6f)" % (name, verdict, decimals, worst))
    if not rounded_equal:
        for i, (g, r) in enumerate(zip(got, recorded)):
            if round(float(g), decimals) != round(float(r), decimals):
                print("    index %d: computed %.6f, recorded %s" % (i, float(g), r))


def step_table(video, audio):
    print("  step  sigma_v   -> next      timestep    t_v=1-sigma_v  sigma_a   t_a=1-sigma_a")
    for i in range(len(video) - 1):
        sv, sn, sa = float(video[i]), float(video[i + 1]), float(audio[i])
        print(
            "  %-4d  %.6f  -> %.6f  %10.4f  %.6f       %.6f  %.6f"
            % (i + 1, sv, sn, sv * 1000.0, 1.0 - sv, sa, 1.0 - sa)
        )


def main():
    table = flow_sigma_table(SHIFT_VIDEO)
    audio_scale = SHIFT_VIDEO / SHIFT_AUDIO  # comfy/model_sampling.py: ModelSamplingAV.audio_scale

    p1_video, _, p1_total = basic_scheduler(table, *PASS1)
    p1_audio = audio_sigmas(p1_video)
    p2_video, p2_full, p2_total = basic_scheduler(table, *PASS2)
    p2_audio = audio_sigmas(p2_video)

    print("ComfyUI commit %s" % COMFY_SHA)
    print(
        "sigma table: 1000 entries, shift %g, first %.6f, last (sigma_max) %.6f"
        % (SHIFT_VIDEO, float(table[0]), float(table[-1]))
    )
    print("audio_scale = shift_video / shift_audio = %g" % audio_scale)
    print()
    print("PASS 1  BasicScheduler(simple, steps 8, denoise 1), total_steps %d" % p1_total)
    print("  video sigmas (9): %s" % fmt(p1_video))
    print("  audio sigmas (9): %s" % fmt(p1_audio))
    print("  audio, float64  : %s" % fmt(audio_sigmas_f64(p1_video)))
    step_table(p1_video, p1_audio)
    print()
    print("PASS 2  BasicScheduler(linear_quadratic, steps 3, denoise 0.3), total_steps int(3/0.3) = %d" % p2_total)
    print("  full %d-step list (11): %s" % (p2_total, fmt(p2_full)))
    print("  video sigmas (4, the last 4 of it): %s" % fmt(p2_video))
    print("  audio sigmas (4): %s" % fmt(p2_audio))
    print("  audio, float64  : %s" % fmt(audio_sigmas_f64(p2_video)))
    step_table(p2_video, p2_audio)
    s0, a0 = float(p2_video[0]), float(p2_audio[0])
    print("  start latent: video x = %.6f * noise + %.6f * upscaled_latent" % (s0, 1.0 - s0))
    print("                audio (own scale) x = %.6f * noise + %.6f * pass1_audio" % (a0, 1.0 - a0))
    print()
    print("COMPARE with the values recorded earlier")
    compare("pass 1 video", p1_video, REC_P1_VIDEO, 4)
    compare("pass 1 audio", p1_audio, REC_P1_AUDIO, 4)
    compare("pass 2 full 10-step", p2_full, REC_P2_FULL, 3)
    compare("pass 2 video", p2_video, REC_P2_VIDEO, 3)
    print()
    print("ONLY IF the checkpoint has 8 stacked output heads (PDD, FinalLayer.pdd_steps = 8):")
    grid, spans1 = pdd_heads(p1_video, 8)
    _, spans2 = pdd_heads(p2_video, 8)
    print("  video head grid pdd_grid(8, 12): %s" % fmt(grid))
    print("  pass 1 head spans (start, stop) per step: %s" % spans1)
    print("  pass 2 head spans (start, stop) per step: %s" % spans2)


if __name__ == "__main__":
    main()
