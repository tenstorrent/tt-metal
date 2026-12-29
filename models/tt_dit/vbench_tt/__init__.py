# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""VBench (and CLIP score) with each scoring model loaded once and run on CPU or a Tenstorrent device.

``scorer.Scorer`` reproduces VBench 0.1.5's per-clip math for subject_consistency,
background_consistency, motion_smoothness, dynamic_degree and imaging_quality, plus the CLIP score that
test_pipeline_wan.py checks. Only the model forward passes are swappable, so the CPU backend matches
VBench and a TT backend differs from it only by the device models' numerics.
"""
