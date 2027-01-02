# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def read_wav_as_float(path, target_rate=16000):
    """Read a wav file as (sampling_rate, mono float32 samples in [-1, 1]) at target_rate (Whisper uses 16 kHz).

    scipy returns integer PCM wavs as int16/int32/uint8 arrays, but the Whisper feature extractor
    (and the Hugging Face dataset path) expects floating point audio in [-1, 1].
    """
    sampling_rate, data = wavfile.read(path)
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        if data.dtype == np.uint8:
            data = (data.astype(np.float32) - 128.0) / 128.0
        else:
            data = data.astype(np.float32) / float(-info.min)
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sampling_rate != target_rate:
        ratio = Fraction(target_rate, sampling_rate)
        data = resample_poly(data, ratio.numerator, ratio.denominator).astype(np.float32)
        sampling_rate = target_rate
    return sampling_rate, data
