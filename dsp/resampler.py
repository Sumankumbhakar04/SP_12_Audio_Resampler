from fractions import Fraction

import numpy as np
from scipy.signal import resample, resample_poly

RATES = [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 96000]

METHODS = [
    "Polyphase FIR (Anti-Aliased)",
    "FFT / Sinc",
    "Linear (Unfiltered)",
]


def resample_audio(audio, orig_sr, target_sr, method=METHODS[0]):
    if orig_sr == target_sr:
        return audio.copy(), 1, 1, "Same Rate"

    mode = "Upsampling" if target_sr > orig_sr else "Downsampling"
    ratio = Fraction(target_sr, orig_sr).limit_denominator(500)
    up, down = ratio.numerator, ratio.denominator
    new_len = int(round(len(audio) * target_sr / orig_sr))

    if method == METHODS[0]:
        out = resample_poly(audio, up, down).astype(np.float32)
    elif method == METHODS[1]:
        out = resample(audio, new_len).astype(np.float32)
    else:
        # Unfiltered linear interpolation to expose aliasing (downsampling) and imaging (upsampling)
        old_idx = np.arange(len(audio), dtype=np.float64)
        new_idx = np.arange(new_len, dtype=np.float64) * (orig_sr / target_sr)
        out = np.interp(new_idx, old_idx, audio).astype(np.float32)

    return out, up, down, mode
