from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, welch


def fmt_db(val):
    if val is None:
        return "N/A"
    return "∞ dB" if np.isinf(val) else f"{val:.2f} dB"


def evaluate_distortion(orig, orig_sr, resamp, target_sr):
    # Map the resampled signal back to orig_sr for sample-by-sample comparison
    if target_sr != orig_sr:
        ratio = Fraction(orig_sr, target_sr).limit_denominator(500)
        rec = resample_poly(resamp, ratio.numerator, ratio.denominator).astype(np.float32)
    else:
        rec = resamp.copy()

    n = min(len(orig), len(rec))
    orig_c = orig[:n]
    rec_c = rec[:n]

    nyq_orig = orig_sr / 2.0
    nyq_shared = min(orig_sr, target_sr) / 2.0

    # Isolate the shared passband (up to 90% of shared Nyquist)
    cutoff = (0.9 * nyq_shared) / nyq_orig
    if 0.0 < cutoff < 1.0 and n > 32:
        sos = butter(8, cutoff, btype="low", output="sos")
        ref_band = sosfiltfilt(sos, orig_c)
        rec_band = sosfiltfilt(sos, rec_c)
    else:
        ref_band = orig_c
        rec_band = rec_c

    # Trim short edges to exclude filter startup transients
    pad = min(int(0.02 * orig_sr), n // 10)
    if pad > 0:
        orig_c = orig_c[pad:-pad]
        rec_c = rec_c[pad:-pad]
        ref_band = ref_band[pad:-pad]
        rec_band = rec_band[pad:-pad]

    err_band = rec_band - ref_band
    err_full = rec_c - orig_c

    rmse = float(np.sqrt(np.mean(err_band ** 2)))
    band_pow = float(np.mean(ref_band ** 2))
    err_band_pow = float(np.mean(err_band ** 2))
    full_pow = float(np.mean(orig_c ** 2))
    err_full_pow = float(np.mean(err_full ** 2))

    inband_snr = float("inf") if err_band_pow < 1e-12 else float(
        10.0 * np.log10((band_pow + 1e-12) / err_band_pow)
    )
    full_snr = float("inf") if err_full_pow < 1e-12 else float(
        10.0 * np.log10((full_pow + 1e-12) / err_full_pow)
    )

    # Log-Spectral Distance (LSD) inside the shared passband
    nperseg = max(16, min(1024, len(ref_band)))
    freqs, p_ref = welch(ref_band, fs=orig_sr, nperseg=nperseg)
    _, p_rec = welch(rec_band, fs=orig_sr, nperseg=nperseg)
    mask = freqs <= 0.9 * nyq_shared
    peak = max(float(np.max(p_ref[mask])), 1e-12)
    db_ref = np.maximum(10.0 * np.log10(p_ref[mask] / peak + 1e-12), -80.0)
    db_rec = np.maximum(10.0 * np.log10(p_rec[mask] / peak + 1e-12), -80.0)
    lsd_db = float(np.sqrt(np.mean((db_ref - db_rec) ** 2)))

    # For upsampling, measure suppression of spectral images above the original Nyquist
    image_rejection_db = None
    if target_sr > orig_sr and len(resamp) > 32:
        nperseg_up = max(16, min(1024, len(resamp)))
        f_up, p_up = welch(resamp, fs=target_sr, nperseg=nperseg_up)
        in_mask = f_up <= 0.95 * nyq_orig
        oob_mask = f_up >= 1.05 * nyq_orig
        if np.any(in_mask) and np.any(oob_mask):
            in_energy = float(np.sum(p_up[in_mask]))
            oob_energy = float(np.sum(p_up[oob_mask]))
            image_rejection_db = float("inf") if oob_energy < 1e-12 else float(
                10.0 * np.log10((in_energy + 1e-12) / oob_energy)
            )

    return {
        "inband_snr": inband_snr,
        "full_snr": full_snr,
        "rmse": rmse,
        "lsd_db": lsd_db,
        "image_rejection_db": image_rejection_db,
        "error": err_band,
    }
