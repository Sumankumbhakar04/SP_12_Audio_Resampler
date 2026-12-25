import matplotlib.pyplot as plt
import numpy as np


def plot_analysis(orig, orig_sr, resamp, target_sr, error_sig, mode):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5))

    # 1. Time-domain overlay (first 15 ms)
    n_o = min(len(orig), int(orig_sr * 0.015))
    n_r = min(len(resamp), int(target_sr * 0.015))
    axes[0].plot(np.arange(n_o) / orig_sr * 1000, orig[:n_o], label=f"Original ({orig_sr} Hz)", alpha=0.8)
    axes[0].plot(np.arange(n_r) / target_sr * 1000, resamp[:n_r], "--", label=f"Resampled ({target_sr} Hz)")
    axes[0].set_title(f"Time-Domain Waveform — {mode} (First 15 ms)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    # 2. Frequency spectrum comparison
    f_o = np.fft.rfftfreq(len(orig), d=1.0 / orig_sr)
    m_o = 20.0 * np.log10(np.abs(np.fft.rfft(orig)) / len(orig) + 1e-9)
    f_r = np.fft.rfftfreq(len(resamp), d=1.0 / target_sr)
    m_r = 20.0 * np.log10(np.abs(np.fft.rfft(resamp)) / len(resamp) + 1e-9)

    axes[1].plot(f_o, m_o, label=f"Original ({orig_sr} Hz)", alpha=0.75)
    axes[1].plot(f_r, m_r, label=f"Resampled ({target_sr} Hz)", alpha=0.85)
    axes[1].axvline(min(orig_sr, target_sr) / 2.0, color="red", linestyle=":", label="Shared Nyquist")
    axes[1].set_title("Magnitude Spectrum (dB)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].set_ylim(-100, 5)
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    # 3. In-band reconstruction error (first 25 ms)
    n_e = min(len(error_sig), int(orig_sr * 0.025))
    axes[2].plot(np.arange(n_e) / orig_sr * 1000, error_sig[:n_e], color="tab:red", linewidth=1.0)
    axes[2].set_title("In-Band Reconstruction Error (First 25 ms)")
    axes[2].set_xlabel("Time (ms)")
    axes[2].set_ylabel("Error")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    return fig
