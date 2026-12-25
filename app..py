import matplotlib.pyplot as plt
import streamlit as st

from dsp import (
    METHODS,
    RATES,
    evaluate_distortion,
    fmt_db,
    load_any_audio,
    make_test_signal,
    plot_analysis,
    resample_audio,
    to_wav_bytes,
)

MAX_SECONDS = 30

st.set_page_config(page_title="Multi-Rate Audio Resampler", layout="wide")
st.title("Multi-Rate Audio Resampling & Distortion Analyzer")
st.caption("Supports both downsampling (e.g., 48 kHz → 16 kHz) and upsampling (e.g., 16 kHz → 48 kHz).")

source = st.radio(
    "Audio Source",
    ["Test Signal", "Record Audio", "Upload Audio"],
    horizontal=True,
)

audio = None
orig_sr = None

if source == "Test Signal":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        src_sr = st.selectbox(
            "Source Rate (Hz)",
            [8000, 16000, 22050, 44100, 48000],
            index=4,
            help="Pick 48000 Hz to test downsampling, or 16000 Hz to test upsampling.",
        )

    max_tone = src_sr // 2 - 100
    default_f1 = min(1000, max(200, max_tone // 4))
    default_f2 = 10000 if src_sr >= 24000 else int(src_sr * 0.375)

    with c2:
        f1 = st.number_input("Tone 1 (Hz)", 100, max_tone, default_f1, 100, key=f"f1_{src_sr}")
    with c3:
        f2 = st.number_input("Tone 2 (Hz)", 200, max_tone, min(default_f2, max_tone), 200, key=f"f2_{src_sr}")
    with c4:
        dur = st.slider("Duration (s)", 1.0, 5.0, 3.0, 0.5)

    audio, orig_sr = make_test_signal(sr=src_sr, duration=dur, f1=f1, f2=f2)

elif source == "Record Audio":
    rec_sr = st.selectbox("Microphone Capture Rate (Hz)", [16000, 44100, 48000], index=2)
    recorded = st.audio_input("Record from microphone", sample_rate=rec_sr)
    if recorded is not None:
        audio, orig_sr = load_any_audio(recorded.getvalue())

else:
    uploaded = st.file_uploader("Upload any audio file (wav, mp3, m4a, ogg, flac, aac, webm)")
    if uploaded is not None:
        try:
            audio, orig_sr = load_any_audio(uploaded.getvalue())
        except Exception as err:
            st.error(f"Could not read file: {err}")

if audio is not None and orig_sr is not None:
    if len(audio) > MAX_SECONDS * orig_sr:
        audio = audio[: MAX_SECONDS * orig_sr]
        st.warning(f"Audio trimmed to the first {MAX_SECONDS} seconds for faster analysis.")

    st.divider()

    # Smart default: 48k -> 16k for downsampling, 16k -> 48k for upsampling
    default_target = 48000 if orig_sr <= 16000 else 16000
    default_idx = RATES.index(default_target)

    col_a, col_b = st.columns(2)
    with col_a:
        target_sr = st.selectbox("Target Sample Rate (Hz)", RATES, index=default_idx)
    with col_b:
        method = st.selectbox("Resampling Method", METHODS, index=0)

    resampled, up, down, mode = resample_audio(audio, orig_sr, target_sr, method)
    metrics = evaluate_distortion(audio, orig_sr, resampled, target_sr)

    # Top summary metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Operation", mode, f"{orig_sr:,} → {target_sr:,} Hz")
    m2.metric("Factor (L / M)", f"{up} / {down}")
    m3.metric("In-Band SNR", fmt_db(metrics["inband_snr"]))
    m4.metric("Log-Spectral Dist.", f"{metrics['lsd_db']:.2f} dB")
    if mode == "Upsampling":
        m5.metric("Image Rejection", fmt_db(metrics["image_rejection_db"]))
    else:
        m5.metric("In-Band RMSE", f"{metrics['rmse']:.5f}")

    # Audio players and WAV export
    p1, p2 = st.columns(2)
    orig_wav = to_wav_bytes(audio, orig_sr)
    resamp_wav = to_wav_bytes(resampled, target_sr)

    with p1:
        st.subheader(f"Original ({orig_sr:,} Hz)")
        st.audio(orig_wav, format="audio/wav")

    with p2:
        st.subheader(f"Resampled ({target_sr:,} Hz)")
        st.audio(resamp_wav, format="audio/wav")

    st.download_button(
        label=f"Download Resampled WAV ({target_sr} Hz)",
        data=resamp_wav,
        file_name=f"resampled_{orig_sr}_to_{target_sr}Hz.wav",
        mime="audio/wav",
    )

    # Benchmark table across all 3 methods
    st.subheader(f"Distortion Comparison ({mode}: {orig_sr:,} Hz → {target_sr:,} Hz)")
    rows = []
    for m_name in METHODS:
        r_sig, _, _, _ = resample_audio(audio, orig_sr, target_sr, m_name)
        d = evaluate_distortion(audio, orig_sr, r_sig, target_sr)
        row = {
            "Method": m_name,
            "In-Band SNR": fmt_db(d["inband_snr"]),
            "Full-Band SNR": fmt_db(d["full_snr"]),
            "RMSE": f"{d['rmse']:.5f}",
            "LSD (dB)": f"{d['lsd_db']:.2f}",
        }
        if mode == "Upsampling":
            row["Image Rejection"] = fmt_db(d["image_rejection_db"])
        rows.append(row)
    st.table(rows)

    # Plots
    st.subheader("Waveform, Spectrum & Reconstruction Error")
    fig = plot_analysis(audio, orig_sr, resampled, target_sr, metrics["error"], mode)
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Pick a test signal, record from your mic, or upload an audio file to begin.")