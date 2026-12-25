# Multi-Rate Audio Resampling & Distortion Analyzer

A cross-platform web app (desktop, Android, and iOS browsers) built with Streamlit and SciPy for multi-rate audio resampling—supporting both **downsampling** (e.g., 48 kHz → 16 kHz) and **upsampling** (e.g., 16 kHz → 48 kHz)—along with quantitative distortion analysis.

## Features

- **Three Input Sources**
  - Built-in dual-tone **Test Signal** generator with configurable source rate (8 kHz to 48 kHz)
  - Live browser **Microphone Recording** (16 kHz / 44.1 kHz / 48 kHz)
  - **Universal Audio Upload** (`wav`, `mp3`, `m4a`, `ogg`, `flac`, `aac`, `webm`) decoded via PyAV
- **Bidirectional Multi-Rate Resampling**
  - Rational $L / M$ rate conversion across standard audio rates (`8 kHz` to `96 kHz`)
  - Side-by-side comparison of **Polyphase FIR**, **FFT / Sinc**, and **Unfiltered Linear** interpolation
- **Distortion Evaluation**
  - **In-Band SNR (dB)** and **Full-Band SNR (dB)**
  - **In-Band RMSE** and **Log-Spectral Distance (LSD)**
  - **Image Rejection (dB)** for upsampling to quantify spectral imaging above the original Nyquist frequency
  - Time-domain, magnitude-spectrum, and reconstruction-error plots

## Project Structure

```text
Audio-Resampler/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── dsp/
    ├── __init__.py
    ├── audio_io.py
    ├── resampler.py
    ├── metrics.py
    └── plots.py