import io

import av
import numpy as np
from scipy.io import wavfile


def make_test_signal(sr=48000, duration=3.0, f1=1000.0, f2=10000.0):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sig = 0.6 * np.sin(2 * np.pi * f1 * t) + 0.4 * np.sin(2 * np.pi * f2 * t)
    return sig.astype(np.float32), int(sr)


def load_any_audio(raw_bytes):
    # Decodes wav, mp3, m4a, ogg, flac, aac, webm, opus, etc. to mono float32
    with av.open(io.BytesIO(raw_bytes)) as container:
        if not container.streams.audio:
            raise ValueError("No audio track found in this file.")

        stream = container.streams.audio[0]
        converter = av.audio.resampler.AudioResampler(format="flt", layout="mono")
        sr = stream.rate
        chunks = []

        for frame in container.decode(stream):
            for out in converter.resample(frame):
                if not sr:
                    sr = out.sample_rate
                chunks.append(out.to_ndarray().reshape(-1))

        for out in converter.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))

    if not chunks or not sr:
        raise ValueError("Could not decode audio samples from this file.")

    audio = np.concatenate(chunks).astype(np.float32)
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak
    return audio, int(sr)


def to_wav_bytes(audio, sr):
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, int(sr), pcm16)
    return buf.getvalue()
