"""Offline audio segmentation and lightweight speech-activity proxy analysis."""
from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def analyze_audio(audio_path: str, window_seconds: float = 1.0) -> tuple[list[dict], dict]:
    signal, sample_rate = sf.read(audio_path, always_2d=True, dtype="float32")
    if signal.size == 0:
        raise ValueError("The selected audio file is empty.")
    mono = signal.mean(axis=1)
    # Standardize sample rate to 16 kHz for consistent segment analysis.
    target_rate = 16000
    if sample_rate != target_rate:
        from math import gcd
        common = gcd(int(sample_rate), target_rate)
        mono = resample_poly(mono, target_rate // common, int(sample_rate) // common)
        sample_rate = target_rate
    window = max(1, int(window_seconds * sample_rate))
    rows = []
    for start in range(0, len(mono), window):
        chunk = mono[start:start + window]
        if len(chunk) == 0:
            continue
        rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
        peak = float(np.max(np.abs(chunk)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(chunk))))) if len(chunk) > 1 else 0.0
        # Heuristic only: energy and zero-crossing rate cannot reliably distinguish
        # speech from music, traffic, or other environmental sounds.
        active = bool(rms >= 0.012)
        rows.append({
            "timestamp_seconds": round(start / sample_rate, 3),
            "rms_energy": round(rms, 5),
            "peak_amplitude": round(peak, 5),
            "zero_crossing_rate": round(zcr, 5),
            "audio_activity": "Active sound" if active else "Low activity / silence",
        })
    summary = {
        "sample_rate_hz": int(sample_rate),
        "channels_original": int(signal.shape[1]),
        "duration_seconds": round(len(mono) / sample_rate, 2),
        "segments": len(rows),
        "active_sound_percent": round(100 * sum(r["audio_activity"] == "Active sound" for r in rows) / max(1, len(rows)), 1),
    }
    return rows, summary
