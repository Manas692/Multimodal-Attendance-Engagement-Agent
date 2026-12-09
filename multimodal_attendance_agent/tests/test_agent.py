import pandas as pd
from core.agent import fuse_signals, teaching_suggestions


def test_fusion_produces_bounded_score():
    vision = [
        {"timestamp_seconds": 0.0, "participant_id": "P001", "motion_pixels": 1.2},
        {"timestamp_seconds": 1.0, "participant_id": "P001", "motion_pixels": 0.8},
    ]
    audio = [{"timestamp_seconds": 0.0, "rms_energy": 0.03, "audio_activity": "Active sound"}]
    result = fuse_signals(vision, audio)
    assert not result.empty
    assert result["engagement_score"].between(0, 100).all()


def test_empty_fusion_is_safe():
    result = fuse_signals([], [])
    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert teaching_suggestions(result)


def test_audio_activity_analysis(tmp_path):
    import numpy as np
    import soundfile as sf
    from core.audio import analyze_audio

    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    signal = 0.1 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "tone.wav"
    sf.write(path, signal, sr)
    rows, summary = analyze_audio(str(path))
    assert rows
    assert rows[0]["audio_activity"] == "Active sound"
    assert summary["sample_rate_hz"] == 16000


def test_tracker_keeps_track_across_small_movement():
    from core.vision import FaceTracker

    tracker = FaceTracker(iou_threshold=0.1)
    tracker.update([(10, 10, 50, 50)], 0.0, 0.1)
    tracks = tracker.update([(12, 10, 50, 50)], 0.1, 0.1)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].frames_seen == 2


def test_pdf_report_is_generated():
    from core.reporting import build_pdf_report

    payload = {
        "session_name": "Test class",
        "attendance": [{"participant_id": "P001", "presence_seconds": 4.0,
                        "frames_seen": 10, "attendance": "Present"}],
        "suggestions": ["Use a short comprehension check."],
    }
    pdf = build_pdf_report(payload)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 500
