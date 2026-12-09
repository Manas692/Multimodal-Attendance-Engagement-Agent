"""Transparent rule-based multimodal fusion and recommendation engine."""
from __future__ import annotations

import pandas as pd


def fuse_signals(vision_rows: list[dict], audio_rows: list[dict], bucket_seconds: int = 5) -> pd.DataFrame:
    """Aggregate visual presence and audio activity into aligned time buckets."""
    v = pd.DataFrame(vision_rows)
    a = pd.DataFrame(audio_rows)
    if v.empty and a.empty:
        return pd.DataFrame(columns=["time_bucket_seconds", "visible_participants", "mean_motion_pixels", "audio_rms", "audio_active", "engagement_score", "engagement_label"])
    if not v.empty:
        v["time_bucket_seconds"] = (v["timestamp_seconds"] // bucket_seconds * bucket_seconds).astype(int)
        vg = v.groupby("time_bucket_seconds").agg(
            visible_participants=("participant_id", "nunique"),
            mean_motion_pixels=("motion_pixels", "mean")
        ).reset_index()
    else:
        vg = pd.DataFrame(columns=["time_bucket_seconds", "visible_participants", "mean_motion_pixels"])
    if not a.empty:
        a["time_bucket_seconds"] = (a["timestamp_seconds"] // bucket_seconds * bucket_seconds).astype(int)
        ag = a.groupby("time_bucket_seconds").agg(
            audio_rms=("rms_energy", "mean"),
            audio_active=("audio_activity", lambda s: int((s == "Active sound").any()))
        ).reset_index()
    else:
        ag = pd.DataFrame(columns=["time_bucket_seconds", "audio_rms", "audio_active"])
    result = pd.merge(vg, ag, on="time_bucket_seconds", how="outer").fillna(0).sort_values("time_bucket_seconds")
    if result.empty:
        return result
    # Transparent proxy score: visual detection/presence contributes 60%,
    # audio activity contributes 40%. Movement is shown as context, not assumed
    # to mean attention. This is not a psychological or academic assessment.
    max_people = max(1, float(result["visible_participants"].max()))
    visual = (result["visible_participants"] / max_people).clip(0, 1)
    audio = result["audio_active"].clip(0, 1)
    result["engagement_score"] = ((0.6 * visual + 0.4 * audio) * 100).round(1)
    result["engagement_label"] = pd.cut(
        result["engagement_score"], bins=[-0.1, 39.9, 69.9, 100],
        labels=["Low proxy signal", "Moderate proxy signal", "High proxy signal"]
    ).astype(str)
    result["mean_motion_pixels"] = result["mean_motion_pixels"].round(2)
    result["audio_rms"] = result["audio_rms"].round(5)
    return result.reset_index(drop=True)


def teaching_suggestions(fused: pd.DataFrame) -> list[str]:
    if fused.empty:
        return ["Upload a video and/or audio file to generate session suggestions."]
    suggestions = []
    low_share = float((fused["engagement_score"] < 40).mean())
    high_share = float((fused["engagement_score"] >= 70).mean())
    if low_share >= 0.4:
        suggestions.append("Several intervals show low proxy activity. Consider a short question, poll, recap, or pair discussion to invite participation.")
    if high_share >= 0.3:
        suggestions.append("The session contains sustained high-activity intervals. Review what was happening in those segments and consider reusing those teaching strategies.")
    if "audio_active" in fused and float(fused["audio_active"].mean()) < 0.2:
        suggestions.append("Recorded audio contains little detected sound activity. Check microphone placement and consider adding planned verbal check-ins; silence alone does not imply disengagement.")
    if "mean_motion_pixels" in fused and float(fused["mean_motion_pixels"].mean()) < 1.0:
        suggestions.append("Low face-box movement was observed. Treat this only as a visual cue: attentive learners may remain still, so avoid interpreting stillness as lack of attention.")
    if not suggestions:
        suggestions.append("Activity signals are mixed or relatively steady. Continue using varied explanations and periodic comprehension checks.")
    suggestions.append("Use these suggestions as optional teaching aids, not as automated judgments about any learner.")
    return suggestions


def student_summaries(attendance: list[dict], vision_rows: list[dict]) -> pd.DataFrame:
    if not attendance:
        return pd.DataFrame(columns=["participant_id", "presence_seconds", "frames_seen", "mean_motion_pixels", "attendance"])
    return pd.DataFrame(attendance).rename(columns={
        "presence_seconds": "presence_seconds",
        "mean_motion_pixels": "mean_motion_pixels"
    })
