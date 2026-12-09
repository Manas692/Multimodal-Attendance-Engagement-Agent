from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

# Optional browser-based webcam streaming for the Live Dashboard.
try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode
    from core.live_camera import LiveFaceProcessor
    WEBRTC_AVAILABLE = True
except ImportError:
    webrtc_streamer = None
    WebRtcMode = None
    LiveFaceProcessor = None
    WEBRTC_AVAILABLE = False

from core.agent import fuse_signals, teaching_suggestions, student_summaries
from core.audio import analyze_audio
from core.storage import save_session, recent_sessions
from core.vision import analyze_video, VisionAnalyzer
from core.reporting import build_pdf_report

st.set_page_config(
    page_title="EduSense AI | Classroom Intelligence",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: Inter, sans-serif;}
.stApp {background: #080d1c; color: #e8edf8;}
[data-testid="stHeader"] {background: rgba(8,13,28,.92);}
[data-testid="stSidebar"] {background: #101a2e; border-right: 1px solid #23314c;}
[data-testid="stSidebar"] * {color: #dce6f7;}
.block-container {padding-top: 1.5rem; max-width: 1500px;}
.hero {background: linear-gradient(110deg,#111f3b,#172c50); border:1px solid #263e66; padding:22px 26px; border-radius:18px; margin-bottom:18px;}
.hero h1 {font-size:28px; margin:0; color:#f5f8ff; font-weight:800;}
.hero p {color:#a8b8d4; margin:6px 0 0 0; font-size:13px;}
.panel {background:#111c31; border:1px solid #263652; padding:18px; border-radius:15px; min-height:115px;}
.panel-label {font-size:11px; color:#8fa4c7; text-transform:uppercase; letter-spacing:1px; font-weight:700;}
.panel-value {font-size:30px; color:#f4f7ff; font-weight:800; margin-top:9px;}
.panel-note {font-size:12px; color:#8ea3c5; margin-top:3px;}
.section-title {font-size:19px; font-weight:750; color:#eff4ff; margin:8px 0 12px 0;}
.tag {display:inline-block; background:#123d35; color:#65e6ad; border:1px solid #1c7158; padding:5px 10px; border-radius:20px; font-size:11px; font-weight:700;}
.note {background:#18263f; border-left:3px solid #6d8fff; padding:12px 14px; border-radius:8px; color:#b7c6df; font-size:13px;}
div[data-testid="stMetric"] {background:#111c31; border:1px solid #263652; padding:14px 16px; border-radius:14px;}
div[data-testid="stMetricLabel"] {color:#91a6c8;}
div[data-testid="stMetricValue"] {color:#f3f7ff;}
.stButton>button, .stDownloadButton>button {border-radius:9px; border:1px solid #3b5a8a; font-weight:700;}
.stButton>button[kind="primary"] {background:#2563eb; border:0;}
[data-testid="stFileUploader"] {background:#111c31; border:1px dashed #385078; border-radius:12px; padding:10px;}
[data-testid="stTabs"] button {color:#aebed8;}
</style>
""", unsafe_allow_html=True)

if "result" not in st.session_state:
    st.session_state["result"] = None

with st.sidebar:
    st.markdown("## 🎓 EduSense AI")
    st.caption("CLASSROOM INTELLIGENCE")
    page = st.radio(
        "Navigation",
        ["Live Dashboard", "Teacher Profile", "Analytics & Reports"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("### Session settings")
    session_name = st.text_input("Session name", "Classroom Session")
    presence_threshold = st.slider(
        "Minimum presence for attendance (seconds)",
        1.0, 30.0, 3.0, 1.0
    )
    sample_every = st.select_slider(
        "Video sampling",
        options=[1, 2, 3, 5, 8, 10],
        value=3
    )
    st.markdown("---")
    st.markdown("### Privacy")
    st.caption(
        "Video and audio are processed locally. Raw media is not stored by "
        "this app. Only summary metrics are saved when you choose Save session."
    )
    st.caption(
        "IDs are temporary anonymous track IDs, not student identity recognition."
    )

result = st.session_state.get("result")


def panel(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="panel"><div class="panel-label">{label}</div>'
        f'<div class="panel-value">{value}</div>'
        f'<div class="panel-note">{note}</div></div>',
        unsafe_allow_html=True
    )


def analyze_uploads(video_file, audio_file):
    attendance, vision_rows, vision_meta = [], [], {}
    audio_rows, audio_meta = [], {}
    preview = None

    if video_file is not None:
        suffix = Path(video_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_file.getbuffer())
            video_path = tmp.name

        try:
            with st.spinner("Detecting and tracking faces in the classroom video..."):
                attendance, vision_rows, vision_meta = analyze_video(
                    video_path,
                    presence_threshold=presence_threshold,
                    sample_every_n_frames=int(sample_every)
                )

            cap = cv2.VideoCapture(video_path)
            ok, frame = cap.read()
            cap.release()

            if ok:
                try:
                    detector = VisionAnalyzer()
                    for x, y, w, h in detector.detect(frame):
                        cv2.rectangle(
                            frame,
                            (x, y),
                            (x + w, y + h),
                            (45, 220, 105),
                            2
                        )
                    preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                except Exception:
                    preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            Path(video_path).unlink(missing_ok=True)

    if audio_file is not None:
        suffix = Path(audio_file.name).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_file.getbuffer())
            audio_path = tmp.name

        try:
            with st.spinner("Analyzing audio activity..."):
                audio_rows, audio_meta = analyze_audio(audio_path)
        finally:
            Path(audio_path).unlink(missing_ok=True)

    fused = fuse_signals(vision_rows, audio_rows)

    return {
        "attendance": attendance,
        "vision_rows": vision_rows,
        "vision_meta": vision_meta,
        "audio_rows": audio_rows,
        "audio_meta": audio_meta,
        "fused": fused,
        "suggestions": teaching_suggestions(fused),
        "summaries": student_summaries(attendance, vision_rows),
        "session_name": session_name,
        "preview": preview,
    }


if page == "Live Dashboard":
    st.markdown(
        '<div class="hero"><h1>EduSense AI · Classroom Dashboard</h1>'
        '<p>Multimodal attendance · Anonymous face tracking · '
        'Local session intelligence</p></div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.65, 1])

    with left:
        st.markdown(
            '<div class="section-title">Live classroom webcam</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="note">Press START and allow camera access in your '
            'browser. The feed is processed in memory for anonymous face '
            'detection and temporary tracking IDs; frames are not saved. '
            'This live preview does not itself create attendance records.</div>',
            unsafe_allow_html=True
        )

        # Live browser webcam and automatically refreshed statistics.
        if WEBRTC_AVAILABLE:
            live_ctx = webrtc_streamer(
                key="edusense-live-classroom-camera",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=LiveFaceProcessor,
                media_stream_constraints={
                    "video": True,
                    "audio": False
                },
                async_processing=True,
                rtc_configuration={
                    "iceServers": [
                        {"urls": ["stun:stun.l.google.com:19302"]}
                    ]
                },
            )

            @st.fragment(run_every=1)
            def show_live_stats():
                if live_ctx.state.playing and live_ctx.video_processor:
                    live_stats = live_ctx.video_processor.snapshot()

                    m1, m2, m3 = st.columns(3)
                    m1.metric(
                        "Faces in current frame",
                        live_stats["faces_now"]
                    )
                    m2.metric(
                        "Frames processed",
                        live_stats["frames_processed"]
                    )
                    m3.metric(
                        "Detector",
                        live_stats["detector"]
                    )
                else:
                    st.caption(
                        "Webcam is stopped. Press START above the video to begin."
                    )

            show_live_stats()

        else:
            st.warning(
                "Live webcam support is unavailable. Install dependencies "
                "with: python -m pip install -r requirements.txt, then "
                "restart Streamlit."
            )

        st.markdown(
            '<div class="section-title">Recorded classroom session input</div>',
            unsafe_allow_html=True
        )

        video_file = st.file_uploader(
            "Upload classroom video (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_upload"
        )
        audio_file = st.file_uploader(
            "Optional separate audio (WAV, FLAC, OGG)",
            type=["wav", "flac", "ogg"],
            key="audio_upload"
        )

        if st.button(
            "▶  Analyze session",
            type="primary",
            use_container_width=True,
            disabled=(video_file is None and audio_file is None)
        ):
            try:
                st.session_state["result"] = analyze_uploads(
                    video_file,
                    audio_file
                )
                st.success("Session analysis completed.")
                st.rerun()
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

        if result and result.get("preview") is not None:
            st.markdown(
                '<div class="section-title">Detected faces · Sample video frame</div>',
                unsafe_allow_html=True
            )
            st.image(result["preview"], use_container_width=True)
        elif result:
            st.info("No preview frame was available for this upload.")
        else:
            st.markdown(
                '<div class="note">Upload a classroom recording and select '
                'Analyze session. Face boxes are drawn on a sample frame; '
                'the full video is processed locally for anonymous tracking.</div>',
                unsafe_allow_html=True
            )

    with right:
        st.markdown(
            '<div class="section-title">Session status</div>',
            unsafe_allow_html=True
        )

        if result:
            panel("Analysis status", "COMPLETE", "Recorded session processed")
            st.write("")

            panel(
                "Participants tracked",
                str(len(result["attendance"])),
                "Temporary anonymous IDs"
            )
            st.write("")

            present = sum(
                x["attendance"] == "Present"
                for x in result["attendance"]
            )
            panel(
                "Marked present",
                str(present),
                f"Threshold: {presence_threshold:g} seconds"
            )
            st.write("")

            panel(
                "Audio activity",
                f"{result['audio_meta'].get('active_sound_percent', 0):.1f}%",
                "Sound-energy activity proxy"
            )
        else:
            panel("Analysis status", "READY", "Waiting for a classroom recording")
            st.write("")
            panel(
                "Participants tracked",
                "—",
                "Appears after video analysis"
            )
            st.write("")
            panel(
                "Marked present",
                "—",
                "Attendance threshold is configurable"
            )
            st.write("")
            panel(
                "Audio activity",
                "—",
                "Separate audio upload is optional"
            )

    if result:
        st.markdown(
            '<div class="section-title">Session overview</div>',
            unsafe_allow_html=True
        )

        a, b, c, d = st.columns(4)
        a.metric("Tracked participants", len(result["attendance"]))
        b.metric(
            "Present",
            sum(x["attendance"] == "Present" for x in result["attendance"])
        )
        c.metric(
            "Video duration",
            f"{result['vision_meta'].get('duration_seconds', 0):.1f}s"
        )
        d.metric(
            "Active sound",
            f"{result['audio_meta'].get('active_sound_percent', 0):.1f}%"
        )

        st.markdown(
            '<div class="section-title">Attendance records</div>',
            unsafe_allow_html=True
        )

        if result["attendance"]:
            st.dataframe(
                pd.DataFrame(result["attendance"]),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning(
                "No faces were detected. Try a clearer video with visible, "
                "front-facing faces and adequate lighting."
            )

        if st.button("Save session summary to local database"):
            sid = save_session(
                result["session_name"],
                result["attendance"],
                result["fused"].to_dict(orient="records"),
                result["suggestions"]
            )
            st.success(f"Saved local summary as session #{sid}.")


elif page == "Teacher Profile":
    st.markdown(
        '<div class="hero"><h1>Teacher Profile</h1>'
        '<p>Teaching effectiveness indicators · Strengths · '
        'Practical recommendations</p></div>',
        unsafe_allow_html=True
    )

    if not result:
        st.info(
            "Analyze a classroom session on the Live Dashboard first. "
            "Teacher insights will be based on that session's measured activity signals."
        )
    else:
        fused = result["fused"]
        mean_score = (
            float(fused["engagement_score"].mean())
            if not fused.empty else 0.0
        )
        high_share = (
            float((fused["engagement_score"] >= 70).mean() * 100)
            if not fused.empty else 0.0
        )
        low_share = (
            float((fused["engagement_score"] < 40).mean() * 100)
            if not fused.empty else 0.0
        )

        x, y, z = st.columns(3)
        x.metric(
            "Average activity proxy",
            f"{mean_score:.1f}/100",
            help="Not a validated teaching-effectiveness or attention score."
        )
        y.metric("High-signal intervals", f"{high_share:.1f}%")
        z.metric("Low-signal intervals", f"{low_share:.1f}%")

        st.markdown(
            '<div class="section-title">Session strengths & observations</div>',
            unsafe_allow_html=True
        )

        if high_share >= 30:
            st.success(
                "A substantial share of sampled intervals had a high activity "
                "proxy. Review what teaching activity occurred in those intervals."
            )
        else:
            st.info(
                "The session did not show many high-activity intervals in this "
                "proxy. Consider adding planned interaction and comprehension checks."
            )

        st.markdown(
            '<div class="section-title">AI teaching suggestion box</div>',
            unsafe_allow_html=True
        )
        for suggestion in result["suggestions"]:
            st.markdown(f"- {suggestion}")

        st.markdown(
            "<div class='note'>These are rule-based teaching prompts generated "
            "from face-presence and sound-activity signals. They do not evaluate "
            "a teacher's competence or identify student emotions.</div>",
            unsafe_allow_html=True
        )


else:
    st.markdown(
        '<div class="hero"><h1>Analytics & Reports</h1>'
        '<p>Session trends · Attendance exports · Downloadable reports</p></div>',
        unsafe_allow_html=True
    )

    if not result:
        st.info(
            "Analyze a classroom session on the Live Dashboard to unlock "
            "session analytics and exports."
        )
    else:
        fused = result["fused"]
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                '<div class="section-title">Activity proxy trend</div>',
                unsafe_allow_html=True
            )
            if not fused.empty:
                st.line_chart(
                    fused.set_index("time_bucket_seconds")[["engagement_score"]],
                    height=280
                )
            else:
                st.caption("No visual/audio time buckets were available.")

        with col2:
            st.markdown(
                '<div class="section-title">Audio activity by interval</div>',
                unsafe_allow_html=True
            )
            if not fused.empty and "audio_active" in fused:
                st.bar_chart(
                    fused.set_index("time_bucket_seconds")[["audio_active"]],
                    height=280
                )
            else:
                st.caption(
                    "No audio activity data available. Uploading separate audio is optional."
                )

        st.markdown(
            '<div class="section-title">Detailed session analytics</div>',
            unsafe_allow_html=True
        )

        if not fused.empty:
            st.dataframe(
                fused,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "⬇ Download analytics CSV",
                fused.to_csv(index=False),
                "session_analytics.csv",
                "text/csv"
            )

        if result["attendance"]:
            att_df = pd.DataFrame(result["attendance"])
            st.download_button(
                "⬇ Download attendance CSV",
                att_df.to_csv(index=False),
                "attendance.csv",
                "text/csv"
            )

        st.download_button(
            "⬇ Download PDF report",
            build_pdf_report(result),
            "classroom_session_report.pdf",
            "application/pdf"
        )

        st.markdown(
            '<div class="section-title">Session history · Local database</div>',
            unsafe_allow_html=True
        )

        try:
            saved = recent_sessions()
            if saved:
                st.dataframe(
                    pd.DataFrame(saved),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.caption(
                    "No saved sessions yet. Save a session from the Live "
                    "Dashboard to build local history."
                )
        except Exception as exc:
            st.caption(f"Local session history is unavailable: {exc}")


st.markdown("---")
st.caption(
    "Prototype limitations: face tracking assigns temporary IDs within one "
    "video and does not recognize identities. Audio analysis detects sound "
    "energy, not speech meaning or speaker identity. Activity scores are "
    "heuristic proxies, not validated measures of attention, learning, "
    "emotion, or teaching effectiveness. Process data with appropriate "
    "consent and never use these indicators alone for grading or disciplinary decisions."
)
