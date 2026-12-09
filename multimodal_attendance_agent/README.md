# Multimodal Attendance & Engagement Agent

An offline-first Python prototype for anonymous face tracking, presence-based attendance, audio activity analysis, explainable multimodal engagement indicators, instructor suggestions, and a Streamlit dashboard.

## What is included

- **Vision:** MediaPipe face detection when installed (otherwise OpenCV Haar fallback), plus a lightweight IoU tracker that assigns temporary IDs (`P001`, `P002`, ...).
- **Attendance:** first/last observed timestamps, observed presence duration, and a configurable minimum-presence threshold.
- **Audio:** local WAV/FLAC/OGG processing, resampling to 16 kHz, one-second RMS/peak/zero-crossing features, and an energy-based sound-activity flag.
- **Fusion:** timestamp bucket alignment and a transparent 0–100 activity proxy score.
- **Agent:** rule-based instructor suggestions grounded in the computed time series.
- **Analytics:** attendance and engagement CSV exports, PDF session reports, session summaries, and optional local SQLite history.
- **Interfaces:** redesigned dark Streamlit interface with Live Dashboard, Teacher Profile, and Analytics & Reports screens; optional OpenCV live webcam preview.

## Important limitations

1. Face detection is **not identity recognition**. IDs are temporary and only valid inside one processed video. A teacher must map temporary IDs to names manually if a named register is required.
2. The attendance duration is based on sampled face observations, not continuous proof of physical presence. Camera placement, lighting, occlusion, and sampling rate affect it.
3. Audio analysis detects **sound energy**, not verified speech, speaker identity, or interaction meaning. Music and noise may be marked as active sound.
4. The engagement score is an experimental activity indicator, not a validated measure of attention, comprehension, emotion, or academic performance. It must not be used for grading, discipline, hiring, or high-stakes decisions.
5. Head pose and gaze estimation are not included in this baseline. Face-box movement is only a coarse movement cue; stillness does not mean disengagement.
6. The dashboard displays a detected-face sample frame from the uploaded recording; it does not provide a continuous live webcam feed in the browser. The dashboard does not save raw media. It stores summary metrics locally only after the user clicks **Save session**. Check applicable consent, institutional policy, and local law before recording people.

## Requirements

- Python 3.9 or newer (Python 3.10/3.11 is recommended for package compatibility).
- Windows, macOS, or Linux.
- Webcam for the optional live preview.
- A recorded classroom video (`.mp4`, `.avi`, `.mov`, `.mkv`) and optionally a separate audio file (`.wav`, `.flac`, `.ogg`).

## Installation

### Windows (PowerShell)

```powershell
cd multimodal_attendance_agent
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional MediaPipe detector (recommended where a compatible wheel is available):

```bash
pip install mediapipe
```

If MediaPipe is unavailable, the application automatically uses OpenCV Haar detection.

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
cd multimodal_attendance_agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional MediaPipe detector (recommended where a compatible wheel is available):

```bash
pip install mediapipe
```

If MediaPipe is unavailable, the application automatically uses OpenCV Haar detection.

## Live webcam mode

The Live Dashboard includes a browser webcam panel powered by `streamlit-webrtc`. Install the full requirements, run the dashboard, press **START** in the webcam panel, and allow camera permission in the browser. The live processor draws anonymous temporary face-track IDs and a current-frame face count. It processes frames in memory and does not save webcam images or audio. The browser must be able to access the camera; on remote hosting, use HTTPS and configure WebRTC networking as needed.

This is live face detection/tracking, not facial identity recognition or emotion recognition.

## Run the dashboard

On Windows, double-click `run_dashboard.bat` after setup, or run:

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. Upload a video, and optionally upload a separate audio recording. Choose a presence threshold and video sampling interval in the sidebar, then click **Analyze session**. The Live Dashboard shows a sample frame with detected face boxes, anonymous participant counts, and attendance. Teacher Profile summarizes measured session activity and rule-based suggestions. Analytics & Reports provides charts plus CSV and PDF downloads. These are recorded-session analysis screens, not a continuous live emotion-recognition system.

For audio, use a separate WAV/FLAC/OGG file. This version does not automatically extract the audio track from a video; that keeps the install simple and avoids an external FFmpeg dependency.

## Run live webcam preview

On Windows, double-click `run_webcam.bat`, or run:

```bash
python run_live_camera.py
```

Press `q` to close the preview. The preview does not save frames or create an attendance register. Use the dashboard with a recorded video to create attendance and analytics outputs.

## Run tests

```bash
pytest -q
```

## Project structure

```text
multimodal_attendance_agent/
├── app.py                    # Streamlit dashboard
├── run_live_camera.py        # Optional webcam preview
├── requirements.txt
├── core/
│   ├── vision.py             # Face detection, tracking, attendance
│   ├── audio.py              # Audio features and activity detection
│   ├── agent.py              # Fusion, scores, suggestions
│   └── storage.py            # Local SQLite summary storage
├── data/                     # Local SQLite database created at runtime
├── reports/                  # Reserved for exported reports
└── tests/
    └── test_agent.py
```

## How the score works

For each five-second time bucket:

- Visual component = number of detected anonymous tracks in the bucket divided by the maximum detected count in the session.
- Audio component = 1 if any audio segment in the bucket crosses the sound-energy threshold, otherwise 0.
- Score = `100 × (0.60 × visual component + 0.40 × audio component)`.

This simple formula is intentionally visible and editable in `core/agent.py`. It is a **proxy for observed activity only**, not a scientific engagement classifier. Audio-only sessions can still produce analytics, but their visual component is zero; video-only sessions use the visual component.

## Troubleshooting

- **No faces detected:** use a well-lit video with faces reasonably visible and facing the camera; reduce the sampling interval (e.g. 1) for short appearances.
- **Video cannot open:** re-encode to a common MP4/H.264 format and try again.
- **Audio file cannot load:** convert it to PCM WAV, mono or stereo, 16-bit/float, 16 kHz–48 kHz.
- **Webcam unavailable:** close other camera apps and check OS camera permissions; alternatively use a recorded video in the dashboard.
- **Dependency installation fails:** use Python 3.10 or 3.11 in a fresh virtual environment and install from `requirements.txt`.

## Project workflow mapping

1. Requirements and environment setup — `requirements.txt`, venv instructions.
2. Vision module — `core/vision.py`.
3. Audio module — `core/audio.py`.
4. Multimodal agent — `core/agent.py`.
5. Analytics/recommendations — `core/agent.py` and dashboard.
6. Interface, testing, deployment — `app.py`, `tests/`, and this README.
