
"""Browser webcam processor for live anonymous face detection and tracking."""

from __future__ import annotations

import threading
import time

import av
import cv2
from streamlit_webrtc import VideoProcessorBase

from core.vision import FaceTracker, VisionAnalyzer


class LiveFaceProcessor(VideoProcessorBase):
    """Detect and track faces without saving webcam frames."""

    def __init__(self) -> None:
        self.detector = VisionAnalyzer()
        self.tracker = FaceTracker(
            iou_threshold=0.20,
            max_missed=10
        )

        self.started_at = time.monotonic()
        self.last_frame_at = self.started_at

        self.frame_count = 0
        self._lock = threading.Lock()
        self._active_count = 0
        self._backend = self.detector.backend

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        now = time.monotonic()
        frame_step = max(0.001, now - self.last_frame_at)
        self.last_frame_at = now

        # Detect faces in the incoming webcam frame.
        boxes = self.detector.detect(image)

        tracks = self.tracker.update(
            boxes,
            now - self.started_at,
            frame_step
        )

        active = [
            track for track in tracks
            if track.missed_frames <= self.tracker.max_missed
        ]

        # Draw temporary anonymous tracking IDs.
        for track in active:
            x, y, w, h = track.box
            color = (55, 225, 125)

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            label = f"P{track.track_id:03d} | tracked"

            cv2.rectangle(
                image,
                (x, max(0, y - 27)),
                (x + min(w, 190), y),
                color,
                -1
            )

            cv2.putText(
                image,
                label,
                (x + 5, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (8, 20, 18),
                1,
                cv2.LINE_AA
            )

        # Display the live face count.
        cv2.rectangle(
            image,
            (10, 10),
            (220, 48),
            (12, 25, 42),
            -1
        )

        cv2.putText(
            image,
            f"LIVE | Faces: {len(boxes)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (90, 245, 160),
            2,
            cv2.LINE_AA
        )

        # Update statistics safely for the Streamlit dashboard.
        with self._lock:
            self.frame_count += 1
            self._active_count = len(boxes)

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    def snapshot(self) -> dict:
        """Return the latest webcam statistics."""

        with self._lock:
            return {
                "faces_now": self._active_count,
                "frames_processed": self.frame_count,
                "detector": self._backend,
            }
