"""Offline face detection and lightweight anonymous multi-object tracking.

This module detects faces but does not identify people. Track IDs are temporary
within one processed session and must not be treated as real-world identities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


def _iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


@dataclass
class Track:
    track_id: int
    box: Box
    first_seen: float
    last_seen: float
    frames_seen: int = 1
    motion_total: float = 0.0
    last_center: Tuple[float, float] = (0.0, 0.0)
    visible_seconds: float = 0.0
    motion_samples: int = 0
    missed_frames: int = 0

    @property
    def duration(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

    @property
    def mean_motion(self) -> float:
        return self.motion_total / max(1, self.motion_samples)


class FaceTracker:
    """Greedy IoU tracker suitable for a local classroom prototype."""

    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 8):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1

    def update(self, boxes: List[Box], timestamp: float, frame_step: float) -> List[Track]:
        active_ids = list(self.tracks)
        used_ids = set()
        # Match detections to the best available existing track.
        for box in boxes:
            best_id, best_score = None, 0.0
            for track_id in active_ids:
                if track_id in used_ids:
                    continue
                score = _iou(self.tracks[track_id].box, box)
                if score > best_score:
                    best_id, best_score = track_id, score
            if best_id is not None and best_score >= self.iou_threshold:
                track = self.tracks[best_id]
                cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
                oldx, oldy = track.last_center
                track.motion_total += float(np.hypot(cx - oldx, cy - oldy))
                track.motion_samples += 1
                track.box = box
                track.last_center = (cx, cy)
                track.last_seen = timestamp
                track.frames_seen += 1
                track.visible_seconds += max(0.0, frame_step)
                track.missed_frames = 0
                used_ids.add(best_id)
            else:
                track_id = self.next_id
                self.next_id += 1
                cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
                self.tracks[track_id] = Track(
                    track_id=track_id, box=box, first_seen=timestamp,
                    last_seen=timestamp, last_center=(cx, cy),
                    visible_seconds=max(0.0, frame_step)
                )
                used_ids.add(track_id)
        for track_id in list(self.tracks):
            if track_id not in used_ids:
                self.tracks[track_id].missed_frames += 1
                # Retain stale tracks in the session summary so short occlusions
                # or a participant leaving near the end do not erase attendance.
        return list(self.tracks.values())


class VisionAnalyzer:
    def __init__(self, min_face_size: Tuple[int, int] = (35, 35)):
        self.min_face_size = min_face_size
        self.mp_detector = None
        # Prefer MediaPipe when it is installed; retain OpenCV Haar as a
        # dependency-light fallback for offline environments.
        try:
            import mediapipe as mp  # optional dependency
            self.mp_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.5
            )
            self.backend = "MediaPipe"
        except Exception:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self.detector = cv2.CascadeClassifier(str(cascade_path))
            if self.detector.empty():
                raise RuntimeError("Neither MediaPipe nor OpenCV Haar face detection is available.")
            self.backend = "OpenCV Haar"

    def detect(self, frame: np.ndarray) -> List[Box]:
        height, width = frame.shape[:2]
        if self.mp_detector is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.mp_detector.process(rgb)
            boxes = []
            for detection in (result.detections or []):
                rel = detection.location_data.relative_bounding_box
                x = max(0, int(rel.xmin * width))
                y = max(0, int(rel.ymin * height))
                w = min(width - x, int(rel.width * width))
                h = min(height - y, int(rel.height * height))
                if w >= self.min_face_size[0] and h >= self.min_face_size[1]:
                    boxes.append((x, y, w, h))
            return boxes
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        found = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=self.min_face_size, flags=cv2.CASCADE_SCALE_IMAGE
        )
        return [tuple(map(int, b)) for b in found]


def analyze_video(
    video_path: str,
    presence_threshold: float = 3.0,
    sample_every_n_frames: int = 3,
    max_frames: Optional[int] = None,
) -> tuple[list[dict], list[dict], dict]:
    """Return per-track attendance, time-series observations, and metadata."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the selected video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if frame_count else 0.0
    analyzer, tracker = VisionAnalyzer(), FaceTracker()
    observations: list[dict] = []
    frame_index = 0
    processed = 0
    previous_centers: Dict[int, Tuple[float, float]] = {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % max(1, sample_every_n_frames) == 0:
            timestamp = frame_index / fps
            boxes = analyzer.detect(frame)
            tracks = tracker.update(boxes, timestamp, sample_every_n_frames / fps)
            for track in tracks:
                x, y, w, h = track.box
                observations.append({
                    "timestamp_seconds": round(timestamp, 3),
                    "participant_id": f"P{track.track_id:03d}",
                    "face_detected": 1,
                    "x": x, "y": y, "width": w, "height": h,
                    "motion_pixels": round(track.mean_motion, 3),
                })
            processed += 1
            if max_frames and processed >= max_frames:
                break
        frame_index += 1
    cap.release()
    attendance = []
    for track in tracker.tracks.values():
        attendance.append({
            "participant_id": f"P{track.track_id:03d}",
            "first_seen_seconds": round(track.first_seen, 2),
            "last_seen_seconds": round(track.last_seen, 2),
            "presence_seconds": round(track.visible_seconds, 2),
            "frames_seen": track.frames_seen,
            "mean_motion_pixels": round(track.mean_motion, 2),
            "attendance": "Present" if track.visible_seconds >= presence_threshold else "Below threshold",
        })
    attendance.sort(key=lambda row: row["participant_id"])
    cap_meta = {"fps": round(float(fps), 2), "duration_seconds": round(duration, 2),
                "frames_processed": processed, "sample_every_n_frames": sample_every_n_frames}
    return attendance, observations, cap_meta
