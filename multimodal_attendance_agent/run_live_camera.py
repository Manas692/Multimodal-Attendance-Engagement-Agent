"""Optional local webcam preview. Press q to stop. No frames are saved."""
import cv2
from core.vision import VisionAnalyzer, FaceTracker


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open webcam. Check camera permissions or use a recorded video in the dashboard.")
    detector, tracker = VisionAnalyzer(), FaceTracker()
    fps = camera.get(cv2.CAP_PROP_FPS) or 25.0
    frame_no = 0
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        boxes = detector.detect(frame)
        tracks = tracker.update(boxes, frame_no / fps, 1.0 / fps)
        for track in tracks:
            x, y, w, h = track.box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 200, 80), 2)
            cv2.putText(frame, f"{track.track_id}", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 200, 80), 2)
        cv2.imshow("Anonymous face tracking - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        frame_no += 1
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
