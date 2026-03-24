"""
run_ball_tracker.py
-------------------
Standalone ball-tracker script.
Opens the webcam, runs KalmanBallTracker on every frame, and displays
the result. Press 'q' to quit.
"""

import cv2
import time
from ball_tracker import KalmanBallTracker, draw_ball_overlay

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH         = "runs/detect/train3/weights/best.pt"
BALL_CLASS_ID      = 0
CONF               = 0.25
MAX_COASTED_FRAMES = 12
CAMERA_INDEX       = 0
# ─────────────────────────────────────────────────────────────────────────────

tracker = KalmanBallTracker(
    model_path=MODEL_PATH,
    ball_class_id=BALL_CLASS_ID,
    conf=CONF,
    max_coasted_frames=MAX_COASTED_FRAMES,
)

cap = cv2.VideoCapture(CAMERA_INDEX)
for _w, _h in [(1600, 1200), (1280, 960), (1024, 768)]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  _w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, _h)
    if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (_w, _h):
        break
cap.set(cv2.CAP_PROP_FPS,   30)
cap.set(cv2.CAP_PROP_ZOOM, 100)

FRAME_ROTATE = cv2.ROTATE_90_CLOCKWISE

PROC_W = 960
_cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
_cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
PROC_H = int(PROC_W * _cap_w / _cap_h)
print(f"Capture: {_cap_w}×{_cap_h}  →  rotated & resized to: {PROC_W}×{PROC_H}")

if not cap.isOpened():
    print("Error: Cannot open webcam.")
    exit()

print("Ball tracker running. Press 'q' to quit.")

frame_count = 0
fps_time    = time.time()
fps         = 0.0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        frame = cv2.rotate(frame, FRAME_ROTATE)
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (PROC_W, PROC_H))

        predicted_pos, detected_box, coasting, _ = tracker.update(frame)

        annotated = draw_ball_overlay(
            frame.copy(),
            predicted_pos,
            detected_box,
            coasting,
            trail=tracker.trail,
            speed=tracker.speed,
        )

        # FPS counter
        frame_count += 1
        elapsed = time.time() - fps_time
        if elapsed >= 1.0:
            fps         = frame_count / elapsed
            frame_count = 0
            fps_time    = time.time()

        # HUD
        ball_status = ("Coasting" if coasting
                       else ("Tracked" if predicted_pos else "Lost"))
        cv2.putText(annotated, f"FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, f"Ball: {ball_status}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        if predicted_pos:
            cv2.putText(annotated, f"Pos: {predicted_pos}",
                        (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)
        if tracker.speed is not None:
            cv2.putText(annotated, f"Speed: {tracker.speed:.1f} px/f",
                        (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

        cv2.imshow("Ball Tracker", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Stopped.")
