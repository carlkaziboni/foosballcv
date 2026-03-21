import cv2
import numpy as np
from ultralytics import YOLO
import time

from ball_tracker      import KalmanBallTracker, draw_ball_overlay
from figure_angle      import estimate_angles_for_result, draw_figure_angles
from formation_tracker import (
    build_figure_list,
    assign_figures_to_rods,
    draw_formation_overlay,
)

# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

# Main detector: ball (class 0) + figures (class 1)
model = YOLO("runs/detect/train3/weights/best.pt")

# Dedicated ball tracker with Kalman filter (ball-class-only inference)
ball_tracker = KalmanBallTracker(
    model_path="runs/detect/train3/weights/best.pt",
    ball_class_id=0,
    conf=0.25,
    max_coasted_frames=12,
)

# ─────────────────────────────────────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────────────────────────────────────

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("Error: Cannot open webcam.")
    exit()

print("Starting real-time detection. Press 'q' to quit.")
print("=" * 60)

frame_count = 0
fps_time    = time.time()
fps         = 0.0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # ── 1. Main YOLO detection (ball + figures) ───────────────────────────
        results       = model(frame, conf=0.3, verbose=False)
        annotated     = results[0].plot()

        # ── 2. Figure kick-angle estimation ───────────────────────────────────
        angle_data    = estimate_angles_for_result(frame, results[0])
        annotated     = draw_figure_angles(annotated, angle_data)

        # ── 3. Team classification + formation assignment ─────────────────────
        figures       = build_figure_list(frame, results[0], angle_data)
        rods          = assign_figures_to_rods(figures, frame_height=h)
        annotated     = draw_formation_overlay(annotated, rods)

        # ── 4. Dedicated ball tracker with Kalman filter ──────────────────────
        predicted_pos, detected_box, coasting, _ = ball_tracker.update(frame)
        annotated = draw_ball_overlay(
            annotated,
            predicted_pos,
            detected_box,
            coasting,
            trail=ball_tracker.trail,
            speed=ball_tracker.speed,
        )

        # ── 5. FPS ────────────────────────────────────────────────────────────
        frame_count += 1
        elapsed = time.time() - fps_time
        if elapsed >= 1.0:
            fps         = frame_count / elapsed
            frame_count = 0
            fps_time    = time.time()

        # ── 6. HUD ────────────────────────────────────────────────────────────
        detection_count = len(results[0].boxes)
        ball_status     = ("Coasting" if coasting
                           else ("Tracked" if predicted_pos else "Lost"))

        cv2.putText(annotated, f"FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, f"Detections: {detection_count}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated, f"Ball: {ball_status}",
                    (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.imshow("Foosball Detection - Real-time", annotated)

        # Console log every 30 ticks
        if frame_count % 30 == 0:
            print(f"Frame {frame_count}: {detection_count} det | "
                  f"FPS {fps:.1f} | Ball: {ball_status}")
            for rod in rods:
                if rod.figures:
                    print(f"  Rod {rod.rod_idx} {rod.label} "
                          f"[{rod.assigned_team}] "
                          f"{len(rod.figures)}/{rod.expected_count} figures")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nQuitting…")
            break

except KeyboardInterrupt:
    print("\nInterrupted by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")
