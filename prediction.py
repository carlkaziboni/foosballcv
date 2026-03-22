import cv2
from ultralytics import YOLO
import time
import json
import asyncio
import websockets

from ball_tracker      import KalmanBallTracker, draw_ball_overlay
from figure_angle      import estimate_angles_for_result, draw_figure_angles
from formation_tracker import (
    build_figure_list,
    assign_figures_to_rods,
    unify_rod_angles,
    draw_formation_overlay,
)
from obs_builder       import ObsBuilder
from rod_detector      import detect_rod_ys, draw_rod_lines
from table_geometry    import (build_homography, project_all_positions,
                               refine_formation_by_geometry, draw_ghost_overlay,
                               get_formation_data)

# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

# Main detector: ball (class 0) + figures (class 1)
model = YOLO("runs/detect/train3/weights/best.pt")

# RL policy (set path to your trained model; set to None to disable)
RL_MODEL_PATH = None   # e.g. "models/foosball_protagonist.zip"
rl_model = None
if RL_MODEL_PATH is not None:
    try:
        from stable_baselines3 import PPO
        rl_model = PPO.load(RL_MODEL_PATH)
        print(f"RL model loaded: {RL_MODEL_PATH}")
    except Exception as e:
        print(f"[WARN] Could not load RL model: {e}")

# Dedicated ball tracker with Kalman filter (ball-class-only inference)
ball_tracker = KalmanBallTracker(
    model_path="runs/detect/train3/weights/best.pt",
    ball_class_id=0,
    conf=0.25,
    max_coasted_frames=12,
)

# ─────────────────────────────────────────────────────────────────────────────
# WebSocket setup
# ─────────────────────────────────────────────────────────────────────────────

WS_URL = "ws://localhost:8080"
ws = None
sequence_num = 0

async def send_ball_position(x, y, seq):
    global ws
    try:
        if ws is None:
            ws = await websockets.connect(WS_URL)

        message = json.dumps({
            "type": "ball_position",
            "x": float(x),
            "y": float(y),
            "sequenceNum": seq
        })
        await ws.send(message)
    except Exception as e:
        print(f"WebSocket error: {e}")

# Calibration values
TABLE_X_MIN = 10.1
TABLE_X_MAX = 627.0
TABLE_Y_MIN = 13.7
TABLE_Y_MAX = 401.6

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

obs_builder = ObsBuilder()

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

        # ── 2. Rod detection (chrome/silver colour mask) ───────────────────────
        rod_ys        = detect_rod_ys(frame)
        annotated     = draw_rod_lines(annotated, rod_ys)

        # ── 3. Figure kick-angle estimation ───────────────────────────────────
        angle_data    = estimate_angles_for_result(frame, results[0])
        annotated     = draw_figure_angles(annotated, angle_data)

        # ── 4. Team classification + formation assignment ─────────────────────
        figures       = build_figure_list(frame, results[0], angle_data)
        rods          = assign_figures_to_rods(figures, frame_height=h, rod_ys=rod_ys)
        unify_rod_angles(rods)   # all figures on the same rod share one consensus angle

        # ── 4b. Refine assignment + ghost overlay ─────────────────────────────
        H = build_homography(rods)
        if H is not None:
            rods     = refine_formation_by_geometry(figures, H)
            H        = build_homography(rods)          # rebuild from refined rods
        if H is not None:
            expected_img = project_all_positions(H)
            annotated    = draw_ghost_overlay(annotated, expected_img, rods)

        annotated     = draw_formation_overlay(annotated, rods)

        # ── 5. Dedicated ball tracker with Kalman filter ──────────────────────
        predicted_pos, detected_box, coasting, _ = ball_tracker.update(frame)
        annotated = draw_ball_overlay(
            annotated,
            predicted_pos,
            detected_box,
            coasting,
            trail=ball_tracker.trail,
            speed=ball_tracker.speed,
        )

        # Send ball position via WebSocket
        if predicted_pos is not None:
            x, y = predicted_pos

            if (TABLE_X_MIN < x < TABLE_X_MAX) and (TABLE_Y_MIN < y < TABLE_Y_MAX):
                # Map camera coordinates to table coordinates
                mapped_x = 640 - ((x - TABLE_X_MIN) / (TABLE_X_MAX - TABLE_X_MIN)) * 640
                mapped_y = ((y - TABLE_Y_MIN) / (TABLE_Y_MAX - TABLE_Y_MIN)) * 480
                asyncio.run(send_ball_position(mapped_x, mapped_y, sequence_num))
                sequence_num += 1

        # ── 6. Build RL observation + run policy ──────────────────────────────
        obs = obs_builder.update(ball_tracker, rods, H)
        action = None
        if obs is not None and rl_model is not None:
            action, _ = rl_model.predict(obs, deterministic=True)

        # ── 7. FPS ────────────────────────────────────────────────────────────
        frame_count += 1
        elapsed = time.time() - fps_time
        if elapsed >= 1.0:
            fps         = frame_count / elapsed
            frame_count = 0
            fps_time    = time.time()

        # ── 8. HUD ────────────────────────────────────────────────────────────
        detection_count = len(results[0].boxes)
        ball_status     = ("Coasting" if coasting
                           else ("Tracked" if predicted_pos else "Lost"))
        obs_status      = "ready" if obs is not None else "waiting"

        cv2.putText(annotated, f"FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, f"Detections: {detection_count}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated, f"Ball: {ball_status}",
                    (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.putText(annotated, f"Obs: {obs_status}",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)
        if action is not None:
            act_str = " ".join(f"{v:+.2f}" for v in action)
            cv2.putText(annotated, f"Act: {act_str}",
                        (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        cv2.imshow("Foosball Detection - Real-time", annotated)

        # Console log every 30 ticks
        if frame_count % 30 == 0:
            print(f"Frame {frame_count}: {detection_count} det | "
                  f"FPS {fps:.1f} | Ball: {ball_status}")
            formation_data = get_formation_data(rods, H)
            for s in formation_data:
                pos_str = "  ".join(f"({x:.0f},{y:.0f})" for x, y in s.expected_positions)
                ang_str = f"{s.angle_deg:+.1f}°" if s.angle_deg is not None else "n/a"
                print(f"  {s.label:<8} | {pos_str or 'no homography':<55} | {ang_str}")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nQuitting…")
            break

except KeyboardInterrupt:
    print("\nInterrupted by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")
