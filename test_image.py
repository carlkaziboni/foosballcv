"""
test_image.py
-------------
Run all detections on a single image (HEIC, JPG, PNG, etc.) and display
the annotated result.  Also saves a copy as  test_output.jpg.

Usage:
    python test_image.py                       # uses testImage.heic
    python test_image.py path/to/image.heic
    python test_image.py path/to/image.jpg
"""

import sys
import os
import subprocess
import tempfile
import cv2
import numpy as np
from ultralytics import YOLO

from ball_tracker      import KalmanBallTracker, draw_ball_overlay
from figure_angle      import estimate_angles_for_result, draw_figure_angles
from formation_tracker import (
    build_figure_list,
    assign_figures_to_rods,
    draw_formation_overlay,
    FORMATION,
    TEAM_BGR,
)

# ─────────────────────────────────────────────────────────────────────────────
# Load image (handles HEIC via macOS sips)
# ─────────────────────────────────────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    """Load any image, converting HEIC to a temp JPEG first if needed."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".heic", ".heif"):
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        tmp.close()
        result = subprocess.run(
            ["sips", "-s", "format", "jpeg", path, "--out", tmp.name],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"sips conversion failed:\n{result.stderr}")
        img = cv2.imread(tmp.name)
        os.unlink(tmp.name)
    else:
        img = cv2.imread(path)

    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else "testImage.heic"

    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)

    print(f"Loading: {image_path}")
    frame = load_image(image_path)
    h, w  = frame.shape[:2]
    print(f"  Resolution: {w}×{h}")

    # ── Models ────────────────────────────────────────────────────────────────
    model        = YOLO("runs/detect/train3/weights/best.pt")
    ball_tracker = KalmanBallTracker(
        model_path="runs/detect/train3/weights/best.pt",
        ball_class_id=0,
        conf=0.25,
    )

    # ── Detections ────────────────────────────────────────────────────────────
    print("\nRunning detections…")
    results = model(frame, conf=0.3, verbose=False)
    annotated = results[0].plot()

    # Figure kick angles
    angle_data = estimate_angles_for_result(frame, results[0])
    annotated  = draw_figure_angles(annotated, angle_data)

    # Team + formation
    figures   = build_figure_list(frame, results[0], angle_data)
    rods      = assign_figures_to_rods(figures, frame_height=h)
    annotated = draw_formation_overlay(annotated, rods)

    # Ball tracker (single frame — no Kalman history, but detection still runs)
    predicted_pos, detected_box, coasting, _ = ball_tracker.update(frame)
    annotated = draw_ball_overlay(
        annotated, predicted_pos, detected_box, coasting,
        trail=ball_tracker.trail, speed=ball_tracker.speed,
    )

    # ── Console summary ───────────────────────────────────────────────────────
    total_det = len(results[0].boxes)
    print(f"\n{'─'*55}")
    print(f"  Total detections : {total_det}")

    balls   = [b for b in results[0].boxes if int(b.cls[0]) == 0]
    figures_raw = [b for b in results[0].boxes if int(b.cls[0]) == 1]
    print(f"  Balls detected   : {len(balls)}")
    print(f"  Figures detected : {len(figures_raw)}")

    if predicted_pos:
        px, py = predicted_pos
        status = "coasting" if coasting else "tracked"
        spd    = f"  speed={ball_tracker.speed:.1f}px" if ball_tracker.speed else ""
        print(f"  Ball position    : ({px}, {py})  [{status}{spd}]")
    else:
        print(f"  Ball position    : not detected")

    print(f"\n  Formation breakdown:")
    print(f"  {'Rod':<4} {'Label':<9} {'Team':<10} {'Det':>3}/{'Exp':<4}  Angles")
    print(f"  {'─'*50}")
    for rod in rods:
        angles_str = ""
        if rod.figures:
            ang_vals = [f"{f.angle:+.0f}°" for f in rod.figures if f.angle is not None]
            angles_str = "  " + "  ".join(ang_vals) if ang_vals else ""
        exp_mark = "✓" if len(rod.figures) == rod.expected_count else " "
        print(f"  {rod.rod_idx:<4} {rod.label:<9} {rod.assigned_team:<10} "
              f"{len(rod.figures):>3}/{rod.expected_count:<4}{exp_mark}{angles_str}")

    print(f"{'─'*55}\n")

    # ── Save output ───────────────────────────────────────────────────────────
    out_path = "test_output.jpg"
    cv2.imwrite(out_path, annotated)
    print(f"Saved annotated image → {out_path}")

    # ── Display ───────────────────────────────────────────────────────────────
    # Resize for display if the image is very large
    max_display = 1280
    disp = annotated
    if w > max_display:
        scale = max_display / w
        disp  = cv2.resize(annotated, (max_display, int(h * scale)))

    print("Showing result — press any key to close.")
    cv2.imshow("Foosball Test — press any key to close", disp)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
