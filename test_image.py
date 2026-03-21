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
    compute_rod_slope,
    FORMATION,
    TEAM_BGR,
)
from rod_detector      import detect_rod_ys, draw_rod_lines, silver_debug_mask
from table_geometry    import (build_homography, project_all_positions,
                               refine_formation_by_geometry, draw_ghost_overlay)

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

    # Rod detection (chrome/silver mask)
    rod_ys    = detect_rod_ys(frame)
    annotated = draw_rod_lines(annotated, rod_ys)
    print(f"  Rods detected    : {len(rod_ys)}  Y-positions: {rod_ys}")

    # Figure kick angles
    angle_data = estimate_angles_for_result(frame, results[0])
    annotated  = draw_figure_angles(annotated, angle_data)

    # Team + formation
    figures   = build_figure_list(frame, results[0], angle_data)
    rods      = assign_figures_to_rods(figures, frame_height=h, rod_ys=rod_ys)

    # Refine assignment by majority (snap each figure to nearest projected rod)
    H = build_homography(rods)
    if H is not None:
        rods = refine_formation_by_geometry(figures, H)
        H    = build_homography(rods)          # rebuild from refined rods
    if H is not None:
        expected_img = project_all_positions(H)
        annotated    = draw_ghost_overlay(annotated, expected_img, rods)
    else:
        print("  [geometry] Not enough well-detected rods to build homography")

    annotated = draw_formation_overlay(annotated, rods)

    # Colour-classification diagnostics (first figure per rod)
    print("\n  Colour ratios per rod (first figure):")
    print(f"  {'Rod':<4} {'Label':<9} {'yellow':>7} {'white':>7} {'red':>7} {'blue':>7}  classified")
    import cv2 as _cv2
    from formation_tracker import (YELLOW_LO, YELLOW_HI, WHITE_LO, WHITE_HI,
                                   RED_LO1, RED_HI1, RED_LO2, RED_HI2,
                                   BLUE_LO, BLUE_HI)
    for rod in rods:
        if not rod.figures:
            continue
        f   = rod.figures[0]
        x1, y1, x2, y2 = int(f.xyxy[0]), int(f.xyxy[1]), int(f.xyxy[2]), int(f.xyxy[3])
        roi = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
        if roi.size == 0:
            continue
        total = roi.shape[0] * roi.shape[1]
        hsv   = _cv2.cvtColor(roi, _cv2.COLOR_BGR2HSV)
        y_r = _cv2.countNonZero(_cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)) / total
        w_r = _cv2.countNonZero(_cv2.inRange(hsv, WHITE_LO,  WHITE_HI))  / total
        r_r = (_cv2.countNonZero(_cv2.inRange(hsv, RED_LO1, RED_HI1))
             + _cv2.countNonZero(_cv2.inRange(hsv, RED_LO2, RED_HI2))) / total
        b_r = _cv2.countNonZero(_cv2.inRange(hsv, BLUE_LO,   BLUE_HI))  / total
        print(f"  {rod.rod_idx:<4} {rod.label:<9} "
              f"{y_r:>7.3f} {w_r:>7.3f} {r_r:>7.3f} {b_r:>7.3f}  "
              f"→ {rod.figures[0].color_team}")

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

    # ── Rod angles + formation breakdown ──────────────────────────────────────
    _, global_angle = compute_rod_slope(rods)

    print(f"\n  Formation breakdown:")
    print(f"  {'Rod':<4} {'Label':<9} {'Team':<10} {'Det':>3}/{'Exp':<4} {'RodAngle':>9}  Fig-angles")
    print(f"  {'─'*75}")
    for rod in rods:
        # Per-rod angle from its own figures (shows contribution to global estimate)
        if len(rod.figures) >= 2:
            xs = np.array([f.cx for f in rod.figures], dtype=np.float64)
            ys = np.array([f.cy for f in rod.figures], dtype=np.float64)
            x_span = xs.max() - xs.min()
            if x_span > 5:
                rod_slope = float(np.polyfit(xs, ys, 1)[0])
                rod_angle_str = f"{np.degrees(np.arctan(rod_slope)):+.2f}°"
            else:
                rod_angle_str = "  (1 axis)"
        elif len(rod.figures) == 1:
            rod_angle_str = f"{global_angle:+.2f}°*"
        else:
            rod_angle_str = "       —"

        ang_vals = [f"{f.angle:+.0f}°" for f in rod.figures if f.angle is not None]
        fig_angles_str = "  " + "  ".join(ang_vals) if ang_vals else ""
        exp_mark = "✓" if len(rod.figures) == rod.expected_count else " "
        print(f"  {rod.rod_idx:<4} {rod.label:<9} {rod.assigned_team:<10} "
              f"{len(rod.figures):>3}/{rod.expected_count:<4}{exp_mark} "
              f"{rod_angle_str:>9}  {fig_angles_str}")

    print(f"\n  Global rod angle : {global_angle:+.2f}°  (* = global used for single-figure rods)")

    # ── Predicted positions per rod ───────────────────────────────────────────
    if H is not None:
        print(f"\n  Predicted positions (px)  [from physical geometry + homography]:")
        print(f"  {'Rod':<4} {'Label':<9}  Expected positions (x, y)")
        print(f"  {'─'*70}")
        for rod in rods:
            pos_strs = [f"({int(x)},{int(y)})" for x, y in expected_img[rod.rod_idx]]
            print(f"  {rod.rod_idx:<4} {rod.label:<9}  {' '.join(pos_strs)}")
    else:
        print("\n  [geometry] Homography not available — predicted positions unavailable")

    print(f"\n{'─'*55}\n")

    # ── Save output ───────────────────────────────────────────────────────────
    out_path = "test_output.jpg"
    cv2.imwrite(out_path, annotated)
    print(f"Saved annotated image → {out_path}")

    # Save rod-detector debug mask so colour ranges can be tuned visually
    debug_mask = silver_debug_mask(frame)
    # Draw detected rod lines on the debug mask too
    for y in rod_ys:
        cv2.line(debug_mask, (0, y), (w, y), (0, 0, 255), 3)
    debug_path = "test_rod_mask.jpg"
    cv2.imwrite(debug_path, debug_mask)
    print(f"Saved rod debug mask    → {debug_path}  (white=silver, red=detected rod)")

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
