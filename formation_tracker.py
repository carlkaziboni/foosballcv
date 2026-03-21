"""
formation_tracker.py
--------------------
Assigns detected foosball figures to the eight known rods and classifies
each rod as belonging to the player (yellow) or opponent (blue) team.

Known formation – rod order left → right (player's perspective):
  Rod 0  Player  Goalie    (1 figure)
  Rod 1  Player  Attack    (3 figures)
  Rod 2  Opp.    Defense   (3 figures)
  Rod 3  Player  Midfield  (4 figures)
  Rod 4  Opp.    Midfield  (4 figures)
  Rod 5  Player  Defense   (3 figures)
  Rod 6  Opp.    Attack    (3 figures)
  Rod 7  Opp.    Goalie    (1 figure)

Classification strategy (two independent signals):
  1. Colour: HSV mask on each figure ROI → 'player' / 'opponent' / 'unknown'
  2. Formation position: x-clustering into 8 rods → expected team from the
     table above.  This is used as the fallback when colour is uncertain.

Tune YELLOW_LO/HI and BLUE_LO/HI below to match your specific table.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field

# ──────────────────────────────────────────────────────────────────────────────
# Formation definition
# ──────────────────────────────────────────────────────────────────────────────

NUM_RODS = 8

# (short_label, team, expected_figure_count)
FORMATION: list[tuple[str, str, int]] = [
    ("P-Goal", "player",   1),
    ("P-Atk",  "player",   3),
    ("O-Def",  "opponent", 3),
    ("P-Mid",  "player",   4),
    ("O-Mid",  "opponent", 4),
    ("P-Def",  "player",   3),
    ("O-Atk",  "opponent", 3),
    ("O-Goal", "opponent", 1),
]

# BGR display colours
TEAM_BGR: dict[str, tuple[int, int, int]] = {
    "player":   (0,   210, 255),   # yellow in BGR
    "opponent": (255,  80,  30),   # blue in BGR
    "unknown":  (150, 150, 150),   # grey
}

# ──────────────────────────────────────────────────────────────────────────────
# HSV colour ranges  ← tune these to match your actual table colours
# ──────────────────────────────────────────────────────────────────────────────

# Yellow figures  (H 15-45, decent saturation, decent value)
YELLOW_LO = np.array([15,  70,  70], dtype=np.uint8)
YELLOW_HI = np.array([45, 255, 255], dtype=np.uint8)

# Blue figures  (H 90-135)
BLUE_LO = np.array([90,  60,  40], dtype=np.uint8)
BLUE_HI = np.array([135, 255, 255], dtype=np.uint8)

# Fraction of ROI pixels that must match a colour to be considered conclusive
MIN_COLOR_RATIO = 0.06


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FigureInfo:
    xyxy:       np.ndarray
    cx:         float
    cy:         float
    color_team: str         # 'player', 'opponent', or 'unknown'
    angle:      float | None   # kick angle in degrees (from figure_angle.py)


@dataclass
class RodInfo:
    rod_idx:        int
    label:          str
    expected_team:  str
    expected_count: int
    figures:        list[FigureInfo] = field(default_factory=list)

    @property
    def assigned_team(self) -> str:
        """
        Team determined by colour-majority vote across this rod's figures.
        Falls back to the formation's expected team if colour is inconclusive.
        """
        if not self.figures:
            return self.expected_team
        votes = {"player": 0, "opponent": 0}
        for f in self.figures:
            if f.color_team in votes:
                votes[f.color_team] += 1
        if votes["player"] > votes["opponent"]:
            return "player"
        if votes["opponent"] > votes["player"]:
            return "opponent"
        # Tie or all-unknown → trust formation position
        return self.expected_team


# ──────────────────────────────────────────────────────────────────────────────
# Colour classifier
# ──────────────────────────────────────────────────────────────────────────────

def classify_figure_color(frame: np.ndarray, xyxy) -> str:
    """
    Classify a figure bounding box as 'player' (yellow), 'opponent' (blue),
    or 'unknown' using HSV masking.
    """
    x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return "unknown"

    total = roi.shape[0] * roi.shape[1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    y_px = cv2.countNonZero(cv2.inRange(hsv, YELLOW_LO, YELLOW_HI))
    b_px = cv2.countNonZero(cv2.inRange(hsv, BLUE_LO,   BLUE_HI))

    y_ratio = y_px / total
    b_ratio = b_px / total

    if y_ratio >= MIN_COLOR_RATIO and y_ratio > b_ratio:
        return "player"
    if b_ratio >= MIN_COLOR_RATIO and b_ratio > y_ratio:
        return "opponent"
    return "unknown"


# ──────────────────────────────────────────────────────────────────────────────
# Build figure list from one YOLO result frame
# ──────────────────────────────────────────────────────────────────────────────

def build_figure_list(
    frame:          np.ndarray,
    result,                         # ultralytics Results object
    angle_data:     list,           # [(xyxy, angle|None), ...]  from figure_angle.py
    figure_class_id: int = 1,
) -> list[FigureInfo]:
    """
    Merge YOLO detections, colour classification, and pre-computed kick angles
    into a flat list of FigureInfo objects.
    """
    # Build angle lookup keyed on box top-left pixel (close enough for dedup)
    angle_map: dict[tuple[int, int], float | None] = {}
    for xyxy, ang in angle_data:
        key = (round(float(xyxy[0])), round(float(xyxy[1])))
        angle_map[key] = ang

    figures: list[FigureInfo] = []
    for box in result.boxes:
        if int(box.cls[0]) != figure_class_id:
            continue
        xyxy = box.xyxy[0].cpu().numpy()
        cx = (xyxy[0] + xyxy[2]) / 2.0
        cy = (xyxy[1] + xyxy[3]) / 2.0
        color = classify_figure_color(frame, xyxy)
        angle = angle_map.get((round(float(xyxy[0])), round(float(xyxy[1]))))
        figures.append(FigureInfo(xyxy=xyxy, cx=cx, cy=cy,
                                   color_team=color, angle=angle))
    return figures


# ──────────────────────────────────────────────────────────────────────────────
# Rod assignment  (y-clustering → formation mapping)
#
# Rods run HORIZONTALLY across the frame (goals at top / bottom).
# Different rods sit at different Y positions; figures on the same rod
# share a similar Y and vary in X.
# ──────────────────────────────────────────────────────────────────────────────

def assign_figures_to_rods(
    figures: list[FigureInfo],
    frame_height: int,
) -> list[RodInfo]:
    """
    1. Sort figures by y-coordinate (top → bottom = rod 0 → rod 7).
    2. Split into clusters using adaptive gap detection.
    3. Map each cluster to the nearest unoccupied formation rod based on
       its relative y-position within the detected figure span.

    Returns exactly NUM_RODS RodInfo objects in formation order.
    Empty rods (no figures detected) keep their formation metadata.
    """
    rods = [
        RodInfo(
            rod_idx=i,
            label=FORMATION[i][0],
            expected_team=FORMATION[i][1],
            expected_count=FORMATION[i][2],
        )
        for i in range(NUM_RODS)
    ]

    if not figures:
        return rods

    # ── Step 1: sort by y ────────────────────────────────────────────────────
    sorted_figs = sorted(figures, key=lambda f: f.cy)

    # ── Step 2: gap-based clustering ─────────────────────────────────────────
    y_range = sorted_figs[-1].cy - sorted_figs[0].cy
    # Aim for ~NUM_RODS clusters; require gap ≥ 3 % of frame height minimum
    gap_threshold = max(frame_height * 0.03, y_range / (NUM_RODS * 1.5))

    clusters: list[list[FigureInfo]] = []
    cur: list[FigureInfo] = [sorted_figs[0]]
    for fig in sorted_figs[1:]:
        if fig.cy - cur[-1].cy > gap_threshold:
            clusters.append(cur)
            cur = [fig]
        else:
            cur.append(fig)
    clusters.append(cur)

    # ── Step 3: map clusters → formation rods ────────────────────────────────
    if len(clusters) == 1:
        cy = float(np.mean([f.cy for f in clusters[0]]))
        rel = cy / max(frame_height, 1)
        rod_idx = max(0, min(NUM_RODS - 1, round(rel * (NUM_RODS - 1))))
        rods[rod_idx].figures = clusters[0]
        return rods

    cluster_ys = [float(np.mean([f.cy for f in c])) for c in clusters]
    y_min, y_max = cluster_ys[0], cluster_ys[-1]
    y_span = max(y_max - y_min, 1.0)

    assigned: set[int] = set()
    for cluster, cy in zip(clusters, cluster_ys):
        frac = (cy - y_min) / y_span          # 0 → 1
        raw  = frac * (NUM_RODS - 1)

        # Find nearest unoccupied rod
        for rod_idx in sorted(range(NUM_RODS), key=lambda r: abs(r - raw)):
            if rod_idx not in assigned:
                rods[rod_idx].figures = cluster
                assigned.add(rod_idx)
                break

    return rods


# ──────────────────────────────────────────────────────────────────────────────
# Drawing
# ──────────────────────────────────────────────────────────────────────────────

def draw_formation_overlay(frame: np.ndarray, rods: list[RodInfo]) -> np.ndarray:
    """
    Draw:
      • A colour-coded team dot on every figure.
      • A thin HORIZONTAL rod-guide line + label to the left of each active rod.
      • A compact formation summary bar down the RIGHT edge of the frame
        (one horizontal slot per rod, stacked top → bottom).
    """
    fh, fw = frame.shape[:2]

    # ── Per-rod annotations ───────────────────────────────────────────────────
    for rod in rods:
        if not rod.figures:
            continue

        team  = rod.assigned_team
        color = TEAM_BGR[team]

        rod_cy  = int(np.mean([f.cy for f in rod.figures]))
        left_x  = int(min(f.xyxy[0] for f in rod.figures))
        right_x = int(max(f.xyxy[2] for f in rod.figures))

        # Thin horizontal guide line spanning the rod's figures
        cv2.line(frame, (max(left_x - 18, 0), rod_cy), (right_x, rod_cy),
                 color, 1, cv2.LINE_AA)

        # Rod label to the left of the leftmost figure
        label_x = max(left_x - 55, 2)
        cv2.putText(frame, rod.label,
                    (label_x, rod_cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{len(rod.figures)}/{rod.expected_count}",
                    (label_x, rod_cy + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1, cv2.LINE_AA)

        # Colour dot on each figure centroid
        for fig in rod.figures:
            dot = TEAM_BGR.get(fig.color_team, TEAM_BGR["unknown"])
            fcx, fcy = int(fig.cx), int(fig.cy)
            cv2.circle(frame, (fcx, fcy), 5, dot, -1)
            cv2.circle(frame, (fcx, fcy), 5, (255, 255, 255), 1)

    # ── Formation summary bar (right edge, stacked vertically) ───────────────
    bar_w  = 58
    bar_x0 = fw - bar_w
    slot_h = fh // NUM_RODS

    # Dark background strip
    cv2.rectangle(frame, (bar_x0, 0), (fw, fh), (18, 18, 18), -1)

    for rod in rods:
        sy    = rod.rod_idx * slot_h
        ey    = sy + slot_h
        team  = rod.assigned_team
        color = TEAM_BGR[team]

        # Faint tinted background per slot
        sub  = frame[sy:ey, bar_x0:fw]
        tint = np.full_like(sub, color)
        frame[sy:ey, bar_x0:fw] = cv2.addWeighted(sub, 0.75, tint, 0.25, 0)

        # Slot divider
        cv2.line(frame, (bar_x0, sy), (fw, sy), (60, 60, 60), 1)

        # Label line 1: rod name
        cv2.putText(frame, rod.label,
                    (bar_x0 + 3, sy + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)

        # Label line 2: detected / expected
        count_color = (100, 255, 100) if len(rod.figures) == rod.expected_count else (180, 180, 180)
        cv2.putText(frame, f"{len(rod.figures)}/{rod.expected_count}",
                    (bar_x0 + 3, sy + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, count_color, 1, cv2.LINE_AA)

    return frame
