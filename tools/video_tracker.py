#!/usr/bin/env python3
"""Dense audio-visual dual-hand tracker for fretted instruments (MediaPipe Hands + OpenCV).

Replaces sparse manual fretboard spot-checks with continuous video tracking:
- Auto-calibrates the neck axis and fret scale (1 - 2^(-n/12) equal-temperament spacing)
  from either `manifest["video_positions"]["neck_bbox"]` or fretting-hand landmark PCA.
- Tracks the **fretting hand** across the full video to produce a smoothed continuous
  `(time_sec -> index_fret, confidence)` trajectory and segment-level observations.
- Tracks the **picking/strumming hand** perpendicular to the neck axis to detect visual
  downstrokes/upstrokes, stroke amplitude, and `strum` vs `fingerstyle` style classification.

Usage:
    tools/.venv/bin/python tools/video_tracker.py transcriptions/<slug>
    tools/.venv/bin/python tools/video_tracker.py transcriptions/<slug> --fps 12 --write-observations
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from extract_frames import find_video
from manifest import emit_error, emit_json, load_manifest, save_manifest, source_time_offset


# --------------------------------------------------------------------------------------------------
# Equal-temperament fretboard geometry (pure numpy/math — unit-testable without OpenCV/MediaPipe)
# --------------------------------------------------------------------------------------------------


def fret_position_ratio(fret: float) -> float:
    """Normalized distance from nut (0.0) to fret ``n`` along a standard 12-TET string scale."""
    return 1.0 - (2.0 ** (-float(fret) / 12.0))


def _projective_c(
    ref_fret: float,
    anchor_u: float | None,
    anchor_fret: float | None,
) -> float:
    if (
        anchor_u is not None
        and anchor_fret is not None
        and 0.02 < float(anchor_u) < 0.98
        and 0.0 < float(anchor_fret) < float(ref_fret)
    ):
        u1 = float(anchor_u)
        s1 = fret_position_ratio(anchor_fret)
        s_ref = fret_position_ratio(ref_fret)
        denom = u1 * (s1 - s_ref)
        c = (s_ref * u1 - s1) / denom if abs(denom) > 1e-6 else 0.0
        return float(np.clip(c, -0.72, 3.0))
    return 0.0


def neck_u_to_fret(
    u: float,
    *,
    ref_fret: float = 12.0,
    capo: int = 0,
    max_fret: int = 18,
    anchor_u: float | None = None,
    anchor_fret: float | None = None,
) -> float:
    """Map normalized position ``u in [0, 1]`` along the calibrated neck span (nut -> ref_fret)
    to a continuous fret number relative to the capo.

    When ``anchor_u`` and ``anchor_fret`` are provided (e.g. the capo or 5th/7th fret marker dot),
    applies an exact 1D projective homography ``s(u) = s_ref * (1 + c) * u / (1 + c * u)`` to
    eliminate perspective foreshortening from close-up wide-angle camera lenses.
    """
    u_clamped = float(np.clip(u, 0.0, 1.35))
    s_ref = fret_position_ratio(ref_fret)
    c = _projective_c(ref_fret, anchor_u, anchor_fret)
    if abs(c) > 1e-9:
        frac = (s_ref * (1.0 + c) * u_clamped) / max(1e-6, 1.0 + c * u_clamped)
    else:
        frac = u_clamped * s_ref
    frac = min(0.95, max(0.0, frac))
    abs_fret = -12.0 * math.log2(max(1e-6, 1.0 - frac))
    rel_fret = max(0.0, abs_fret - float(capo))
    return float(min(float(max_fret), rel_fret))


def fret_to_neck_u(
    abs_fret: float,
    *,
    ref_fret: float = 12.0,
    anchor_u: float | None = None,
    anchor_fret: float | None = None,
) -> float:
    """Exact inverse of ``neck_u_to_fret``: map absolute fret number to normalized ``u`` along nut -> ref."""
    s = fret_position_ratio(abs_fret)
    s_ref = fret_position_ratio(ref_fret)
    c = _projective_c(ref_fret, anchor_u, anchor_fret)
    denom = s_ref * (1.0 + c) - c * s
    if abs(denom) < 1e-9:
        return 0.0
    return float(s / denom)


def render_calibration_overlay(
    video_path: Path,
    out_path: Path,
    *,
    nut_xy: tuple[float, float],
    ref_xy: tuple[float, float],
    ref_fret: float = 12.0,
    capo: int = 0,
    anchor_u: float | None = None,
    anchor_fret: float | None = None,
    sample_sec: float | None = None,
) -> bool:
    """Render calibrated neck axis and projected 12-TET fret ticks onto a reference video frame.

    Enables a 1-second visual sanity check that projected fret lines align with the real fret wires
    before trusting auto-tracked hand-position observations.
    """
    try:
        import cv2
    except ImportError:
        return False

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total / max(fps, 1.0)
    ts = sample_sec if sample_sec is not None else min(5.0, max(0.5, 0.25 * dur))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, int(round(ts * fps)))))
    ok, img = cap.read()
    cap.release()
    if not ok or img is None:
        return False

    dx = ref_xy[0] - nut_xy[0]
    dy = ref_xy[1] - nut_xy[1]
    length = math.hypot(dx, dy)
    if length < 10.0:
        return False
    # Unit perpendicular vector for drawing fret ticks across the neck
    px, py = -dy / length, dx / length
    tick_half = max(14.0, min(36.0, length * 0.09))

    # Draw neck centerline
    cv2.line(
        img,
        (int(round(nut_xy[0])), int(round(nut_xy[1]))),
        (int(round(ref_xy[0])), int(round(ref_xy[1]))),
        (80, 220, 255),
        2,
        cv2.LINE_AA,
    )

    max_draw = int(round(ref_fret))
    for abs_f in range(0, max_draw + 1):
        u = fret_to_neck_u(abs_f, ref_fret=ref_fret, anchor_u=anchor_u, anchor_fret=anchor_fret)
        cx = nut_xy[0] + u * dx
        cy = nut_xy[1] + u * dy
        p0 = (int(round(cx - tick_half * px)), int(round(cy - tick_half * py)))
        p1 = (int(round(cx + tick_half * px)), int(round(cy + tick_half * py)))
        is_capo = capo > 0 and abs_f == capo
        is_dot = abs_f in (0, 3, 5, 7, 9, 12)
        color = (255, 255, 0) if is_capo else ((0, 230, 255) if is_dot else (220, 220, 220))
        thick = 3 if (is_capo or abs_f in (0, 12)) else (2 if is_dot else 1)
        cv2.line(img, p0, p1, color, thick, cv2.LINE_AA)
        if is_capo or is_dot or abs_f == capo + 1:
            rel_f = abs_f - capo
            lbl = "CAPO" if is_capo else ("NUT" if abs_f == 0 else str(rel_f))
            tx = int(round(cx - (tick_half + 14) * px))
            ty = int(round(cy - (tick_half + 14) * py))
            cv2.putText(img, lbl, (tx - 10, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, lbl, (tx - 10, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    mode_lbl = (
        f"Projective 3-pt (anchor fret {anchor_fret:g}, capo {capo})"
        if anchor_u is not None and anchor_fret is not None
        else f"Orthographic 2-pt (capo {capo}) - pass --anchor-xy/--anchor-fret if ticks drift"
    )
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (15, 15, 20), -1)
    cv2.putText(img, f"Neck Calibration Check @ {ts:.1f}s | {mode_lbl}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 240, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92]))


def project_point_onto_neck(
    px: float,
    py: float,
    nut_xy: tuple[float, float],
    ref_xy: tuple[float, float],
) -> tuple[float, float]:
    """Project image point (px, py) onto neck vector nut -> ref.

    Returns ``(u, v_perp)`` where ``u`` is normalized distance along the neck (0 at nut, 1 at ref)
    and ``v_perp`` is signed perpendicular offset normalized by neck length.
    """
    dx = ref_xy[0] - nut_xy[0]
    dy = ref_xy[1] - nut_xy[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 0.0, 0.0
    ux, uy = dx / length, dy / length
    rx, ry = px - nut_xy[0], py - nut_xy[1]
    u = (rx * ux + ry * uy) / length
    v_perp = (-rx * uy + ry * ux) / length
    return float(u), float(v_perp)


def smooth_fret_trajectory(
    frames: list[dict[str, Any]],
    window: int = 3,
) -> list[dict[str, Any]]:
    """Apply median smoothing to per-frame fretting-hand fret estimates to reject 1-frame jitter."""
    out = [dict(f) for f in frames]
    half = max(1, window // 2)
    valid_vals = [f.get("index_fret_raw") for f in out]
    for i, f in enumerate(out):
        if f.get("index_fret_raw") is None:
            f["index_fret"] = None
            continue
        nbrs = [
            float(valid_vals[j])
            for j in range(max(0, i - half), min(len(out), i + half + 1))
            if valid_vals[j] is not None
        ]
        f["index_fret"] = round(float(np.median(nbrs)), 2) if nbrs else None
    return out


def classify_picking_style(
    pick_perp_positions: list[tuple[float, float]],
    neck_length_px: float,
) -> dict[str, Any]:
    """Analyze picking/strumming hand motion perpendicular to the neck axis.

    Returns visual stroke events (downstroke/upstroke), motion amplitude, and a
    ``style_suggestion`` (``"strum"`` vs ``"fingerstyle"`` vs ``"unknown"``).
    """
    if len(pick_perp_positions) < 6 or neck_length_px < 10.0:
        return {
            "style_suggestion": "unknown",
            "strokes": [],
            "stroke_rate_hz": 0.0,
            "p90_excursion": 0.0,
        }

    times = np.asarray([p[0] for p in pick_perp_positions], dtype=float)
    pos = np.asarray([p[1] for p in pick_perp_positions], dtype=float)
    dt = np.diff(times)
    valid_dt = np.maximum(dt, 1e-3)
    vel = np.diff(pos) / valid_dt  # normalized neck-lengths per second

    # Adaptive velocity peak detection for visual strokes
    abs_vel = np.abs(vel)
    med_v = float(np.median(abs_vel))
    p90_v = float(np.percentile(abs_vel, 90))
    thresh = max(0.35, med_v + 0.55 * (p90_v - med_v))

    strokes: list[dict[str, Any]] = []
    last_t = -1.0
    for i in range(1, len(abs_vel) - 1):
        if abs_vel[i] >= thresh and abs_vel[i] >= abs_vel[i - 1] and abs_vel[i] >= abs_vel[i + 1]:
            t_ev = float(0.5 * (times[i] + times[i + 1]))
            if t_ev - last_t >= 0.12:
                strokes.append(
                    {
                        "time_sec": round(t_ev, 3),
                        "direction": "down" if vel[i] > 0 else "up",
                        "speed": round(float(abs_vel[i]), 3),
                    }
                )
                last_t = t_ev

    # Local peak-to-peak excursion over 0.5s windows distinguishes wide strum sweeps from tight fingerpicking
    excursions: list[float] = []
    for i in range(len(times)):
        mask = (times >= times[i]) & (times <= times[i] + 0.6)
        if int(np.sum(mask)) >= 3:
            excursions.append(float(np.max(pos[mask]) - np.min(pos[mask])))
    p90_exc = float(np.percentile(excursions, 90)) if excursions else 0.0
    dur = max(1.0, float(times[-1] - times[0]))
    rate = len(strokes) / dur

    # Wide perpendicular sweeps (> 0.14 of neck length) at rhythmic rate -> strum
    if p90_exc >= 0.14 and rate >= 0.8:
        style = "strum"
    elif p90_exc > 0.0:
        style = "fingerstyle"
    else:
        style = "unknown"

    return {
        "style_suggestion": style,
        "strokes": strokes,
        "stroke_rate_hz": round(rate, 2),
        "p90_excursion": round(p90_exc, 4),
    }


def extract_segment_observations(
    smoothed_frames: list[dict[str, Any]],
    *,
    min_segment_sec: float = 0.35,
    shift_frets: float = 1.6,
    time_offset_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Collapse dense per-frame fret estimates into stable position observations for Viterbi priors."""
    valid = [f for f in smoothed_frames if f.get("index_fret") is not None]
    if not valid:
        return []

    segments: list[list[dict[str, Any]]] = [[valid[0]]]
    for f in valid[1:]:
        prev = segments[-1][-1]
        cur_med = float(np.median([float(x["index_fret"]) for x in segments[-1]]))
        if abs(float(f["index_fret"]) - cur_med) >= shift_frets or (float(f["time_sec"]) - float(prev["time_sec"])) > 0.6:
            segments.append([f])
        else:
            segments[-1].append(f)

    obs: list[dict[str, Any]] = []
    idx_counter = 1
    for seg in segments:
        t0 = float(seg[0]["time_sec"]) - time_offset_sec
        t1 = float(seg[-1]["time_sec"]) - time_offset_sec
        if t1 < 0.0:
            continue
        dur = max(0.0, t1 - t0)
        if dur < min_segment_sec and len(seg) < 3:
            continue
        frets = [float(x["index_fret"]) for x in seg]
        med_fret = int(round(float(np.median(frets))))
        spread = float(np.std(frets)) if len(frets) > 1 else 0.0
        conf = "high" if (len(seg) >= 4 and spread <= 0.65) else ("medium" if spread <= 1.2 else "low")
        t_mid = max(0.0, 0.5 * (t0 + t1))
        obs.append(
            {
                "id": f"AUTO{idx_counter:03d}",
                "time_sec": round(t_mid, 3),
                "window_sec": [round(max(0.0, t0), 3), round(max(0.0, t1), 3)],
                "index_fret": med_fret,
                "confidence": conf,
                "unclear": False,
                "source": "mediapipe_video_tracker",
                "note": f"auto-tracked ({len(seg)} frames, std={spread:.2f})",
            }
        )
        idx_counter += 1
    return obs


# --------------------------------------------------------------------------------------------------
# OpenCV + MediaPipe video tracking pipeline
# --------------------------------------------------------------------------------------------------


def _calibrate_neck_endpoints(
    bbox: list[int] | None,
    fretting_pts: list[tuple[float, float]],
    picking_pts: list[tuple[float, float]],
    frame_w: int,
    frame_h: int,
    nut_side: str = "auto",
) -> tuple[tuple[float, float], tuple[float, float], str]:
    """Estimate (nut_xy, ref_fret12_xy, resolved_nut_side) in pixel coordinates."""
    if bbox is not None:
        x0, y0, x1, y1 = [float(v) for v in bbox]
        ym = 0.5 * (y0 + y1)
        left_pt = (x0, ym)
        right_pt = (x1, ym)
    elif len(fretting_pts) >= 4:
        pts = np.asarray(fretting_pts, dtype=float)
        mean = np.mean(pts, axis=0)
        centered = pts - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
        if axis[0] < 0:
            axis = -axis
        proj = centered @ axis
        lo, hi = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
        span = max(float(frame_w) * 0.22, hi - lo)
        c_mid = mean + 0.5 * (lo + hi) * axis
        left_pt = (float(c_mid[0] - 0.55 * span * axis[0]), float(c_mid[1] - 0.55 * span * axis[1]))
        right_pt = (float(c_mid[0] + 0.55 * span * axis[0]), float(c_mid[1] + 0.55 * span * axis[1]))
    else:
        ym = 0.5 * frame_h
        left_pt = (0.15 * frame_w, ym)
        right_pt = (0.65 * frame_w, ym)

    resolved_side = nut_side
    if resolved_side == "auto":
        if fretting_pts and picking_pts:
            fret_x = float(np.median([p[0] for p in fretting_pts]))
            pick_x = float(np.median([p[0] for p in picking_pts]))
            # Nut is on the side OPPOSITE the picking hand (away from the guitar body)
            resolved_side = "left" if fret_x < pick_x else "right"
        else:
            # Standard unmirrored camera facing a right-handed guitarist: neck extends to viewer's right
            resolved_side = "right"

    if resolved_side == "left":
        return left_pt, right_pt, "left"
    return right_pt, left_pt, "right"


def track_video(
    video_path: Path,
    *,
    fps: float = 10.0,
    bbox: list[int] | None = None,
    nut_xy_override: tuple[float, float] | None = None,
    ref_xy_override: tuple[float, float] | None = None,
    anchor_xy: tuple[float, float] | None = None,
    anchor_fret: float | None = None,
    capo: int = 0,
    max_fret: int = 18,
    ref_fret: float = 12.0,
    nut_side: str = "auto",
    left_handed: bool = False,
    time_offset_sec: float = 0.0,
) -> dict[str, Any]:
    """Run MediaPipe Hands dual-hand tracking across ``video_path``."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python-headless and mediapipe are required for video tracking. "
            "Install with: cd tools && uv sync --python 3.11 --extra video"
        ) from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(vid_fps / max(1.0, fps))))

    raw_samples: list[dict[str, Any]] = []
    fretting_pts: list[tuple[float, float]] = []
    picking_pts: list[tuple[float, float]] = []

    mp_hands = mp.solutions.hands
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    ) as hands:
        frame_idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            ts = frame_idx / vid_fps
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            detected: list[dict[str, Any]] = []
            if res.multi_hand_landmarks and res.multi_handedness:
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    label = str(hd.classification[0].label)  # "Left" or "Right"
                    score = float(hd.classification[0].score)
                    idx_tip = (lm.landmark[8].x * frame_w, lm.landmark[8].y * frame_h)
                    idx_mcp = (lm.landmark[5].x * frame_w, lm.landmark[5].y * frame_h)
                    wrist = (lm.landmark[0].x * frame_w, lm.landmark[0].y * frame_h)
                    detected.append(
                        {
                            "label": label,
                            "score": score,
                            "index_tip": idx_tip,
                            "index_mcp": idx_mcp,
                            "wrist": wrist,
                        }
                    )

            # Assign fretting vs picking hand geometrically (MediaPipe handedness assumes selfie/mirrored
            # video, so relying on "Left"/"Right" strings flips hands on normal front-facing cameras).
            fret_hand = None
            pick_hand = None

            def _dist_to_bbox(pt: tuple[float, float], box: list[int]) -> float:
                x0, y0, x1, y1 = [float(v) for v in box]
                dx = max(x0 - pt[0], 0.0, pt[0] - x1)
                dy = max(y0 - pt[1], 0.0, pt[1] - y1)
                return math.hypot(dx, dy)

            if len(detected) == 2:
                if bbox is not None:
                    d0 = _dist_to_bbox(detected[0]["index_tip"], bbox)
                    d1 = _dist_to_bbox(detected[1]["index_tip"], bbox)
                    if d0 <= d1:
                        fret_hand, pick_hand = detected[0], detected[1]
                    else:
                        fret_hand, pick_hand = detected[1], detected[0]
                else:
                    ordered = sorted(detected, key=lambda d: d["wrist"][0])
                    # Unmirrored front-facing camera: right-handed player's fretting hand is on viewer's RIGHT
                    fret_is_left_in_frame = (nut_side == "left") or (nut_side == "auto" and left_handed)
                    if fret_is_left_in_frame:
                        fret_hand, pick_hand = ordered[0], ordered[1]
                    else:
                        pick_hand, fret_hand = ordered[0], ordered[1]
            elif len(detected) == 1:
                d = detected[0]
                if bbox is not None:
                    if _dist_to_bbox(d["index_tip"], bbox) <= 60.0:
                        fret_hand = d
                    else:
                        pick_hand = d
                else:
                    # Without bbox, compare against frame midline using nut_side / handedness
                    fret_is_left_in_frame = (nut_side == "left") or (nut_side == "auto" and left_handed)
                    in_fret_half = (d["wrist"][0] < 0.5 * frame_w) if fret_is_left_in_frame else (d["wrist"][0] >= 0.5 * frame_w)
                    if in_fret_half:
                        fret_hand = d
                    else:
                        pick_hand = d

            if fret_hand is not None:
                fretting_pts.append(fret_hand["index_tip"])
            if pick_hand is not None:
                picking_pts.append(pick_hand["wrist"])

            raw_samples.append(
                {
                    "time_sec": round(ts, 3),
                    "fret_hand": fret_hand,
                    "pick_hand": pick_hand,
                }
            )
            frame_idx += 1

    cap.release()

    if nut_xy_override is not None and ref_xy_override is not None:
        nut_xy = (float(nut_xy_override[0]), float(nut_xy_override[1]))
        ref_xy = (float(ref_xy_override[0]), float(ref_xy_override[1]))
        resolved_side = "left" if nut_xy[0] <= ref_xy[0] else "right"
    else:
        nut_xy, ref_xy, resolved_side = _calibrate_neck_endpoints(
            bbox, fretting_pts, picking_pts, frame_w, frame_h, nut_side=nut_side
        )
    neck_len_px = math.hypot(ref_xy[0] - nut_xy[0], ref_xy[1] - nut_xy[1])
    anchor_u: float | None = None
    if anchor_xy is not None and anchor_fret is not None:
        anchor_u, _ = project_point_onto_neck(anchor_xy[0], anchor_xy[1], nut_xy, ref_xy)

    per_frame: list[dict[str, Any]] = []
    pick_perp_series: list[tuple[float, float]] = []
    for s in raw_samples:
        fh = s["fret_hand"]
        ph = s["pick_hand"]
        fret_raw = None
        u_val = None
        if fh is not None:
            # Project both index tip (8) and index MCP (5); use the point closer to the nut when
            # fingers angle toward the body so hand position is not biased high.
            u_tip, _ = project_point_onto_neck(fh["index_tip"][0], fh["index_tip"][1], nut_xy, ref_xy)
            u_mcp, _ = project_point_onto_neck(fh["index_mcp"][0], fh["index_mcp"][1], nut_xy, ref_xy)
            u_val = min(u_tip, u_mcp) if abs(u_tip - u_mcp) <= 0.14 else u_tip
            fret_raw = round(
                neck_u_to_fret(
                    u_val,
                    ref_fret=ref_fret,
                    capo=capo,
                    max_fret=max_fret,
                    anchor_u=anchor_u,
                    anchor_fret=anchor_fret,
                ),
                2,
            )
        if ph is not None:
            _, v_perp = project_point_onto_neck(ph["wrist"][0], ph["wrist"][1], nut_xy, ref_xy)
            pick_perp_series.append((float(s["time_sec"]), v_perp))
        per_frame.append(
            {
                "time_sec": s["time_sec"],
                "index_fret_raw": fret_raw,
                "neck_u": round(u_val, 3) if u_val is not None else None,
                "has_pick_hand": ph is not None,
            }
        )

    smoothed = smooth_fret_trajectory(per_frame, window=3)
    picking_analysis = classify_picking_style(pick_perp_series, neck_len_px)
    auto_obs = extract_segment_observations(smoothed, time_offset_sec=time_offset_sec)

    return {
        "video": str(video_path.name),
        "video_fps": round(vid_fps, 2),
        "sampled_fps": round(vid_fps / step, 2),
        "frame_size": [frame_w, frame_h],
        "total_video_frames": total_frames,
        "sampled_frames": len(smoothed),
        "fretting_frames_detected": sum(1 for f in smoothed if f.get("index_fret") is not None),
        "picking_frames_detected": len(pick_perp_series),
        "calibration": {
            "nut_xy": [round(nut_xy[0], 1), round(nut_xy[1], 1)],
            "ref_xy": [round(ref_xy[0], 1), round(ref_xy[1], 1)],
            "ref_fret": ref_fret,
            "anchor_xy": [round(anchor_xy[0], 1), round(anchor_xy[1], 1)] if anchor_xy is not None else None,
            "anchor_fret": anchor_fret,
            "anchor_u": round(anchor_u, 4) if anchor_u is not None else None,
            "used_projective_anchor": bool(anchor_u is not None and anchor_fret is not None),
            "nut_side": resolved_side,
            "neck_length_px": round(neck_len_px, 1),
            "used_manifest_bbox": bbox is not None,
        },
        "picking": picking_analysis,
        "auto_observations": auto_obs,
        "frames": smoothed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Dense dual-hand MediaPipe video tracker for fretted instruments")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--fps", type=float, default=10.0, help="Sampling rate in frames/sec (default: 10.0)")
    parser.add_argument("--ref-fret", type=float, default=12.0, help="Fret number at the far end of neck_bbox (default: 12)")
    parser.add_argument("--nut-xy", default="", help="Exact nut pixel coordinates x,y (for angled necks)")
    parser.add_argument("--ref-xy", default="", help="Exact ref-fret pixel coordinates x,y (for angled necks)")
    parser.add_argument("--anchor-xy", default="", help="Optional 3rd collinear pixel point x,y (e.g. capo or 5th/7th dot) for 1D projective perspective correction")
    parser.add_argument("--anchor-fret", type=float, default=None, help="Absolute fret number at --anchor-xy (e.g. 2 for capo 2)")
    parser.add_argument("--nut-side", choices=["auto", "left", "right"], default="auto", help="Which side of the neck is the nut")
    parser.add_argument("--left-handed", action="store_true", help="Player frets with right hand and picks with left hand")
    parser.add_argument(
        "--write-observations",
        action="store_true",
        help="Write auto-tracked position segments into manifest.json video_positions.observations (when no manual observations exist)",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing observations when --write-observations is set")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary")
    args = parser.parse_args()

    def _parse_xy(val: str) -> tuple[float, float] | None:
        if not val.strip():
            return None
        parts = [float(x.strip()) for x in val.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Expected x,y coordinates, got {val!r}")
        return (parts[0], parts[1])

    bundle = Path(args.bundle).resolve()
    try:
        manifest = load_manifest(bundle)
        video = find_video(bundle, manifest)
        nut_xy_ov = _parse_xy(args.nut_xy)
        ref_xy_ov = _parse_xy(args.ref_xy)
        anchor_xy_ov = _parse_xy(args.anchor_xy)
    except Exception as exc:
        emit_error(str(exc), as_json=args.json)
        return 1

    mus = manifest.get("musical", {})
    vp = manifest.setdefault("video_positions", {})
    saved_cal = vp.get("calibration") or {}
    bbox = vp.get("neck_bbox")
    capo = int(mus.get("capo", 0) or 0)
    max_fret = int(mus.get("max_fret", 18) or 18)
    offset = source_time_offset(manifest)

    # Reuse persisted 3-point calibration from manifest.json when CLI flags are omitted
    if nut_xy_ov is None and saved_cal.get("nut_xy"):
        nut_xy_ov = (float(saved_cal["nut_xy"][0]), float(saved_cal["nut_xy"][1]))
    if ref_xy_ov is None and saved_cal.get("ref_xy"):
        ref_xy_ov = (float(saved_cal["ref_xy"][0]), float(saved_cal["ref_xy"][1]))
    if anchor_xy_ov is None and saved_cal.get("anchor_xy"):
        anchor_xy_ov = (float(saved_cal["anchor_xy"][0]), float(saved_cal["anchor_xy"][1]))
    eff_anchor_fret = args.anchor_fret if args.anchor_fret is not None else saved_cal.get("anchor_fret")
    eff_ref_fret = float(args.ref_fret) if args.ref_fret != 12.0 else float(saved_cal.get("ref_fret") or 12.0)

    try:
        report = track_video(
            video,
            fps=args.fps,
            bbox=bbox,
            nut_xy_override=nut_xy_ov,
            ref_xy_override=ref_xy_ov,
            anchor_xy=anchor_xy_ov,
            anchor_fret=eff_anchor_fret,
            capo=capo,
            max_fret=max_fret,
            ref_fret=eff_ref_fret,
            nut_side=args.nut_side,
            left_handed=args.left_handed,
            time_offset_sec=offset,
        )
    except Exception as exc:
        emit_error(str(exc), as_json=args.json)
        return 1

    out_dir = bundle / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    track_path = out_dir / "video_hand_track.json"
    track_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Render calibration sanity-check overlay onto frames/neck_calibration.jpg
    cal = report["calibration"]
    overlay_path = bundle / "frames" / "neck_calibration.jpg"
    overlay_ok = render_calibration_overlay(
        video,
        overlay_path,
        nut_xy=(float(cal["nut_xy"][0]), float(cal["nut_xy"][1])),
        ref_xy=(float(cal["ref_xy"][0]), float(cal["ref_xy"][1])),
        ref_fret=float(cal["ref_fret"]),
        capo=capo,
        anchor_u=cal.get("anchor_u"),
        anchor_fret=cal.get("anchor_fret"),
    )

    vp["auto_track_file"] = str(track_path.relative_to(bundle))
    vp["calibration"] = cal
    if overlay_ok:
        vp["calibration_overlay"] = str(overlay_path.relative_to(bundle))
    vp["auto_style_suggestion"] = report["picking"]["style_suggestion"]
    vp["auto_observations_count"] = len(report["auto_observations"])
    wrote_obs = False
    if args.write_observations and report["auto_observations"] and (args.force or not vp.get("observations")):
        vp["observations"] = report["auto_observations"]
        wrote_obs = True
    save_manifest(bundle, manifest)

    cal_warning = None
    if not cal.get("used_projective_anchor"):
        cal_warning = (
            "No 3rd projective anchor (--anchor-xy/--anchor-fret) set: inspect frames/neck_calibration.jpg "
            "to verify fret ticks align with the real fret wires before trusting auto-observations."
        )

    summary = {
        "status": "ok",
        "track_file": str(track_path),
        "calibration_overlay": str(overlay_path) if overlay_ok else None,
        "calibration_warning": cal_warning,
        "sampled_frames": report["sampled_frames"],
        "fretting_frames_detected": report["fretting_frames_detected"],
        "picking_frames_detected": report["picking_frames_detected"],
        "calibration": cal,
        "style_suggestion": report["picking"]["style_suggestion"],
        "visual_strokes": len(report["picking"]["strokes"]),
        "auto_observations": len(report["auto_observations"]),
        "wrote_observations": wrote_obs,
    }
    if args.json:
        emit_json(summary)
    else:
        print(
            f"Tracked {report['sampled_frames']} frames ({report['fretting_frames_detected']} fretting, "
            f"{report['picking_frames_detected']} picking) -> {track_path}"
        )
        print(
            f"  Style suggestion: {report['picking']['style_suggestion']} "
            f"({len(report['picking']['strokes'])} visual strokes, p90_exc={report['picking']['p90_excursion']})"
        )
        print(f"  Auto position segments: {len(report['auto_observations'])} (wrote_to_manifest={wrote_obs})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
