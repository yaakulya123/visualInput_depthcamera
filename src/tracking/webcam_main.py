#!/usr/bin/env python3
"""
Webcam Single-Person Tracking + Audio: Stillness-Driven Sound

Uses Mac built-in webcam (or any USB camera) with YOLO11n-pose for
single-person pose tracking and stillness-driven multi-layer audio.

Adapted from test_realsense_audio.py — all depth/clustering/multi-person
features removed since we no longer have the RealSense D435.

- Single person tracked via YOLO11n-pose + ByteTrack
- Independent StillnessDetector with regional body analysis
- Jitter score (0.0-1.0) drives 5 audio layers:
    Still  (0.0) = Base theta drone only
    Gentle (0.2) = +Layer 1
    Active (0.4) = +Layer 2
    Restless(0.6)= +Layer 3
    Chaotic(0.8) = All 5 layers
- WebSocket streaming to VPS for TouchDesigner
- Motion waveform + HUD overlays

Run with: python src/tracking/webcam_main.py
Controls: q=quit, r=reset, s=screenshot, a=toggle audio, c=change camera
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import cv2
import numpy as np
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple, List

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: pip install ultralytics>=8.1.0")
    sys.exit(1)

try:
    import supervision as sv
except ImportError:
    print("Error: pip install supervision>=0.19.0")
    sys.exit(1)

from src.tracking.person_tracker import SKELETON_CONNECTIONS
from src.tracking.keypoint_adapter import coco_to_mediapipe
from src.tracking.person_state import PERSON_COLORS
from src.stillness.stillness_detector import StillnessDetector, StillnessState, create_stillness_detector
from src.audio.sound_engine import MultiLayerSoundEngine
from src.network.data_server import DataServer
from collections import deque
import math


# ---------------------------------------------------------------------------
#  Per-person info with StillnessDetector
# ---------------------------------------------------------------------------

@dataclass
class PersonInfo:
    """Per-person tracking state with independent stillness detection."""
    person_id: int
    color: Tuple[int, int, int]
    stillness_detector: StillnessDetector = field(default=None, repr=False)
    jitter_score: float = 0.0
    stillness_state: Optional[StillnessState] = None
    last_seen: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
#  Single-Person Webcam Tracker
# ---------------------------------------------------------------------------

class SinglePersonWebcam:
    """
    YOLO11n-pose + ByteTrack on webcam feed.
    Tracks the single most prominent person (largest bounding box).
    """

    STALE_TIMEOUT = 5.0

    def __init__(self, device: str = "mps"):
        print("[SinglePersonWebcam] Loading YOLO11n-pose...")
        self.model = YOLO("yolo11n-pose.pt")
        self.device = device
        print(f"[SinglePersonWebcam] Model loaded. Device: {device}")

        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )

        self.persons: Dict[int, PersonInfo] = {}
        self._color_index = 0
        self.primary_id: Optional[int] = None

    def process_frame(self, frame: np.ndarray):
        """
        Detect + track people, run stillness on each, select largest as primary.

        Returns:
            list of (track_id, bbox, keypoints, kpt_confs, PersonInfo)
        """
        h, w = frame.shape[:2]
        now = time.time()

        results = self.model(
            frame, device=self.device, conf=0.3, verbose=False,
        )[0]

        if results.boxes is None or len(results.boxes) == 0:
            self._cleanup_stale(now)
            return []

        boxes_xyxy = results.boxes.xyxy.cpu().numpy()
        box_confs = results.boxes.conf.cpu().numpy()

        all_keypoints = None
        all_kpt_confs = None
        if results.keypoints is not None and results.keypoints.xy is not None:
            all_keypoints = results.keypoints.xy.cpu().numpy()
            all_kpt_confs = results.keypoints.conf.cpu().numpy()

        sv_detections = sv.Detections(xyxy=boxes_xyxy, confidence=box_confs)
        tracked = self.tracker.update_with_detections(sv_detections)

        if tracked.tracker_id is None or len(tracked.tracker_id) == 0:
            self._cleanup_stale(now)
            return []

        detections = []

        for i in range(len(tracked.xyxy)):
            track_id = int(tracked.tracker_id[i])
            bbox = tracked.xyxy[i].astype(int)

            kpts = None
            kpt_confs = None
            if all_keypoints is not None:
                matched_idx = self._match_box(bbox, boxes_xyxy)
                if matched_idx is not None:
                    kpts = all_keypoints[matched_idx]
                    kpt_confs = all_kpt_confs[matched_idx]

            person = self._get_or_create(track_id)
            person.last_seen = now

            # Run stillness detection via adapted landmarks
            if kpts is not None and kpt_confs is not None:
                # Normalize by bounding box size (not frame size) so distance
                # from camera doesn't affect sensitivity
                bbox_w = max(bbox[2] - bbox[0], 1)
                bbox_h = max(bbox[3] - bbox[1], 1)
                kpts_relative = kpts.copy()
                kpts_relative[:, 0] -= bbox[0]
                kpts_relative[:, 1] -= bbox[1]
                landmarks = coco_to_mediapipe(kpts_relative, kpt_confs, bbox_w, bbox_h)
                if landmarks is not None:
                    state = person.stillness_detector.update(frame, landmarks=landmarks)
                    person.jitter_score = state.jitter_score
                    person.stillness_state = state

            detections.append((track_id, bbox, kpts, kpt_confs, person))

        self._select_primary(detections)
        self._cleanup_stale(now)
        return detections

    def get_group_jitter(self) -> float:
        """Jitter of the primary (single) person, or max if multiple detected."""
        if not self.persons:
            return 0.0
        scores = [p.jitter_score for p in self.persons.values()]
        return float(np.max(scores))

    def get_stillness_stats(self) -> dict:
        """Get stillness statistics for the tracked person."""
        if not self.persons:
            return {"jitter": 0.0, "stillness_duration": 0.0,
                    "motion_type": "unknown", "quality": "unknown"}

        # Use primary person's stats
        primary = None
        if self.primary_id and self.primary_id in self.persons:
            primary = self.persons[self.primary_id]
        else:
            primary = next(iter(self.persons.values()))

        state = primary.stillness_state
        if state is None:
            return {"jitter": primary.jitter_score, "stillness_duration": 0.0,
                    "motion_type": "unknown", "quality": "unknown"}

        return {
            "jitter": primary.jitter_score,
            "stillness_duration": state.stillness_duration,
            "motion_type": state.motion_type,
            "quality": primary.stillness_detector.get_stillness_quality(),
            "regional_motion": state.regional_motion,
        }

    def _select_primary(self, detections):
        """Select primary person by largest bounding box area."""
        if not detections:
            return
        best_id = None
        best_area = 0
        for track_id, bbox, kpts, kpt_confs, person in detections:
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area > best_area:
                best_area = area
                best_id = track_id
        self.primary_id = best_id

    def _get_or_create(self, track_id: int) -> PersonInfo:
        if track_id in self.persons:
            return self.persons[track_id]
        color = PERSON_COLORS[self._color_index % len(PERSON_COLORS)]
        self._color_index += 1
        person = PersonInfo(
            person_id=track_id,
            color=color,
            stillness_detector=create_stillness_detector("normal"),
        )
        self.persons[track_id] = person
        return person

    def _cleanup_stale(self, now: float):
        stale = [pid for pid, p in self.persons.items()
                 if (now - p.last_seen) > self.STALE_TIMEOUT]
        for pid in stale:
            del self.persons[pid]
            if self.primary_id == pid:
                self.primary_id = None

    def _match_box(self, tracked_box, original_boxes):
        best_iou = 0.0
        best_idx = None
        for i, orig in enumerate(original_boxes):
            iou = self._compute_iou(tracked_box, orig)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        return best_idx if best_iou > 0.3 else None

    @staticmethod
    def _compute_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection == 0:
            return 0.0
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0

    def reset(self):
        self.persons.clear()
        self._color_index = 0
        self.primary_id = None
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )


# ---------------------------------------------------------------------------
#  Drawing functions
# ---------------------------------------------------------------------------

def draw_skeleton_coco(display, kpts, kpt_confs, color, thickness=2):
    """Draw COCO 17-keypoint skeleton."""
    for idx in range(17):
        if kpt_confs[idx] > 0.3:
            x, y = int(kpts[idx][0]), int(kpts[idx][1])
            cv2.circle(display, (x, y), 3, color, -1)
    for i, j in SKELETON_CONNECTIONS:
        if kpt_confs[i] > 0.3 and kpt_confs[j] > 0.3:
            pt1 = (int(kpts[i][0]), int(kpts[i][1]))
            pt2 = (int(kpts[j][0]), int(kpts[j][1]))
            cv2.line(display, pt1, pt2, color, thickness)


def draw_chaos_meter(display, chaos_score, x, y, w, h):
    """Vertical chaos/jitter meter with gradient fill."""
    cv2.rectangle(display, (x, y), (x + w, y + h), (30, 30, 30), -1)
    cv2.rectangle(display, (x, y), (x + w, y + h), (80, 80, 80), 1)

    fill_h = int(chaos_score * h)
    fill_y = y + h - fill_h

    for i in range(fill_h):
        row_y = fill_y + i
        ratio = 1.0 - (i / max(h, 1))
        if ratio < 0.33:
            color = (0, 255, int(255 * ratio * 3))
        elif ratio < 0.66:
            r = int(255 * (ratio - 0.33) * 3)
            color = (0, int(255 * (1 - (ratio - 0.33) * 3)), 255)
        else:
            color = (0, 50, 255)
        cv2.line(display, (x + 2, row_y), (x + w - 2, row_y), color, 1)

    marker_y = y + h - int(chaos_score * h)
    cv2.line(display, (x - 3, marker_y), (x + w + 3, marker_y), (255, 255, 255), 2)

    cv2.putText(display, f"{chaos_score:.2f}", (x - 2, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(display, "JITTER", (x - 5, y + h + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1, cv2.LINE_AA)


def draw_audio_layers(display, layer_info, x, y, w):
    """Draw active audio layers panel."""
    num_layers = len(layer_info)
    panel_h = 20 + num_layers * 22
    overlay = display.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
    cv2.rectangle(display, (x, y), (x + w, y + panel_h), (60, 60, 60), 1)

    cv2.putText(display, "AUDIO LAYERS", (x + 5, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)

    for i, layer in enumerate(layer_info):
        ly = y + 22 + i * 22
        active = layer['active']
        vol = layer['volume']

        bar_x = x + 5
        bar_w = w - 60
        cv2.rectangle(display, (bar_x, ly), (bar_x + bar_w, ly + 14), (40, 40, 40), -1)

        if active:
            fill_w = int(bar_w * vol)
            color = (0, 200, 100) if vol > 0.5 else (0, 150, 80)
            cv2.rectangle(display, (bar_x, ly), (bar_x + fill_w, ly + 14), color, -1)

        text_color = (200, 200, 200) if active else (80, 80, 80)
        cv2.putText(display, f"L{i}", (bar_x + 3, ly + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1, cv2.LINE_AA)
        cv2.putText(display, f"{vol:.0%}", (bar_x + bar_w + 5, ly + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1, cv2.LINE_AA)


def _jitter_color(jitter):
    """Color for jitter value: green (still) -> yellow -> red (restless)."""
    if jitter < 0.2:
        return (0, 255, 0)
    elif jitter < 0.5:
        return (0, 255, 255)
    elif jitter < 0.8:
        return (0, 165, 255)
    else:
        return (0, 0, 255)


def draw_info_panel(display, fps, person_count, primary_id, group_jitter, audio_on):
    """Semi-transparent HUD info panel."""
    pw, ph = 230, 130
    overlay = display.copy()
    cv2.rectangle(overlay, (10, 10), (10 + pw, 10 + ph), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
    cv2.rectangle(display, (10, 10), (10 + pw, 10 + ph), (60, 60, 60), 1)

    lines = [
        (f"FPS: {fps:.0f}", (0, 255, 0)),
        (f"People: {person_count}", (255, 200, 50)),
        (f"Primary: P{primary_id}" if primary_id is not None else "Primary: --", (0, 255, 255)),
        (f"Group Jitter: {group_jitter:.2f}", _jitter_color(group_jitter)),
        (f"Audio: {'ON' if audio_on else 'OFF'}", (0, 255, 0) if audio_on else (0, 0, 255)),
    ]

    for i, (text, color) in enumerate(lines):
        cv2.putText(display, text, (20, 30 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    cv2.putText(display, "WEBCAM | q:quit r:reset s:save a:audio c:camera",
                (20, 10 + ph - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (100, 100, 100), 1, cv2.LINE_AA)


def draw_stillness_panel(display, detections, stats, x, y, w):
    """Draw stillness details for the tracked person."""
    if not detections:
        return

    num_people = len(detections)
    panel_h = 50 + num_people * 26
    overlay = display.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, display, 0.25, 0, display)
    cv2.rectangle(display, (x, y), (x + w, y + panel_h), (60, 60, 60), 1)

    # Header
    motion_type = stats.get("motion_type", "unknown")
    quality = stats.get("quality", "unknown")
    cv2.putText(display, "STILLNESS", (x + 5, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(display, motion_type.upper(), (x + w - 75, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, _jitter_color(stats.get("jitter", 0)), 1, cv2.LINE_AA)

    # Quality + duration summary
    duration = stats.get("stillness_duration", 0)
    cv2.putText(display, f"Quality: {quality}", (x + 5, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(display, f"Duration: {duration:.0f}s", (x + w - 90, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1, cv2.LINE_AA)

    # Per-person rows
    for i, (tid, bbox, kpts, kpt_confs, person) in enumerate(detections):
        row_y = y + 42 + i * 26

        quality_name = person.stillness_detector.get_stillness_quality()
        quality_colors = {
            "settling": (100, 100, 100), "focused": (200, 200, 0),
            "deep_focus": (255, 150, 0), "transcendent": (0, 215, 255),
            "moving": (100, 100, 180), "unknown": (80, 80, 80),
        }
        q_color = quality_colors.get(quality_name, (80, 80, 80))

        dur = person.stillness_state.stillness_duration if person.stillness_state else 0.0
        bar_x = x + 45
        bar_w = w - 90
        bar_fill = min(dur / 30.0, 1.0)
        cv2.rectangle(display, (bar_x, row_y), (bar_x + bar_w, row_y + 16), (30, 30, 30), -1)
        if bar_fill > 0:
            cv2.rectangle(display, (bar_x, row_y),
                          (bar_x + int(bar_w * bar_fill), row_y + 16), q_color, -1)
        cv2.rectangle(display, (bar_x, row_y), (bar_x + bar_w, row_y + 16), (50, 50, 50), 1)

        cv2.putText(display, f"P{tid}", (x + 5, row_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, person.color, 1, cv2.LINE_AA)

        dur_str = f"{dur:.0f}s" if dur > 0 else "--"
        cv2.putText(display, dur_str, (bar_x + 3, row_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (200, 200, 200), 1, cv2.LINE_AA)

        q_short = quality_name[:4].upper() if quality_name != "unknown" else "--"
        cv2.putText(display, q_short, (bar_x + bar_w + 5, row_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, q_color, 1, cv2.LINE_AA)


def draw_regional_motion(display, regional_motion, x, y, w):
    """Draw per-body-region motion bars (head, torso, arms, legs)."""
    if not regional_motion:
        return

    # Map region keys to display labels
    regions = [
        ("head", "HEAD"),
        ("torso", "TORSO"),
        ("left_arm", "L.ARM"),
        ("right_arm", "R.ARM"),
        ("left_leg", "L.LEG"),
        ("right_leg", "R.LEG"),
    ]

    panel_h = 20 + len(regions) * 18
    overlay = display.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, display, 0.25, 0, display)
    cv2.rectangle(display, (x, y), (x + w, y + panel_h), (60, 60, 60), 1)

    cv2.putText(display, "BODY REGIONS", (x + 5, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)

    for i, (key, label) in enumerate(regions):
        row_y = y + 22 + i * 18
        motion_val = regional_motion.get(key, 0.0)

        # Label
        cv2.putText(display, label, (x + 5, row_y + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (150, 150, 150), 1, cv2.LINE_AA)

        # Bar
        bar_x = x + 55
        bar_w = w - 100
        cv2.rectangle(display, (bar_x, row_y), (bar_x + bar_w, row_y + 12), (30, 30, 30), -1)
        fill = min(motion_val * 5.0, 1.0)  # Scale for visibility
        if fill > 0:
            color = _jitter_color(fill)
            cv2.rectangle(display, (bar_x, row_y),
                          (bar_x + int(bar_w * fill), row_y + 12), color, -1)
        cv2.rectangle(display, (bar_x, row_y), (bar_x + bar_w, row_y + 12), (50, 50, 50), 1)

        # Value
        cv2.putText(display, f"{motion_val:.3f}", (bar_x + bar_w + 5, row_y + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, (120, 120, 120), 1, cv2.LINE_AA)


def draw_per_person_jitter(display, detections):
    """Draw small jitter bar next to each person's bounding box."""
    for track_id, bbox, kpts, kpt_confs, person in detections:
        jitter = person.jitter_score
        x2 = int(bbox[2])
        y1 = int(bbox[1])
        y2 = int(bbox[3])

        bar_x = x2 + 4
        bar_w = 8
        bar_h = min(y2 - y1, 80)
        bar_y = y1

        cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                       (40, 40, 40), -1)
        fill_h = int(bar_h * min(jitter, 1.0))
        fill_y = bar_y + bar_h - fill_h
        color = _jitter_color(jitter)
        if fill_h > 0:
            cv2.rectangle(display, (bar_x, fill_y), (bar_x + bar_w, bar_y + bar_h),
                           color, -1)
        cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                       (80, 80, 80), 1)


# ---------------------------------------------------------------------------
#  Motion Waveform Visualization
# ---------------------------------------------------------------------------

class MotionWaveform:
    """
    Seismograph-style waveform driven by jitter/motion.
    Flat line when still, chaotic waves when moving.
    """

    def __init__(self, width=400, history_len=200):
        self.width = width
        self.history_len = history_len
        self.group_history = deque([0.0] * history_len, maxlen=history_len)
        self.group_phase = 0.0
        self._smoothed_amp = 0.0

    def update(self, group_jitter: float):
        """Push new jitter value into history buffer."""
        self._smoothed_amp += (group_jitter - self._smoothed_amp) * 0.3

        amp = self._smoothed_amp
        freq = 0.15 + amp * 0.6
        self.group_phase += freq
        sample = amp * (
            0.6 * math.sin(self.group_phase) +
            0.25 * math.sin(self.group_phase * 2.3 + 0.7) +
            0.15 * math.sin(self.group_phase * 4.1 + 1.3)
        )
        if amp > 0.05:
            sample += np.random.normal(0, amp * 0.15)
        self.group_history.append(sample)


def draw_motion_waveform(display, waveform: MotionWaveform, group_jitter: float,
                         x: int, y: int, w: int, h: int):
    """Draw the motion waveform panel."""
    overlay = display.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.85, display, 0.15, 0, display)
    cv2.rectangle(display, (x, y), (x + w, y + h), (40, 40, 50), 1)

    mid_y = y + h // 2
    for offset in [-h // 4, 0, h // 4]:
        gy = mid_y + offset
        cv2.line(display, (x + 1, gy), (x + w - 1, gy), (25, 25, 35), 1)

    for gx_offset in range(0, w, w // 8):
        cv2.line(display, (x + gx_offset, y + 1), (x + gx_offset, y + h - 1), (20, 20, 30), 1)

    cv2.line(display, (x + 1, mid_y), (x + w - 1, mid_y), (40, 40, 55), 1)

    scale_y = (h // 2) * 0.85

    # Convert history to polyline points
    data = list(waveform.group_history)
    pts = []
    step = max(1, len(data) / w)
    for i in range(w):
        idx = int(i * step)
        if idx >= len(data):
            idx = len(data) - 1
        val = data[idx]
        px = x + i
        py = int(mid_y - val * scale_y)
        py = max(y + 2, min(y + h - 2, py))
        pts.append((px, py))

    if len(pts) > 1:
        pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))

        if group_jitter < 0.15:
            wave_color = (180, 255, 180)
            glow_color = (60, 120, 60)
        elif group_jitter < 0.4:
            wave_color = (0, 255, 255)
            glow_color = (0, 100, 100)
        elif group_jitter < 0.7:
            wave_color = (0, 180, 255)
            glow_color = (0, 80, 120)
        else:
            wave_color = (80, 80, 255)
            glow_color = (40, 40, 140)

        cv2.polylines(display, [pts_arr], False, glow_color, 4, cv2.LINE_AA)
        cv2.polylines(display, [pts_arr], False, wave_color, 2, cv2.LINE_AA)

        tip = pts[-1]
        cv2.circle(display, tip, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(display, tip, 7, wave_color, 1, cv2.LINE_AA)

    # Labels
    cv2.putText(display, "MOTION", (x + 6, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 170), 1, cv2.LINE_AA)

    jitter_color = (180, 255, 180) if group_jitter < 0.2 else (0, 255, 255) if group_jitter < 0.5 else (0, 180, 255) if group_jitter < 0.7 else (80, 80, 255)
    cv2.putText(display, f"{group_jitter:.2f}", (x + w - 40, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, jitter_color, 1, cv2.LINE_AA)

    if group_jitter < 0.1:
        state_text, state_color = "STILL", (100, 200, 100)
    elif group_jitter < 0.3:
        state_text, state_color = "CALM", (100, 200, 180)
    elif group_jitter < 0.6:
        state_text, state_color = "ACTIVE", (0, 200, 255)
    else:
        state_text, state_color = "CHAOTIC", (80, 80, 255)
    ts = cv2.getTextSize(state_text, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)[0]
    cv2.putText(display, state_text, (x + w // 2 - ts[0] // 2, y + h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, state_color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
#  Camera Selection
# ---------------------------------------------------------------------------

def select_camera(preferred: int = 0) -> int:
    """Select a camera. Defaults to camera 0 (Mac built-in).

    Args:
        preferred: Camera index to use. Defaults to 0 (built-in).
    """
    print(f"\nOpening camera {preferred}...")
    cap = cv2.VideoCapture(preferred)
    if cap.isOpened():
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        print(f"  Camera {preferred} ready ({w}x{h})")
        return preferred

    # Fallback: scan for any available camera
    print(f"  Camera {preferred} not available, scanning...")
    for idx in range(5):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            print(f"  Using camera {idx} ({w}x{h})")
            return idx

    print("No cameras found!")
    return 0


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Liquid Stillness — Webcam Tracking + Audio")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0 = Mac built-in)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Webcam Single-Person Tracking + Audio (Stillness-Driven)")
    print("=" * 60)

    # --- Select camera ---
    camera_idx = select_camera(preferred=args.camera)
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"Failed to open camera {camera_idx}")
        return

    # Set resolution (try 640x480 for performance)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened: {actual_w}x{actual_h}")

    # --- Single-person tracker ---
    tracker = SinglePersonWebcam(device="mps")

    # --- Audio engine ---
    audio_on = True
    try:
        audio_engine = MultiLayerSoundEngine()
        audio_started = audio_engine.start()
        if not audio_started:
            print("[!] Audio engine failed to start, continuing without audio")
            audio_on = False
    except Exception as e:
        print(f"[!] Audio engine error: {e}")
        audio_engine = None
        audio_on = False

    # --- Live data server (HTTP + WebSocket to VPS relay) ---
    data_server = DataServer(port=8765, ws_url="ws://82.112.226.90:3000")
    data_server.start()

    # --- Motion waveform ---
    motion_waveform = MotionWaveform(width=400, history_len=200)

    # --- Smoothed group jitter for audio ---
    smoothed_group_jitter = 0.0
    JITTER_EMA_ALPHA = 0.7

    cv2.namedWindow("Liquid Stillness", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Liquid Stillness", 960, 720)

    print("\nRunning!")
    print("Controls: q=quit, r=reset, s=screenshot, a=toggle audio, c=change camera\n")

    frame_count = 0
    start_time = time.time()
    actual_fps = 20.0
    last_fps_time = time.time()
    fps_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed, retrying...")
                time.sleep(0.1)
                continue

            frame_count += 1
            fps_frames += 1
            now = time.time()
            if now - last_fps_time >= 1.0:
                actual_fps = fps_frames / (now - last_fps_time)
                fps_frames = 0
                last_fps_time = now

            h, w = frame.shape[:2]

            # --- Person detection + stillness ---
            detections = tracker.process_frame(frame)

            # --- Group jitter -> Audio ---
            raw_group_jitter = tracker.get_group_jitter()
            smoothed_group_jitter = (JITTER_EMA_ALPHA * raw_group_jitter +
                                     (1 - JITTER_EMA_ALPHA) * smoothed_group_jitter)

            if audio_engine and audio_on:
                audio_engine.update(smoothed_group_jitter)

            # --- Update motion waveform ---
            motion_waveform.update(smoothed_group_jitter)

            # --- Stillness stats ---
            stillness_stats = tracker.get_stillness_stats()

            # --- Push live data to server ---
            active_layers = audio_engine.get_active_count() if (audio_engine and audio_on) else 0
            data_server.update({
                "person_count": len(detections),
                "group_jitter": round(smoothed_group_jitter, 3),
                "active_layers": active_layers,
                "persons": [
                    {
                        "id": tid,
                        "jitter": round(person.jitter_score, 3),
                        "stillness": round(
                            person.stillness_state.stillness_duration, 1
                        ) if person.stillness_state else 0.0,
                    }
                    for tid, bbox, kpts, kpt_confs, person in detections
                ],
            })

            display = frame.copy()

            # --- Draw person ---
            for track_id, bbox, kpts, kpt_confs, person in detections:
                is_primary = (track_id == tracker.primary_id)
                color = person.color
                box_thickness = 3 if is_primary else 2

                cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                              color, box_thickness)

                if kpts is not None and kpt_confs is not None:
                    draw_skeleton_coco(display, kpts, kpt_confs, color,
                                       thickness=2 if is_primary else 1)

                label_y = max(bbox[1] - 10, 20)
                if is_primary:
                    label = f"P{track_id} [PRIMARY]"
                else:
                    label = f"P{track_id}"
                cv2.putText(display, label, (bbox[0], label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color,
                            2 if is_primary else 1, cv2.LINE_AA)

            # --- Per-person jitter bars ---
            draw_per_person_jitter(display, detections)

            # --- Left column: Info -> Stillness -> Regional Motion -> Audio ---
            draw_info_panel(display, actual_fps,
                            len(detections), tracker.primary_id,
                            smoothed_group_jitter, audio_on)
            left_y = 150

            stillness_panel_h = 50 + max(len(detections), 1) * 26
            draw_stillness_panel(display, detections, stillness_stats, 10, left_y, 220)
            left_y += stillness_panel_h + 8

            # Regional motion panel (shows which body parts are moving)
            regional = stillness_stats.get("regional_motion", {})
            if regional:
                draw_regional_motion(display, regional, 10, left_y, 220)
                left_y += 20 + 6 * 18 + 8

            if audio_engine:
                layer_info = audio_engine.get_layer_info()
                draw_audio_layers(display, layer_info, 10, left_y, 220)

            # --- Right column ---
            # Chaos meter
            draw_chaos_meter(display, smoothed_group_jitter, w - 50, 20, 30, 120)

            # --- Motion waveform (bottom of screen, full width) ---
            waveform_h = 80
            waveform_y = h - waveform_h - 5
            waveform_x = 5
            waveform_w = w - 10
            draw_motion_waveform(display, motion_waveform, smoothed_group_jitter,
                                 waveform_x, waveform_y, waveform_w, waveform_h)

            cv2.imshow("Liquid Stillness", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('r'):
                tracker.reset()
                smoothed_group_jitter = 0.0
                motion_waveform = MotionWaveform(width=400, history_len=200)
                if audio_engine:
                    audio_engine.reset()
                frame_count = 0
                start_time = time.time()
                print("Reset all!")
            elif key == ord('s'):
                os.makedirs("outputs", exist_ok=True)
                fname = f"outputs/webcam_tracking_{int(time.time())}.png"
                cv2.imwrite(fname, display)
                print(f"Saved: {fname}")
            elif key == ord('a'):
                audio_on = not audio_on
                if not audio_on and audio_engine:
                    audio_engine.update(0.0)
                print(f"Audio: {'ON' if audio_on else 'OFF'}")
            elif key == ord('c'):
                # Cycle to next camera (0 -> 1 -> 0 -> ...)
                cap.release()
                next_idx = camera_idx + 1
                test_cap = cv2.VideoCapture(next_idx)
                if test_cap.isOpened():
                    test_cap.release()
                    camera_idx = next_idx
                else:
                    test_cap.release()
                    camera_idx = 0  # Wrap around to built-in
                cap = cv2.VideoCapture(camera_idx)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                tracker.reset()
                smoothed_group_jitter = 0.0
                print(f"Switched to camera {camera_idx}")

    except KeyboardInterrupt:
        pass
    finally:
        if audio_engine:
            audio_engine.stop()
        data_server.stop()
        cap.release()
        cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"\nSession: {frame_count} frames in {elapsed:.0f}s ({frame_count/max(elapsed,1):.1f} FPS)")


if __name__ == "__main__":
    main()
