from __future__ import annotations

import csv
import time
from collections import deque
from datetime import datetime
from typing import Deque, List, Tuple

import cv2
import numpy as np

import config as cfg
from vehicle_detector import VehicleDetector, LaneMeasurement
from cluster_manager import ClusterManager


class TrafficController:
    """
    Manages signal state per lane and timing based on density clusters.
    States: GREEN for one lane, YELLOW transitional, RED for others.
    """

    def __init__(self, num_lanes: int, cluster_mgr: ClusterManager) -> None:
        self.num_lanes = num_lanes
        self.cluster_mgr = cluster_mgr
        self.current_lane = 0
        self.state = "GREEN"  # GREEN or YELLOW
        self.state_switch_time = time.time()
        self.green_durations: List[float] = [cfg.BASE_GREEN_TIME] * num_lanes

    def update_green_durations(self, density_labels: List[str]) -> None:
        self.green_durations = [self.cluster_mgr.green_time_for_label(lbl) for lbl in density_labels]

    def step(self) -> None:
        now = time.time()
        if self.state == "GREEN":
            if now - self.state_switch_time >= self.green_durations[self.current_lane]:
                self.state = "YELLOW"
                self.state_switch_time = now
        else:  # YELLOW
            if now - self.state_switch_time >= cfg.YELLOW_TIME:
                self.current_lane = (self.current_lane + 1) % self.num_lanes
                self.state = "GREEN"
                self.state_switch_time = now

    def signal_colors(self, lane_index: int) -> Tuple[Tuple[int, int, int], str]:
        # Returns BGR color and state name for a lane
        if lane_index == self.current_lane:
            if self.state == "GREEN":
                return (0, 200, 0), "GREEN"
            else:
                return (0, 215, 255), "YELLOW"
        return (0, 0, 255), "RED"


def draw_signals_overlay(frame: np.ndarray, rois: List[Tuple[int, int, int, int]], controller: TrafficController, counts: List[int], densities: List[str], fps: float) -> None:
    for idx, (x, y, w, h) in enumerate(rois):
        color, state_name = controller.signal_colors(idx)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, thickness=-1)
        alpha = 0.12 if state_name == "RED" else (0.18 if state_name == "YELLOW" else 0.22)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        text_color = (255, 255, 255)
        cv2.putText(frame, f"{state_name}", (x + 10, y + 50), cv2.FONT_HERSHEY_SIMPLEX, cfg.FONT_SCALE, text_color, cfg.FONT_THICKNESS, cv2.LINE_AA)
        cv2.putText(frame, f"Count: {counts[idx]}", (x + 10, y + 80), cv2.FONT_HERSHEY_SIMPLEX, cfg.FONT_SCALE, text_color, cfg.FONT_THICKNESS, cv2.LINE_AA)
        cv2.putText(frame, f"Density: {densities[idx]}", (x + 10, y + 110), cv2.FONT_HERSHEY_SIMPLEX, cfg.FONT_SCALE, text_color, cfg.FONT_THICKNESS, cv2.LINE_AA)

    if cfg.SHOW_FPS:
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, cfg.FONT_SCALE, (0, 255, 0), cfg.FONT_THICKNESS, cv2.LINE_AA)


def main() -> None:
    cap = cv2.VideoCapture(cfg.VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError("Could not open video source. Check VIDEO_SOURCE in config.py")

    detector = VehicleDetector(cfg.NUM_LANES)
    cluster_mgr = ClusterManager(cfg.K_CLUSTERS)
    controller = TrafficController(cfg.NUM_LANES, cluster_mgr)

    # Use a short history to (re)fit clustering periodically
    feature_history: Deque[np.ndarray] = deque(maxlen=300)

    csv_file = None
    csv_writer = None
    if cfg.SAVE_CSV:
        csv_file = open(cfg.CSV_PATH, mode="a", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        if csv_file.tell() == 0:
            csv_writer.writerow(["timestamp", "lane", "vehicle_count", "occupancy", "density", "state"])

    prev_time = time.time()
    fps = 0.0

    # --- Runtime statistics per lane ---
    per_lane_stats = [
        {
            "min_count": float("inf"),
            "max_count": 0,
            "total_count": 0,
            "frames": 0,
            "label_counts": {},  # label -> frames
            "green_time_s": 0.0,
            "red_time_s": 0.0,
            "yellow_time_s": 0.0,
        }
        for _ in range(cfg.NUM_LANES)
    ]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for speed if needed (comment out to keep native size)
        # frame = cv2.resize(frame, (960, 540))

        measurements, mask, rois = detector.count_vehicles_per_lane(frame)
        counts = [m.vehicle_count for m in measurements]
        occupancies = [m.occupancy_ratio for m in measurements]
        current_features = np.stack([np.array(counts, dtype=float), np.array(occupancies, dtype=float)], axis=1)

        feature_history.append(current_features)
        if len(feature_history) >= cfg.K_CLUSTERS * 10 and len(feature_history) % 10 == 0:
            hist = np.concatenate(list(feature_history), axis=0)
            cluster_mgr.fit_or_update(hist)

        density_result = cluster_mgr.predict_density(current_features)
        controller.update_green_durations(density_result.labels)
        controller.step()

        # --- Stats update ---
        for i in range(cfg.NUM_LANES):
            st = per_lane_stats[i]
            c = counts[i]
            st["min_count"] = min(st["min_count"], c)
            st["max_count"] = max(st["max_count"], c)
            st["total_count"] += c
            st["frames"] += 1
            lbl = density_result.labels[i]
            st["label_counts"][lbl] = st["label_counts"].get(lbl, 0) + 1

        # Visualization
        detector.draw_lane_markings(frame, rois)
        draw_signals_overlay(frame, rois, controller, counts, density_result.labels, fps)

        if cfg.SHOW_DEBUG:
            # Show foreground mask thumbnail
            mask_small = cv2.resize(mask, (0, 0), fx=0.35, fy=0.35)
            mask_bgr = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
            h, w = mask_bgr.shape[:2]
            frame[0:h, -w:] = mask_bgr

        cv2.imshow(cfg.WINDOW_NAME, frame)

        # CSV logging
        if csv_writer is not None:
            timestamp = datetime.now().isoformat()
            for i in range(cfg.NUM_LANES):
                _, state_name = controller.signal_colors(i)
                csv_writer.writerow([timestamp, i + 1, counts[i], f"{occupancies[i]:.4f}", density_result.labels[i], state_name])

        # FPS calc and key handling
        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # Accumulate signal times
        for i in range(cfg.NUM_LANES):
            if i == controller.current_lane:
                if controller.state == "GREEN":
                    per_lane_stats[i]["green_time_s"] += dt
                else:
                    per_lane_stats[i]["yellow_time_s"] += dt
            else:
                per_lane_stats[i]["red_time_s"] += dt

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cap.release()
    if csv_file is not None:
        csv_file.close()
    cv2.destroyAllWindows()

    # --- Print and save summary ---
    summary_rows = [[
        "lane",
        "min_vehicles",
        "max_vehicles",
        "avg_vehicles",
        "dominant_density",
        "green_time_s",
        "red_time_s",
        "yellow_time_s",
    ]]

    for i, st in enumerate(per_lane_stats):
        avg = (st["total_count"] / st["frames"]) if st["frames"] > 0 else 0.0
        dominant = max(st["label_counts"].items(), key=lambda kv: kv[1])[0] if st["label_counts"] else "n/a"
        summary_rows.append([
            i + 1,
            0 if st["min_count"] == float("inf") else int(st["min_count"]),
            int(st["max_count"]),
            f"{avg:.2f}",
            dominant,
            f"{st['green_time_s']:.2f}",
            f"{st['red_time_s']:.2f}",
            f"{st['yellow_time_s']:.2f}",
        ])

    # Console summary
    print("\n=== Run Summary ===")
    for row in summary_rows[1:]:
        print(
            f"Lane {row[0]} | min {row[1]} | max {row[2]} | avg {row[3]} | "
            f"density {row[4]} | green {row[5]}s | red {row[6]}s | yellow {row[7]}s"
        )

    # CSV summary
    try:
        with open("run_summary.csv", mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # header if file new
            if f.tell() == 0:
                writer.writerow(summary_rows[0])
            for row in summary_rows[1:]:
                writer.writerow(row)
    except Exception:
        pass


if __name__ == "__main__":
    main()


