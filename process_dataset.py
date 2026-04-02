from __future__ import annotations

import argparse
import csv
import os
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, List

import cv2
import numpy as np

import config as cfg
from vehicle_detector import VehicleDetector
from cluster_manager import ClusterManager


def process_video(video_path: str, output_dir: str, visualize: bool) -> str:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    detector = VehicleDetector(cfg.NUM_LANES)
    cluster_mgr = ClusterManager(cfg.K_CLUSTERS)

    feature_history: Deque[np.ndarray] = deque(maxlen=300)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    base = Path(video_path).stem
    csv_path = os.path.join(output_dir, f"{base}_counts.csv")

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "frame", "lane", "vehicle_count", "occupancy", "density_label"]) 

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            measurements, mask, rois = detector.count_vehicles_per_lane(frame)
            counts = [m.vehicle_count for m in measurements]
            occupancies = [m.occupancy_ratio for m in measurements]
            current_features = np.stack([np.array(counts, dtype=float), np.array(occupancies, dtype=float)], axis=1)

            feature_history.append(current_features)
            if len(feature_history) >= cfg.K_CLUSTERS * 10 and len(feature_history) % 10 == 0:
                hist = np.concatenate(list(feature_history), axis=0)
                cluster_mgr.fit_or_update(hist)

            density_result = cluster_mgr.predict_density(current_features)

            # Write rows per lane
            ts = datetime.now().isoformat()
            for i in range(cfg.NUM_LANES):
                writer.writerow([ts, frame_idx, i + 1, counts[i], f"{occupancies[i]:.6f}", density_result.labels[i]])

            if visualize:
                detector.draw_lane_markings(frame, rois)
                # Simple overlay of density labels
                for i, (x, y, w, h) in enumerate(rois):
                    cv2.putText(frame, f"L{i+1}:{density_result.labels[i]}", (x + 10, y + 30), cv2.FONT_HERSHEY_SIMPLEX, cfg.FONT_SCALE, (0, 255, 255), cfg.FONT_THICKNESS, cv2.LINE_AA)
                cv2.imshow("Dataset Processing", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break

            frame_idx += 1

    cap.release()
    if visualize:
        cv2.destroyAllWindows()
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Process a folder of traffic videos and export per-lane density CSVs.")
    parser.add_argument("input_dir", help="Directory containing video files (e.g., mp4/avi/mov)")
    parser.add_argument("--output_dir", default="dataset_outputs", help="Where to write CSV results")
    parser.add_argument("--visualize", action="store_true", help="Show video with lane overlays during processing")
    parser.add_argument("--patterns", nargs="*", default=["*.mp4", "*.avi", "*.mov", "*.mkv"], help="Glob patterns for files")
    args = parser.parse_args()

    # Enumerate videos
    input_path = Path(args.input_dir)
    videos: List[str] = []
    for pat in args.patterns:
        videos.extend([str(p) for p in input_path.rglob(pat)])
    videos = sorted(set(videos))

    if not videos:
        raise SystemExit("No videos found. Adjust --patterns or check the input directory.")

    print(f"Found {len(videos)} videos. Processing...")
    outputs: List[str] = []
    for vp in videos:
        print(f" -> {vp}")
        out_csv = process_video(vp, args.output_dir, args.visualize)
        outputs.append(out_csv)
    print("Done. CSVs:")
    for o in outputs:
        print(f" - {o}")


if __name__ == "__main__":
    main()


