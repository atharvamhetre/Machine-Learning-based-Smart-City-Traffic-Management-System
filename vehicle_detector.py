from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

import config as cfg


@dataclass
class LaneMeasurement:
    vehicle_count: int
    occupancy_ratio: float  # fraction of foreground pixels within lane ROI


class VehicleDetector:
    """
    OpenCV-based vehicle detection using background subtraction and contours.

    It splits the frame into NUM_LANES vertical regions of interest (ROIs) and
    counts foreground blobs above a minimum area threshold in each lane.
    """

    def __init__(self, num_lanes: int) -> None:
        self.num_lanes = num_lanes
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True) #create background subtractor learns background from the first few frames and subtracts it from the current frame to get the foreground
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.MORPH_KERNEL_OPEN, cfg.MORPH_KERNEL_OPEN))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.MORPH_KERNEL_CLOSE, cfg.MORPH_KERNEL_CLOSE))

    def _preprocess_mask(self, fg_mask: np.ndarray) -> np.ndarray:
        # Remove shadows (value 127 for MOG2) by thresholding
        _, bin_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, self.kernel_open, iterations=1)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, self.kernel_close, iterations=1)
        return bin_mask

    def _lane_rois(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        lane_width = w // self.num_lanes
        rois: List[Tuple[int, int, int, int]] = []
        top = int(h * cfg.TOP_CROP_RATIO)
        bottom = int(h * (1.0 - cfg.BOTTOM_CROP_RATIO))
        roi_height = bottom - top
        for i in range(self.num_lanes):
            x0 = i * lane_width
            x1 = w if i == self.num_lanes - 1 else (i + 1) * lane_width
            rois.append((x0, top, x1 - x0, roi_height))
        return rois

    def count_vehicles_per_lane(self, frame: np.ndarray) -> Tuple[List[LaneMeasurement], np.ndarray, List[Tuple[int, int, int, int]]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg_mask = self.bg_subtractor.apply(gray)
        mask = self._preprocess_mask(fg_mask)

        measurements: List[LaneMeasurement] = []
        rois = self._lane_rois(frame)

        for (x, y, w, h) in rois:
            lane_mask = mask[y:y + h, x:x + w]
            total_pixels = w * h
            occupancy_ratio = float(np.count_nonzero(lane_mask)) / float(total_pixels + 1e-6)

            contours, _ = cv2.findContours(lane_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            vehicle_count = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < cfg.MIN_CONTOUR_AREA:
                    continue
                vehicle_count += 1
                if cfg.SHOW_DEBUG:
                    x2, y2, w2, h2 = cv2.boundingRect(cnt)
                    cv2.rectangle(frame, (x + x2, y + y2), (x + x2 + w2, y + y2 + h2), (0, 255, 255), 2)

            measurements.append(LaneMeasurement(vehicle_count=vehicle_count, occupancy_ratio=occupancy_ratio))

        return measurements, mask, rois

    def draw_lane_markings(self, frame: np.ndarray, rois: List[Tuple[int, int, int, int]]) -> None:
        for idx, (x, y, w, h) in enumerate(rois):
            color = (200, 200, 200)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                f"Lane {idx+1}",
                (x + 10, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                cfg.FONT_SCALE,
                color,
                cfg.FONT_THICKNESS,
                cv2.LINE_AA,
            )


