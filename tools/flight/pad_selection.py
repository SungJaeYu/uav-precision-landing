"""Bind a scripted image click to one decoded landing marker."""

import cv2
import numpy as np


class PadSelection:
    def __init__(self, pixel):
        self.pixel = tuple(pixel)
        self.result = None

    def filter(self, observation):
        if not observation["valid"]:
            return observation
        marker_id = observation["marker_id"]
        if self.result is None:
            corners = observation["corners_px"]
            contour = np.asarray(corners, dtype=np.float32)
            inside = (contour.shape == (4, 2) and np.isfinite(contour).all()
                      and cv2.isContourConvex(contour)
                      and cv2.pointPolygonTest(contour, self.pixel, False) >= 0)
            self.result = {
                "outcome": "selected" if inside else "missed",
                "pixel": self.pixel,
                "marker_id": marker_id,
                "frame": observation["frame"],
                "corners_px": corners,
            }
        if self.result["outcome"] == "missed":
            return dict(observation, valid=False, reason="pad_selection_missed")
        if marker_id != self.result["marker_id"]:
            return dict(observation, valid=False, reason="pad_selection_wrong_marker")
        return observation
