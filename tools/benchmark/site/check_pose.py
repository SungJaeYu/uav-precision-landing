"""Exercise the recorded-pose gate with a translated flat-scene view."""

import sys
from pathlib import Path

import cv2
import numpy as np
from scenes import render


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from site_assessment import Intrinsics, assess

    data, click = render("plain", 410000, "clear")
    intrinsics = Intrinsics(*data["intrinsics"])
    heights = data["heights_m"]
    poses = np.zeros((len(heights), 2))
    for shifted in (False, True):
        frames = data["rgb_frames"].copy()
        if shifted:
            poses[1, 0] = 0.20
            plane_height = heights[0] - float(data["depth_m"][click[1], click[0]])
            shift_px = -intrinsics.fx * poses[1, 0] / (heights[1] - plane_height)
            transform = np.array([[1, 0, shift_px], [0, 1, 0]], dtype=float)
            frames[1] = cv2.warpAffine(
                frames[1], transform, (frames.shape[2], frames.shape[1])
            )
        report = assess(
            frames,
            heights,
            intrinsics,
            click,
            depth_m=data["depth_m"],
            surface_visible=True,
            horizontal_offsets_m=poses,
            attitude_offsets_rad=np.zeros((len(heights), 3)),
        )
        assert report.status == ("unknown" if shifted else "suitable")
        if shifted:
            assert "nonvertical_camera_translation" in report.reasons
        print(f"Second view dx={poses[1, 0]:.2f} m: {report.status}, {report.reasons}")


if __name__ == "__main__":
    main()
