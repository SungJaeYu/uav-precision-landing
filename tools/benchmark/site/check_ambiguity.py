"""Check that two different concealed supports give identical first-return recordings."""

import hashlib
import sys
from pathlib import Path

import numpy as np
from scenes import RX, render


def first_returns(recording, click, hidden_step_m):
    # The opaque horizontal face is seen by every ray. A support surface lies
    # below it and takes a downward step through the selected footprint.
    visible_depth = recording["depth_m"]
    hidden_depth = (
        visible_depth + 0.03 + np.where(RX > RX[click[1], click[0]], hidden_step_m, 0)
    )
    depth = np.minimum(visible_depth, hidden_depth)
    assert np.all(visible_depth < hidden_depth)
    # Every RGB ray hits the same opaque face before reaching the hidden surface.
    return {**recording, "depth_m": depth.astype(visible_depth.dtype)}, hidden_depth


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from site_assessment import Intrinsics, assess

    recording, click = render("covered", 410000, "clear")
    smooth, floor_a = first_returns(recording, click, 0.0)
    stepped, floor_b = first_returns(recording, click, 0.22)
    assert np.max(np.abs(floor_a - floor_b)) > 0.21
    # An exposed rigid slab made from the same material presents the identical
    # face without a concealed support. Its geometry is determinately suitable.
    slab = recording
    assert all(
        np.array_equal(smooth[k], stepped[k]) and np.array_equal(slab[k], smooth[k])
        for k in smooth
    )
    digest = hashlib.sha256()
    for key in sorted(smooth):
        digest.update(smooth[key].tobytes())
    status = assess(
        smooth["rgb_frames"],
        smooth["heights_m"],
        Intrinsics(*smooth["intrinsics"]),
        click,
        depth_m=smooth["depth_m"],
        surface_visible=False,
    ).status
    assert status == "unknown"
    for scene in (slab, stepped):
        score = assess(
            scene["rgb_frames"],
            scene["heights_m"],
            Intrinsics(*scene["intrinsics"]),
            click,
            depth_m=scene["depth_m"],
            surface_visible=True,
        )
        assert score.status == "suitable"
    print("Same confirmation and returns give suitable on slab and hidden step.")
    print(f"Withheld operator confirmation: {status}")
    print(f"Identical camera inputs at {click}; array SHA-256 {digest.hexdigest()}")


if __name__ == "__main__":
    main()
