"""Inspect an operator-selected point in a local recording."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from recorded_sensor_quality import Timestamp
from site_assessment import Intrinsics, Limits, assess


@dataclass(frozen=True)
class Recording:
    frames: np.ndarray
    heights_m: np.ndarray
    intrinsics: Intrinsics
    depth_m: np.ndarray | None
    horizontal_offsets_m: np.ndarray | None
    attitude_offsets_rad: np.ndarray | None
    rgb_reference_timestamp: Timestamp | None = None
    depth_timestamp: Timestamp | None = None


def _capture_timestamp(archive, ns_key: str, timebase_key: str) -> Timestamp:
    ns = archive[ns_key]
    timebase = archive[timebase_key]
    if ns.shape != () or ns.dtype.kind not in "iu" or ns.item() < 0:
        raise ValueError(f"{ns_key} must be a nonnegative scalar integer nanosecond count")
    if timebase.shape != () or timebase.dtype.kind != "U" or not timebase.item().strip():
        raise ValueError(f"{timebase_key} must be a nonblank scalar Unicode string")
    return Timestamp(ns.item(), timebase.item())


def load_recording(path: Path) -> Recording:
    recording = np.load(path, allow_pickle=False)
    if isinstance(recording, np.ndarray):
        raise ValueError("recording must be an NPZ archive")
    with recording as archive:
        frames = archive["rgb_frames"]
        heights_m = archive["heights_m"]
        intrinsics = archive["intrinsics"]
        depth_m = archive["depth_m"] if "depth_m" in archive else None
        horizontal_offsets_m = archive.get("horizontal_offsets_m")
        attitude_offsets_rad = archive.get("attitude_offsets_rad")
        rgb_reference_timestamp = depth_timestamp = None
        timing_keys = {
            "rgb_reference_timestamp_ns", "depth_timestamp_ns", "rgb_timebase", "depth_timebase",
        }
        provided_timing_keys = timing_keys.intersection(archive.files)
        if provided_timing_keys:
            if depth_m is None or provided_timing_keys != timing_keys:
                raise ValueError(
                    "depth timing requires depth_m, rgb_reference_timestamp_ns, "
                    "depth_timestamp_ns, rgb_timebase and depth_timebase"
                )
            rgb_reference_timestamp = _capture_timestamp(
                archive, "rgb_reference_timestamp_ns", "rgb_timebase"
            )
            depth_timestamp = _capture_timestamp(archive, "depth_timestamp_ns", "depth_timebase")

    if (
        frames.ndim != 4
        or frames.shape[-1] != 3
        or not all(frames.shape)
        or frames.dtype != np.uint8
    ):
        raise ValueError("rgb_frames must be a nonempty uint8 array of shape (N, H, W, 3)")
    if heights_m.shape != (len(frames),) or heights_m.dtype.kind not in "fiu":
        raise ValueError("heights_m must contain one numeric height per RGB frame")
    if intrinsics.shape != (4,) or intrinsics.dtype.kind not in "fiu":
        raise ValueError("intrinsics must contain four numbers (fx, fy, cx, cy)")
    if depth_m is not None and (
        depth_m.shape != frames.shape[1:3] or depth_m.dtype.kind != "f"
    ):
        raise ValueError("depth_m must be a floating-point array aligned with the first RGB frame")
    for key, values, columns in (
        ("horizontal_offsets_m", horizontal_offsets_m, 2),
        ("attitude_offsets_rad", attitude_offsets_rad, 3),
    ):
        if values is not None and (
            values.shape != (len(frames), columns) or values.dtype.kind not in "fiu"
        ):
            raise ValueError(f"{key} must be a numeric array of shape (N, {columns})")
    return Recording(
        frames,
        heights_m,
        Intrinsics(*map(float, intrinsics)),
        depth_m,
        horizontal_offsets_m,
        attitude_offsets_rad,
        rgb_reference_timestamp,
        depth_timestamp,
    )


def select_pixel(frame: np.ndarray) -> tuple[int, int] | None:
    try:
        import tkinter as tk
    except ImportError as error:
        raise RuntimeError("Tk is required for screen selection. Use --pixel X Y.") from error

    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError("Could not open a display. Use --pixel X Y.") from error

    try:
        root.title("Landing Site Assessment")
        tk.Label(root, text="Click a point to assess it. Press Esc to cancel.").pack()
        max_width = max(1, root.winfo_screenwidth() - 80)
        max_height = max(1, root.winfo_screenheight() - 160)
        height, width = frame.shape[:2]
        step = max(
            (width + max_width - 1) // max_width,
            (height + max_height - 1) // max_height,
        )
        preview = frame[::step, ::step]
        rows, cols = preview.shape[:2]
        ppm = f"P6\n{cols} {rows}\n255\n".encode("ascii") + preview.tobytes()
        image = tk.PhotoImage(data=ppm, format="PPM")
        canvas = tk.Canvas(root, width=cols, height=rows, highlightthickness=0)
        canvas.pack()
        canvas.create_image(0, 0, image=image, anchor="nw")

        point = None

        def choose(event):
            nonlocal point
            point = (event.x * step, event.y * step)
            root.quit()

        canvas.bind("<Button-1>", choose)
        root.bind("<Escape>", lambda _event: root.quit())
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.mainloop()
        return point
    finally:
        root.destroy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="local NPZ recording")
    parser.add_argument(
        "--pixel",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        help="zero-based pixel in the first frame, measured from the top left",
    )
    parser.add_argument(
        "--footprint-radius-m", required=True, type=float, help="assessment radius in metres"
    )
    parser.add_argument(
        "--surface-visible",
        action="store_true",
        help="confirm that the support surface throughout the footprint is visible",
    )
    parser.add_argument(
        "--max-depth-skew-ns",
        type=int,
        default=0,
        help="maximum absolute depth-to-reference capture skew in nanoseconds (default: 0)",
    )
    args = parser.parse_args(argv)

    try:
        recording = load_recording(args.recording)
        frames = recording.frames
        if not np.isfinite(args.footprint_radius_m) or args.footprint_radius_m <= 0:
            raise ValueError("--footprint-radius-m must be positive and finite")
        limits = Limits(
            footprint_radius_m=args.footprint_radius_m,
            max_depth_skew_ns=args.max_depth_skew_ns,
        )
        pixel = tuple(args.pixel) if args.pixel is not None else select_pixel(frames[0])
        if pixel is None:
            print("Selection cancelled.", file=sys.stderr)
            return 1
        x, y = pixel
        if not (0 <= x < frames.shape[2] and 0 <= y < frames.shape[1]):
            raise ValueError("--pixel must be inside the first RGB frame")
        report = assess(
            frames,
            recording.heights_m,
            recording.intrinsics,
            pixel,
            limits=limits,
            depth_m=recording.depth_m,
            surface_visible=args.surface_visible,
            horizontal_offsets_m=recording.horizontal_offsets_m,
            attitude_offsets_rad=recording.attitude_offsets_rad,
            rgb_reference_timestamp=recording.rgb_reference_timestamp,
            depth_timestamp=recording.depth_timestamp,
        )
        print(json.dumps({"click_xy": pixel, **report.to_dict()}, indent=2, allow_nan=False))
    except (BadZipFile, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
