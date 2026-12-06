"""Inspect an operator-selected point in a local recording."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from recorded_sensor_quality import Timestamp
from site_assessment import Intrinsics, Limits, _pixel_bounds, assess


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


def _review_bounds(
    recording: Recording, limits: Limits, pixel: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    camera = recording.intrinsics
    if not all(map(isfinite, (camera.fx, camera.fy, camera.cx, camera.cy))):
        return None
    if min(camera.fx, camera.fy) <= 0:
        return None
    reference_height = float(recording.heights_m[0])
    near = reference_height - limits.max_surface_z_m
    far = reference_height - limits.min_surface_z_m
    if not isfinite(far) or near <= 0:
        return None
    x, y = pixel
    ray_x = (x - camera.cx) / camera.fx
    ray_y = (y - camera.cy) / camera.fy
    click_error = limits.depth_error_m if recording.depth_m is not None else (far - near) / 2
    radius = limits.footprint_radius_m + hypot(ray_x, ray_y) * click_error
    # The click's depth may be unknown. Project the entire possible region
    # between the near and far planes, independently of depth availability.
    try:
        first, last = (
            _pixel_bounds(camera, (ray_x * depth, ray_y * depth), radius, (near, far))
            for depth in (near, far)
        )
    except (OverflowError, ValueError):
        return None
    return (
        min(first[0], last[0]),
        min(first[1], last[1]),
        max(first[2], last[2]),
        max(first[3], last[3]),
    )


def review_selection(
    recording: Recording, limits: Limits
) -> tuple[tuple[int, int], bool] | None:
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
        max_width = max(1, root.winfo_screenwidth() - 80)
        max_height = max(1, root.winfo_screenheight() - 240)
        instructions = tk.StringVar(value="Click a point to select it. Esc cancels.")
        tk.Label(root, textvariable=instructions, wraplength=max_width).pack(padx=8, pady=6)
        frame = recording.frames[0]
        height, width = frame.shape[:2]
        step = max(
            (width + max_width - 1) // max_width,
            (height + max_height - 1) // max_height,
        )
        preview = frame[::step, ::step]
        rows, cols = preview.shape[:2]

        def make_image(pixels):
            image_rows, image_cols = pixels.shape[:2]
            ppm = f"P6\n{image_cols} {image_rows}\n255\n".encode("ascii") + pixels.tobytes()
            return tk.PhotoImage(data=ppm, format="PPM")

        preview_image = make_image(preview)
        viewport = tk.Frame(root)
        viewport.pack()
        canvas = tk.Canvas(viewport, width=cols, height=rows, highlightthickness=0)
        canvas.grid(row=0, column=0)
        vertical = tk.Scrollbar(viewport, command=canvas.yview)
        horizontal = tk.Scrollbar(viewport, orient="horizontal", command=canvas.xview)
        canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        scene = canvas.create_image(0, 0, image=preview_image, anchor="nw")

        point = None
        bounds = None
        selection = None
        can_confirm = False
        detail_image = None

        def finish(visible):
            nonlocal selection
            if point is not None and (not visible or can_confirm):
                selection = (point, visible)
                root.quit()

        controls = tk.Frame(root)
        controls.pack(padx=8, pady=6)
        exposed = tk.Button(
            controls, text="Support visible", state="disabled", command=lambda: finish(True)
        )
        exposed.pack(side="left", padx=4)
        unsure = tk.Button(
            controls, text="Covered or unsure", state="disabled", command=lambda: finish(False)
        )
        unsure.pack(side="left", padx=4)
        zoom = tk.Button(controls, text="Review at full resolution", state="disabled")
        if step > 1:
            zoom.pack(side="left", padx=4)
        tk.Button(controls, text="Cancel", command=root.quit).pack(side="left", padx=4)

        def review_detail():
            nonlocal detail_image, can_confirm
            left, top, right, bottom = bounds
            detail_image = make_image(frame[top:bottom, left:right])
            canvas.itemconfigure(scene, image=detail_image)
            canvas.delete("review")
            region_width, region_height = right - left, bottom - top
            canvas.configure(scrollregion=(0, 0, region_width, region_height))
            if region_width > cols:
                horizontal.grid(row=1, column=0, sticky="ew")
            if region_height > rows:
                vertical.grid(row=0, column=1, sticky="ns")
            canvas.xview_moveto(0)
            canvas.yview_moveto(0)
            can_confirm = True
            exposed.configure(state="normal")
            zoom.configure(text="Back to image", command=back_to_preview)
            instructions.set(
                "Review area at full resolution. Scroll to inspect the entire region. "
                "Confirm only if the support is visible throughout."
            )

        def back_to_preview():
            nonlocal detail_image, can_confirm
            canvas.itemconfigure(scene, image=preview_image)
            canvas.configure(scrollregion=(0, 0, cols, rows))
            horizontal.grid_remove()
            vertical.grid_remove()
            detail_image = None
            can_confirm = False
            draw_review()

        def draw_review():
            nonlocal can_confirm
            canvas.delete("review")
            full_area = False
            if bounds is not None:
                left, top, right, bottom = bounds
                canvas.create_rectangle(
                    max(0, left / step), max(0, top / step),
                    min(cols - 1, (right - 1) / step), min(rows - 1, (bottom - 1) / step),
                    outline="#ffce55", width=2, dash=(5, 3), tags="review",
                )
                full_area = 0 <= left < right <= width and 0 <= top < bottom <= height
            x, y = (coordinate / step for coordinate in point)
            canvas.create_oval(
                x - 4, y - 4, x + 4, y + 4,
                outline="#ffce55", width=2, tags="review",
            )
            can_confirm = full_area and step == 1
            if full_area:
                instructions.set(
                    "Dashed box: possible footprint area, not a measured outline. "
                    + ("Confirm only if the support is visible throughout." if can_confirm
                       else "Review it at full resolution before confirming.")
                )
            else:
                instructions.set(
                    "The full review area is unavailable in this image. Choose another point "
                    "or mark it covered or unsure."
                )
            exposed.configure(state="normal" if can_confirm else "disabled")
            unsure.configure(state="normal")
            zoom.configure(
                text="Review at full resolution", command=review_detail,
                state="normal" if full_area else "disabled",
            )

        def choose(event):
            nonlocal point, bounds
            if detail_image is not None or not (0 <= event.x < cols and 0 <= event.y < rows):
                return
            point = (event.x * step, event.y * step)
            bounds = _review_bounds(recording, limits, point)
            draw_review()

        canvas.bind("<Button-1>", choose)
        root.bind("<Escape>", lambda _event: root.quit())
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.mainloop()
        return selection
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
        help="with --pixel, confirm that the support surface throughout the footprint is visible",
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
        if args.pixel is None:
            selection = review_selection(recording, limits)
            if selection is None:
                print("Selection cancelled.", file=sys.stderr)
                return 1
            pixel, surface_visible = selection
        else:
            pixel, surface_visible = tuple(args.pixel), args.surface_visible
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
            surface_visible=surface_visible,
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
