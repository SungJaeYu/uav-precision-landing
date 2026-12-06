"""Render a timestamp-aligned camera replay and Gazebo trajectory for one SITL run."""

import argparse
import base64
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
from html import escape
import json
from math import ceil, cos, hypot, sin, tau
from pathlib import Path
import subprocess
import tempfile


WIDTH, HEIGHT, FPS = 1280, 720, 4
NANOSECONDS_PER_SECOND = 1_000_000_000
INK, MUTED, TRACK, ACCENT = "#eaf1f7", "#9baebf", "#354e64", "#4ae1af"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class Timeline:
    def __init__(self, rows, key="sim_time_s"):
        self.rows = sorted(rows, key=lambda row: float(row[key]))
        self.stamps = [float(row[key]) for row in self.rows]

    def at(self, stamp):
        index = bisect_right(self.stamps, stamp) - 1
        return self.rows[index] if index >= 0 else None


def label(x, y, text, size=17, color=INK):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">'
            f'{escape(str(text))}</text>')


def line(points, color=TRACK, width=2):
    segments = []
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        length = hypot(x2 - x1, y2 - y1)
        if not length:
            continue
        ox = (y2 - y1) * width / (2 * length)
        oy = (x1 - x2) * width / (2 * length)
        segments.append(f"M{x1+ox:.2f},{y1+oy:.2f} L{x2+ox:.2f},{y2+oy:.2f} "
                        f"L{x2-ox:.2f},{y2-oy:.2f} L{x1-ox:.2f},{y1-oy:.2f} Z")
    return f'<path d="{" ".join(segments)}" fill="{color}"/>'


def ring(x, y, radius, color):
    points = [(x + radius * cos(i * tau / 80), y + radius * sin(i * tau / 80))
              for i in range(81)]
    return line(points, color, 1.5)


def rect(x, y, w, h, fill, stroke="none"):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'fill="{fill}" stroke="{stroke}"/>')


def dot(x, y, radius, fill, stroke="none"):
    return f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{fill}" stroke="{stroke}"/>'


def image_embed(path, x, y, w, h):
    kind = "png" if path.suffix == ".png" else "jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<image x="{x}" y="{y}" width="{w}" height="{h}" '
            f'xlink:href="data:image/{kind};base64,{data}"/>')


def pick_path(points):
    step = max(1, ceil(len(points) / 180))
    path = points[::step]
    if path[-1] != points[-1]:
        path.append(points[-1])
    return path


class Report:
    def __init__(self, mission, limits, evaluation):
        self.mission = mission
        self.truth = Timeline(read_csv(mission / "truth.csv"))
        self.frames = Timeline(read_csv(mission / "frames.csv"), "captured_sim_s")
        self.decisions = Timeline(read_csv(mission / "decisions.csv"))
        events = read_csv(mission / "events.csv")
        self.modes = Timeline([row for row in events
                               if (row["source"], row["event"]) == ("px4", "mode")])
        blackout = {
            row["value"]: float(row["sim_time_s"]) for row in events
            if (row["source"], row["event"]) == ("controller", "image_blackout")
        }
        duration = next((row["value"] for row in events
                         if (row["source"], row["event"]) == ("controller", "blackout_duration_s")),
                        None)
        self.blackout_active = blackout.get("active", float("inf"))
        self.blackout_complete = blackout.get("complete", float("inf"))
        self.blackout_recovered = blackout.get("recovered", float("inf"))
        self.blackout_capture_floor = self.blackout_complete
        if "scheduled" in blackout and duration is not None:
            scheduled_ns = round(blackout["scheduled"] * NANOSECONDS_PER_SECOND)
            duration_ns = round(float(duration) * NANOSECONDS_PER_SECOND)
            self.blackout_capture_floor = (scheduled_ns + duration_ns) / NANOSECONDS_PER_SECOND
        if len(self.truth.rows) < 2 or self.truth.stamps[0] == self.truth.stamps[-1]:
            raise ValueError("Replay requires Gazebo truth spanning a positive duration")
        self.limits = limits
        self.evaluation = evaluation
        self.start, self.end = self.truth.stamps[0], self.truth.stamps[-1]
        self.x = [float(row["x_m"]) for row in self.truth.rows]
        self.y = [float(row["y_m"]) for row in self.truth.rows]
        self.z = [float(row["z_m"]) for row in self.truth.rows]
        self.center = limits["pad_x_m"], limits["pad_y_m"]
        self.footprint = limits["vehicle_radius_m"]
        self.side = max(1.5, 2 * max(
            abs(value - center) + self.footprint
            for values, center in [(self.x, self.center[0]), (self.y, self.center[1])]
            for value in values
        ))
        self.xy_scale = 280 / self.side
        self.z_limit = max(1, ceil(max(self.z)))
        self.contact = evaluation["metrics"].get("contact_time_s")
        self.xy_path = [self.xy(x, y) for x, y in zip(self.x, self.y)]
        self.height_path = [self.altitude(t, z) for t, z in zip(self.truth.stamps, self.z)]

    def xy(self, east, north):
        center_x, center_y = self.center
        return 950 + self.xy_scale * (east - center_x), 269 - self.xy_scale * (north - center_y)

    def altitude(self, stamp, z):
        x = 748 + 465 * ((stamp - self.start) / (self.end - self.start))
        y = 637 - 128 * z / self.z_limit
        return x, y

    def svg(self, stamp, replay, final_frame=False):
        metrics = self.evaluation["metrics"]
        index = bisect_right(self.truth.stamps, stamp) - 1
        east, north, height = self.x[index], self.y[index], self.z[index]
        truth_stamp = self.truth.stamps[index]
        frame = self.frames.at(stamp)
        mode = self.modes.at(stamp)
        decision = self.decisions.at(stamp)
        cursor_x, cursor_y = self.xy(east, north)
        altitude_x, altitude_y = self.altitude(truth_stamp, height)
        layer = [
            rect(0, 0, WIDTH, HEIGHT, "#0c1722"),
            label(40, 55, "PX4 + Gazebo precision landing", 33),
            label(40, 83, f"Actual SITL capture    •    simulation +{stamp - self.start:.2f} s", 16, MUTED),
            label(42, 125, "RECORDED DOWNWARD CAMERA", 15, MUTED),
            rect(40, 143, 640, 480, "#172536"),
            label(716, 125, "GAZEBO ENU TRAJECTORY  (METRES)", 15, MUTED),
            rect(810, 129, 280, 280, "#142232", TRACK),
        ]
        captured = float(frame["captured_sim_s"]) if frame else float("-inf")
        if self.blackout_active <= stamp < self.blackout_complete:
            layer.append(label(70, 391, "Camera input suppressed by injected blackout", 20, "#f7d083"))
        elif self.blackout_complete <= stamp and captured < self.blackout_capture_floor:
            layer.append(label(70, 391, "Waiting for a post-blackout capture", 20, "#f7d083"))
        elif frame and stamp - captured <= 0.7:
            image_path = self.mission / frame["path"]
            if image_path.is_file():
                layer.append(image_embed(image_path, 40, 143, 640, 480))
                layer.append(label(42, 652, f"Frame {frame['frame_id']}  /  captured "
                                   f"+{captured - self.start:.2f} s", 16, MUTED))
            else:
                layer.append(label(70, 391, "Recorded frame file missing", 20, MUTED))
        else:
            layer.append(label(70, 391, "No recorded camera frame at this simulation time", 19, MUTED))
        mode_name = mode["value"] if mode else "unavailable"
        state = decision["state"] if decision and stamp - float(decision["sim_time_s"]) < 0.25 else "—"
        layer.extend([
            label(42, 682, f"PX4 mode {mode_name}  /  Landing decision {state}", 17),
            dot(950, 269, self.limits["pad_radius_m"] * self.xy_scale, "#1f3d3f"),
            ring(950, 269, self.limits["pad_radius_m"] * self.xy_scale, ACCENT),
            dot(950, 269, 3, ACCENT),
            line(pick_path(self.xy_path), TRACK, 3),
            line(pick_path(self.xy_path[:index + 1]), "#6cb4ea", 3),
            ring(cursor_x, cursor_y, self.footprint * self.xy_scale, "#94ccf1"),
            dot(cursor_x, cursor_y, 5, "#f7d083"),
            label(810, 433, "East right / North up / Blue circle marks vehicle footprint", 13, MUTED),
            label(716, 483, "GAZEBO MODEL ORIGIN HEIGHT  (METRES)", 15, MUTED),
            rect(748, 509, 465, 128, "#142232", TRACK),
            label(716, 518, f"{self.z_limit}", 13, MUTED),
            label(716, 638, "0", 13, MUTED),
            label(748, 660, "0 s", 13, MUTED),
            label(1167, 660, f"{self.end - self.start:.1f} s", 13, MUTED),
            line(pick_path(self.height_path), TRACK, 3),
            line(pick_path(self.height_path[:index + 1]), "#6cb4ea", 3),
            line([(altitude_x, 509), (altitude_x, 637)], MUTED, 1),
            dot(altitude_x, altitude_y, 4, "#f7d083"),
        ])
        if self.blackout_active <= stamp < self.blackout_complete:
            layer.append(label(716, 458, "CAMERA INPUT SUPPRESSED", 15, "#f7d083"))
        elif self.blackout_complete <= stamp < self.blackout_recovered:
            layer.append(label(716, 458, "CAMERA INPUT RESTORED  /  WAITING FOR VALID FRAME", 15, "#f7d083"))
        elif self.blackout_recovered <= stamp < self.blackout_recovered + 3:
            layer.append(label(716, 458, "FRESH CAMERA FRAME ACCEPTED  /  GUIDANCE RESUMED", 15, ACCENT))
        contact_reached = self.contact is not None and stamp >= self.contact
        if not replay or final_frame or contact_reached:
            status = self.evaluation["status"].upper()
            detail = ""
            if contact_reached:
                error = metrics["center_error_m"] * 100
                method = "pad contact" if metrics["contact_method"] == "gazebo_contact" else "height crossing"
                detail = f"  /  {method} error {error:.1f} cm"
            caption = "Final evaluation" if replay and final_frame and not contact_reached else "Evaluation"
            layer.append(label(711, 690, f"{caption} {status}{detail}", 16,
                               ACCENT if status == "PASS" else "#f7d083"))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{WIDTH}" height="{HEIGHT}" font-family="DejaVu Sans, sans-serif">'
                + "".join(layer) + "</svg>")


def render(svg, output):
    subprocess.run(["magick", "-limit", "thread", "1", "-font", "Helvetica",
                    "svg:-", "-depth", "8", str(output)],
                   input=svg.encode(), check=True)


def replay_stamps(start, end, fps):
    # A frame covers [stamp, stamp + 1/fps). Avoid adding a frame at the right endpoint.
    start = Decimal(str(start))
    duration = Decimal(str(end)) - start
    return [float(start + Decimal(index) / fps) for index in range(max(1, ceil(duration * fps)))]


def encode_replay(frames, output, fps):
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps),
        "-i", str(frames / "%05d.png"), "-c:v", "libx264", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", type=Path, required=True, help="Directory with mission CSV and camera files")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=FPS,
                        help=f"Replay updates per simulated second (default: {FPS})")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    report = Report(args.mission, json.loads(args.config.read_text()),
                    json.loads(args.evaluation.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot = report.contact if report.contact is not None else report.end
    render(report.svg(snapshot, replay=False), args.out / "trajectory.png")
    with tempfile.TemporaryDirectory() as temporary, ThreadPoolExecutor(max_workers=4) as pool:
        frames = Path(temporary)
        stamps = replay_stamps(report.start, report.end, args.fps)

        def render_frame(index):
            svg = report.svg(stamps[index], replay=True, final_frame=index == len(stamps) - 1)
            render(svg, frames / f"{index:05}.png")

        list(pool.map(render_frame, range(len(stamps))))
        encode_replay(frames, args.out / "flight-replay.mp4", args.fps)


if __name__ == "__main__":
    main()
