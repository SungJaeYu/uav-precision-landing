"""Check outbound MAVLink, sampled PX4 state and Gazebo truth during a blackout."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flight"))
from check_blackout import BlackoutViolation, check_trial  # noqa: E402

WIRE_GAP_S = 0.2
PX4_GAP_S = 0.3
PX4_MODE_GAP_S = 0.75
PX4_ENTRY_S = 0.012
ZERO = (0.0, 0.0, 0.0)


class Inconclusive(ValueError):
    """Evidence cannot support a verdict."""


class Unsafe(ValueError):
    """Recorded behavior violates a transport check."""


def require(condition, reason, error=Inconclusive):
    if not condition:
        raise error(reason)


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def number(value):
    value = float(value)
    require(isfinite(value), "non-finite evidence value")
    return value


def ordered(times, name):
    require(times and all(isfinite(t) for t in times), f"missing or non-finite {name} timestamps")
    require(all(a <= b for a, b in zip(times, times[1:])), f"unordered {name} timestamps")


def coverage(times, start, end, limit, name):
    require(start < end and times, f"empty {name} interval")
    points = [start, *times, end]
    ordered(points, name)
    gap = max(b - a for a, b in zip(points, points[1:]))
    require(gap <= limit, f"{name} coverage gap of {gap:.3f} s exceeds {limit} s")
    return gap


def wire_velocity(row):
    require(int(row["target_port"]) == 14580 and int(row["mask"]) == 3527,
            "unexpected PX4 destination or velocity mask", Unsafe)
    if "frame" in row:
        require((row["frame"], row["system"], row["component"]) == ("1", "1", "1"),
                "unexpected MAVLink reference frame or destination IDs", Unsafe)
    return tuple(number(row[axis]) for axis in ("vx", "vy", "vz"))


def publication_delay(packet, decision, tick, uncertainty):
    stamp = decision.get("publish_started_monotonic_s")
    if not stamp:
        return None
    published = number(stamp)
    require(published >= tick, "publication timestamp precedes its control tick")
    monotonic_delay = number(packet["monotonic_s"]) - published
    if uncertainty is None:
        return monotonic_delay
    packet_realtime = packet.get("kernel_realtime_ns")
    decision_realtime = decision.get("publish_started_realtime_ns")
    if packet_realtime and decision_realtime:
        realtime_delay = (int(packet_realtime) - int(decision_realtime)) / 1e9
        require(abs(realtime_delay - monotonic_delay) <= uncertainty + 0.001,
                "realtime and monotonic clock order disagree")
        require(realtime_delay >= 0, "wire movement precedes the fresh decision", Unsafe)
        return realtime_delay
    require(monotonic_delay >= -uncertainty, "wire movement precedes the fresh decision", Unsafe)
    require(monotonic_delay >= uncertainty,
            "kernel timestamp uncertainty overlaps fresh decision publication")
    return monotonic_delay


def check_wire(packets, commands, ticks, decisions, controller, capture=None, *, abort_hold_ns=None):
    def tick(sim):
        matches = [number(row["started_monotonic_s"]) for row in ticks
                   if number(row["sim_time_s"]) == sim]
        require(len(matches) == 1, f"no unique monotonic control tick at simulation time {sim}")
        return matches[0]

    def frame_decision(phase, sim):
        matches = [row for row in decisions
                   if number(row["sim_time_s"]) == sim
                   and int(row["frame_id"]) == controller[f"{phase}_frame_id"]]
        require(len(matches) == 1, f"no unique {phase} decision for outbound comparison")
        return matches[0]

    scheduled = tick(controller["scheduled_time_s"])
    active = tick(controller["active_time_s"])
    sustained = controller["outcome"] == "safe_deadline_abort"
    end = tick(controller["abort_time_s"] if sustained else controller["resume_time_s"])
    recovered = end if sustained else tick(controller["recovered_time_s"])
    packet_times = [number(row["monotonic_s"]) for row in packets]
    ordered(packet_times, "MAVLink")
    pre = [i for i, time in enumerate(packet_times) if scheduled <= time < active]
    require(any(wire_velocity(packets[i])[2] > 0 for i in pre),
            "no positive-down MAVLink packet between scheduling and activation")
    land = [number(row["monotonic_s"]) for row in commands if int(row["command"]) == 21]
    require(not any(time <= end for time in land) and not (sustained and land),
            "MAVLink LAND command inside blackout or before authorized resumption", Unsafe)
    window = [i for i, time in enumerate(packet_times) if active <= time < recovered]
    require(window, "no MAVLink packet inside active blackout")
    require(all(wire_velocity(packets[i]) == ZERO for i in window),
            "nonzero outbound velocity during blackout or before camera recovery", Unsafe)
    settling = [i for i, time in enumerate(packet_times) if recovered <= time < end]
    require(all(wire_velocity(packets[i])[2] == 0 for i in settling),
            "vertical outbound velocity before authorized resumption", Unsafe)
    gap = coverage([packet_times[i] for i in window + settling], active, end,
                   WIRE_GAP_S, "MAVLink")
    result = {"zero_outbound_packets": len(window), "max_outbound_gap_s": gap,
              "land_commands": len(land)}
    after = [i for i, time in enumerate(packet_times) if time >= end]
    uncertainty = None if capture is None else number(capture["clock_uncertainty_s"])
    require(uncertainty is None or 0 <= uncertainty < 0.02,
            "kernel timestamp uncertainty exceeds 20 ms")
    missing = capture is None
    if sustained:
        terminal = len(packets) - 1
        require(packet_times[terminal] >= end - (uncertainty or 0),
                "missing terminal MAVLink zero in the deadline control tick")
        require(all(wire_velocity(packets[i]) == ZERO for i in after),
                "nonzero outbound velocity at or after the deadline", Unsafe)
        require(packet_times[terminal] - packet_times[window[-1]] <= WIRE_GAP_S,
                "MAVLink coverage gap before terminal zero")
        result["terminal_zero_delay_s"] = packet_times[terminal] - end
        terminal_realtime = packets[terminal].get("kernel_realtime_ns")
        if abort_hold_ns is None or not terminal_realtime or uncertainty is None:
            missing = True
            result["reason"] = "missing same-clock evidence of the abort hold transmission"
        else:
            hold_delay = (int(terminal_realtime) - abort_hold_ns) / 1e9
            require(hold_delay >= 0, "no terminal MAVLink zero after abort hold started")
            require(packet_times[terminal] - hold_delay >= end - uncertainty,
                    "abort hold timestamp does not align with the deadline tick")
            result["terminal_zero_after_abort_hold_s"] = hold_delay
    else:
        first = next((i for i in after if wire_velocity(packets[i])[2] > 0), None)
        require(first is not None, "missing positive-down MAVLink packet after resumption")
        for i in after:
            if i > first:
                break
            velocity = wire_velocity(packets[i])
            require(velocity[2] >= 0, "upward MAVLink velocity before resumed descent", Unsafe)
        require(not land or min(land) > packet_times[first],
                "MAVLink LAND was sent before resumed wire descent", Unsafe)
        require(packet_times[first] - end <= WIRE_GAP_S,
                "no timely outbound descent after authorized resumption")
        result["resume_wire_delay_from_tick_s"] = packet_times[first] - end
        resume = frame_decision("resume", controller["resume_time_s"])
        require(number(resume["vd_m_s"]) > 0, "resumed decision lacks positive down velocity")
        delay = publication_delay(packets[first], resume, end, uncertainty)
        missing |= delay is None
        if delay is not None:
            result["resume_wire_delay_from_decision_s"] = delay
        lateral = next((i for i in settling if wire_velocity(packets[i]) != ZERO), None)
        if lateral is not None:
            recovery = frame_decision("recovery", controller["recovered_time_s"])
            missing |= publication_delay(packets[lateral], recovery, recovered, uncertainty) is None

    if capture is not None:
        require(capture["kernel_dropped_packets"] == 0, "kernel dropped packets in wire capture")
        started = number(capture["started_monotonic_s"])
        stopped = number(capture["stopped_monotonic_s"])
        require(started <= scheduled and stopped >= packet_times[-1], "truncated wire capture")
        require(stopped >= end and stopped > recovered, "wire capture ended before its required tail")
    result["status"] = "inconclusive" if missing else "pass"
    if missing:
        result.setdefault("reason", "capture integrity or exact publication ordering unavailable")
    return result


def check_px4(setpoints, modes, active, end):
    setpoint_times = [time for time, _ in setpoints]
    mode_times = [time for time, _ in modes]
    ordered(setpoint_times, "PX4 trajectory setpoint")
    ordered(mode_times, "PX4 vehicle status")
    pre = [(time, velocity) for time, velocity in setpoints
           if active - PX4_GAP_S <= time < active]
    require(pre and all(isfinite(v) for v in pre[-1][1]) and pre[-1][1][2] > 0,
            "missing pre-blackout PX4 positive-down trajectory sample")
    inside = [(time, velocity) for time, velocity in setpoints if active <= time < end]
    boundary_nonzero = 0
    for time, velocity in inside:
        require(all(isfinite(v) for v in velocity), "non-finite PX4 velocity in guidance window")
        if velocity != ZERO and time < active + PX4_ENTRY_S and velocity == pre[-1][1]:
            boundary_nonzero += 1
        else:
            require(velocity == ZERO, "nonzero PX4 trajectory velocity during blackout", Unsafe)
    interior = [time for time, _ in inside if time >= active + PX4_ENTRY_S]
    gap = coverage(interior, active + PX4_ENTRY_S, end, PX4_GAP_S, "PX4 zero trajectory")
    nav_pre = [(time, mode) for time, mode in modes if time <= active]
    require(nav_pre and active - nav_pre[-1][0] <= PX4_MODE_GAP_S,
            "missing PX4 vehicle status at blackout entry")
    nav = [nav_pre[-1], *((time, mode) for time, mode in modes if active < time < end)]
    require(all(mode == 14 for _, mode in nav), "PX4 left OFFBOARD inside blackout", Unsafe)
    coverage([time for time, _ in nav], nav[0][0], end, PX4_MODE_GAP_S,
             "PX4 vehicle status")
    return {"status": "pass", "zero_trajectory_samples": len(inside) - boundary_nonzero,
            "max_trajectory_gap_s": gap, "entry_previous_setpoint_samples": boundary_nonzero,
            "nav_state_numeric": 14}


def check_px4_anchors(events, position, start, end):
    def clock_event(name):
        matches = [row for row in events if (row["source"], row["event"]) == ("controller", name)]
        require(len(matches) <= 1, f"ambiguous PX4 time anchor {name}")
        return matches[0] if matches else None

    start_anchor = clock_event("blackout_trigger_px4_time_boot_ms")
    end_anchor = clock_event("blackout_end_px4_time_boot_ms")
    if start_anchor is None or end_anchor is None:
        return None
    velocity = clock_event("blackout_trigger_vz_m_s")
    require(velocity is not None, "missing trigger velocity for PX4 time anchor")
    trigger_vz = number(velocity["value"])
    require(number(velocity["sim_time_s"]) == start,
            "trigger velocity and PX4 clock anchor came from different ticks")
    offsets = []
    for anchor, expected, vz in ((start_anchor, start, trigger_vz), (end_anchor, end, None)):
        sim = number(anchor["sim_time_s"])
        require(sim == expected, "PX4 time anchor was recorded outside its boundary tick")
        milliseconds = int(anchor["value"])
        matches = [int(time) for time, down in zip(position["timestamp"], position["vz"])
                   if int(time) // 1000 == milliseconds
                   and (vz is None or float(down) == vz)]
        require(matches, "logged PX4 local-position samples lack a matching telemetry clock anchor")
        age = sim - max(matches) / 1e6
        require(-0.004 <= age <= 0.15, "PX4 telemetry and Gazebo clock anchor exceed 150 ms age")
        offsets.append(age)
    return offsets


def read_px4(trial, controller):
    from pyulog import ULog

    logs = list((trial / "px4-ulog").rglob("*.ulg"))
    require(len(logs) == 1, "expected one PX4 ULog in px4-ulog")
    log = ULog(str(logs[0]))
    require(not log.dropouts and not log.file_corruption, "PX4 ULog has dropouts or corruption")
    sp = log.get_dataset("trajectory_setpoint").data
    nav = log.get_dataset("vehicle_status").data
    end = controller.get("abort_time_s", controller.get("complete_time_s"))
    offsets = check_px4_anchors(rows(trial / "events.csv"),
                                log.get_dataset("vehicle_local_position").data,
                                controller["scheduled_time_s"], end)
    try:
        result = check_px4(
            [(int(t) / 1e6, (float(x), float(y), float(z))) for t, x, y, z in zip(
                sp["timestamp"], sp["velocity[0]"], sp["velocity[1]"], sp["velocity[2]"])],
            [(int(t) / 1e6, int(mode)) for t, mode in zip(nav["timestamp"], nav["nav_state"])],
            controller["active_time_s"], end,
        )
    except Unsafe as error:
        if offsets is not None:
            raise
        return {"status": "inconclusive", "reason": "missing paired Gazebo and PX4 clock anchors",
                "sample_observation_at_nominal_times": str(error)}
    if offsets is None:
        return dict(result, status="inconclusive", sample_checks="pass",
                    reason="missing paired Gazebo and PX4 clock anchors")
    return dict(result, telemetry_anchor_age_s=offsets)


def truth_summary(trial, controller):
    start = controller["active_time_s"]
    end = controller.get("abort_time_s", controller.get("complete_time_s"))
    poses = [(time, number(row["z_m"])) for row in rows(trial / "truth.csv")
             if start <= (time := number(row["sim_time_s"])) <= end]
    config = json.loads((trial / "acceptance.json").read_text())
    max_gap = number(config["max_sample_gap_s"])
    contact_height = number(config["contact_z_m"])
    minimum_clearance = number(config["min_airborne_height_m"])
    require(max_gap > 0 and minimum_clearance > 0, "invalid Gazebo acceptance limits")
    gap = coverage([time for time, _ in poses], start, end, max_gap, "Gazebo truth")
    contacts = rows(trial / "contacts.csv")
    require(not any(start <= number(row["sim_time_s"]) <= end for row in contacts),
            "Gazebo recorded pad contact during the blackout", Unsafe)
    landed_events = [row for row in rows(trial / "events.csv")
                     if (row["source"], row["event"], row["value"]) ==
                     ("px4", "landed", "true")]
    require(not any(start <= number(row["sim_time_s"]) <= end for row in landed_events),
            "PX4 reported landing during the blackout", Unsafe)
    heights = [z for _, z in poses]
    lowest = min(heights)
    require(lowest > contact_height + minimum_clearance,
            "Gazebo truth did not demonstrate the required airborne clearance")
    return {"status": "pass", "samples": len(heights), "max_truth_gap_s": gap,
            "minimum_height_m": lowest, "last_height_m": heights[-1],
            "vertical_span_m": max(heights) - lowest,
            "last_minus_first_height_m": heights[-1] - heights[0]}


def outcome(check):
    try:
        return check()
    except (Unsafe, BlackoutViolation) as error:
        return {"status": "fail", "reason": str(error)}
    except (OSError, ImportError, KeyError, IndexError, TypeError, ValueError, csv.Error) as error:
        return {"status": "inconclusive", "reason": str(error)}


def analyze(trial, expect_timeout=False, wire_path=None, command_path=None):
    controller = check_trial(trial, expect_timeout=expect_timeout)
    require(json.loads((trial / "capture.json").read_text())["complete"] is True,
            "mission evidence capture was incomplete")
    capture_file = trial / "mavlink-capture.json"
    require(not capture_file.exists() or (wire_path is None and command_path is None),
            "external CSV paths cannot use this trial's MAVLink capture receipt")

    def wire():
        capture = json.loads(capture_file.read_text()) if capture_file.exists() else None
        abort_hold = None
        if expect_timeout:
            markers = [row for row in rows(trial / "events.csv")
                       if (row["source"], row["event"]) ==
                       ("watchdog", "abort_hold_started_realtime_ns")]
            require(len(markers) <= 1, "ambiguous abort hold transmission timestamp")
            if markers:
                require(number(markers[0]["sim_time_s"]) == controller["abort_time_s"],
                        "abort hold timestamp is outside its terminal control tick")
                abort_hold = int(markers[0]["value"])
        return check_wire(
            rows(wire_path or trial / "mavlink.csv"), rows(command_path or trial / "commands.csv"),
            rows(trial / "control-timing.csv"), rows(trial / "decisions.csv"), controller, capture,
            abort_hold_ns=abort_hold,
        )

    checks = {"mavlink": outcome(wire), "px4_ulog": outcome(lambda: read_px4(trial, controller)),
              "gazebo_truth": outcome(lambda: truth_summary(trial, controller))}
    statuses = {item["status"] for item in checks.values()}
    status = next(value for value in ("fail", "inconclusive", "pass") if value in statuses)
    observed_end = controller.get("abort_time_s", controller.get("complete_time_s"))
    return {"status": status,
            "observed_blackout_s": observed_end - controller["scheduled_time_s"],
            "controller": controller, **checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--expect-timeout", action="store_true")
    parser.add_argument("--wire", type=Path, help="legacy external MAVLink CSV")
    parser.add_argument("--commands", type=Path, help="legacy external command CSV")
    args = parser.parse_args()
    result = outcome(lambda: analyze(args.trial, args.expect_timeout, args.wire, args.commands))
    print(json.dumps(result, indent=2))
    return {"pass": 0, "fail": 1, "inconclusive": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
