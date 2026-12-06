#!/usr/bin/env python3
"""Evaluate one SITL run with two CSVs on the same simulation clock.

Truth CSV: sim_time_s,x_m,y_m,z_m[,contact]. Strictly increasing timestamps.
Positions use Gazebo world ENU and metres. Optional contact is 0 or 1 for
vehicle-to-surface contact. Without it, the first descending crossing of the
configured vehicle reference height at pad contact supplies a contact estimate.
Use --contacts with the mission's Gazebo contact CSV (sim_time_s and collision
metadata) to interpolate pose at actual contact time instead.

Moving-pad trials require --contacts, --pad-truth (the pad model's stamped
world ENU poses), and --pad-speed-m-s (the initial positive eastward speed).
Use --pad-profile distance-ramps for the distance-triggered speed profile.
An end-to-end pass also requires a verified airborne image selection of marker 7.

Events CSV: sim_time_s,source,event,value. Nondecreasing timestamps.
Record initial state, then changes: px4,landed,true|false;
px4,mode,OFFBOARD|LAND|AUTO_LAND|<other mode>; and
controller,vision_guidance,true|false (true when a valid observation drives a
new guidance update). Record gazebo,reset,true on world/model resets.

The config JSON fields and units appear in --help. Declare them before the run.
Exit codes: 0 pass, 1 measured failure, 2 insufficient or invalid evidence.
"""
import argparse
from bisect import bisect_left, bisect_right
import csv
from dataclasses import dataclass, replace
from itertools import pairwise
import json
import math

from flight.pad_motion import (
    DISTANCE_RAMP_PROFILE, INITIAL_SPEED_M_S, SPEED_STATIONS, STATION_NAMES, distance_ramp_speed,
)


@dataclass(frozen=True)
class Sample:
    time: float
    x: float
    y: float
    z: float
    contact: bool | None


@dataclass(frozen=True)
class Event:
    time: float
    source: str
    name: str
    value: str


CONFIG_FIELDS = (
    'pad_x_m', 'pad_y_m', 'pad_radius_m', 'vehicle_radius_m', 'contact_z_m',
    'max_sink_rate_m_s', 'timeout_s', 'max_sample_gap_s', 'max_landed_delay_s',
    'min_airborne_height_m',
)


def finite_number(value):
    if isinstance(value, bool):
        raise ValueError('boolean used as a numeric value')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('non-finite numeric value')
    return number


def read_config(path):
    with open(path, encoding='utf-8') as stream:
        values = json.load(stream)
    config = {name: finite_number(values[name]) for name in CONFIG_FIELDS}
    for name in CONFIG_FIELDS[2:]:
        if name != 'contact_z_m' and config[name] <= 0:
            raise ValueError(f'{name} must be positive')
    return config


def read_rows(path, required):
    with open(path, newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path} must have columns {", ".join(required)}')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'{path}:{reader.line_num} has the wrong number of fields')
            yield row


def read_truth(path):
    samples = []
    required = ('sim_time_s', 'x_m', 'y_m', 'z_m')
    for row in read_rows(path, required):
        contact = row.get('contact')
        if contact not in (None, '0', '1'):
            raise ValueError('truth contact must be 0 or 1')
        sample = Sample(
            *(finite_number(row[name]) for name in required),
            None if contact is None else contact == '1',
        )
        if samples and sample.time <= samples[-1].time:
            raise ValueError('truth timestamps must be strictly increasing')
        samples.append(sample)
    return samples


PAD_SURFACE_COLLISION = 'evaluation_pad::platform::surface'
VEHICLE_MODEL = 'landing_x500'


def is_named_pad_contact(first, second):
    if second == PAD_SURFACE_COLLISION:
        first, second = second, first
    aircraft_scope = second.split('::')
    return (first == PAD_SURFACE_COLLISION and len(aircraft_scope) >= 3
            and aircraft_scope[0] == VEHICLE_MODEL and all(aircraft_scope))


def read_contact_times(path, require_pad=False):
    if require_pad:
        stamps = set()
        fields = ('sim_time_s', 'collision1_name', 'collision2_name', 'identified_by')
        for row in read_rows(path, fields):
            stamp = finite_number(row['sim_time_s'])
            if (row['identified_by'] == 'collision_name'
                    and is_named_pad_contact(row['collision1_name'], row['collision2_name'])):
                stamps.add(stamp)
        return sorted(stamps)
    return sorted({
        finite_number(row["sim_time_s"])
        for row in read_rows(path, ("sim_time_s",))
    })


def interpolate_pose(samples, stamp, max_gap):
    index = bisect_left(samples, stamp, key=lambda sample: sample.time)
    if index < len(samples) and samples[index].time == stamp:
        return index, samples[index]
    if index == len(samples) or index == 0:
        raise ValueError('requested timestamp is outside the pose capture')
    before, after = samples[index - 1:index + 1]
    if after.time - before.time > max_gap:
        raise ValueError('pose samples too sparse to interpolate')
    fraction = (stamp - before.time) / (after.time - before.time)
    return index, Sample(
        stamp,
        before.x + fraction * (after.x - before.x),
        before.y + fraction * (after.y - before.y),
        before.z + fraction * (after.z - before.z),
        None,
    )


def with_stamped_touchdown(samples, stamp, max_gap):
    """Mark the selected return contact, interpolating the bracketing Gazebo poses."""
    samples = list(samples)
    index, pose = interpolate_pose(samples, stamp, max_gap)
    if samples[index].time != stamp:
        samples.insert(index, pose)
    samples[index] = replace(pose, contact=True)
    return samples, (index, samples[index])


def read_events(path):
    events = []
    required = ('sim_time_s', 'source', 'event', 'value')
    for row in read_rows(path, required):
        event = Event(finite_number(row['sim_time_s']), row['source'].strip().lower(),
                      row['event'].strip().lower(), row['value'].strip())
        if events and event.time < events[-1].time:
            raise ValueError('event timestamps must be nondecreasing')
        if (event.source, event.name) in (
            ('px4', 'landed'), ('controller', 'vision_guidance'), ('gazebo', 'reset'),
        ) and event.value.lower() not in ('true', 'false'):
            raise ValueError(f'{event.source}/{event.name} must use true or false')
        events.append(event)
    return events


def first_contact(samples, start_index, contact_z):
    for index in range(start_index + 1, len(samples)):
        before, after = samples[index - 1:index + 1]
        if after.contact is not None:
            if after.contact and not before.contact:
                return index, after
        elif before.z > contact_z >= after.z:
            fraction = (before.z - contact_z) / (before.z - after.z)
            return index, Sample(
                before.time + fraction * (after.time - before.time),
                before.x + fraction * (after.x - before.x),
                before.y + fraction * (after.y - before.y),
                contact_z, None,
            )
    return None


def report(status, reason, metrics):
    return {'status': status, 'reasons': [reason], 'metrics': metrics}


def moving_pad_motion(pad_samples, airborne_time, contact, max_gap, expected_speed, metrics,
                      *, ramp_origin_x=None):
    start_index, start = interpolate_pose(pad_samples, airborne_time, max_gap)
    end_index, finish = interpolate_pose(pad_samples, contact.time, max_gap)
    if pad_samples[start_index].time > airborne_time:
        start_index -= 1
    trajectory = pad_samples[start_index:end_index]
    duration = finish.time - start.time
    displacement = finish.x - start.x
    metrics.update(
        pad_contact_x_m=finish.x, pad_contact_y_m=finish.y, pad_contact_z_m=finish.z,
        pad_displacement_east_m=displacement, pad_mean_east_speed_m_s=displacement / duration,
        pad_expected_east_speed_m_s=expected_speed,
    )
    if len(trajectory) < 2:
        raise ValueError('too few pad pose samples before touchdown')
    if contact.time - trajectory[-1].time > max_gap:
        raise ValueError('last precontact pad sample is too far from touchdown')
    # Assess raw intervals strictly before the contact impulse. An interval
    # ending at or crossing the stamp still brackets the reported contact pose.
    for before, after in pairwise(trajectory):
        interval = after.time - before.time
        if interval > max_gap:
            raise ValueError('pad pose samples too sparse during flight')
        segment_speed = expected_speed
        if ramp_origin_x is not None:
            midpoint_distance = (before.x + after.x) / 2 - ramp_origin_x
            segment_speed = distance_ramp_speed(midpoint_distance)
        expected_dx = interval * segment_speed
        error = math.dist((after.x - before.x, after.y - before.y, after.z - before.z),
                          (expected_dx, 0, 0))
        if error > 0.1 * expected_dx:
            raise ValueError('measured pad segment is inconsistent with expected eastward motion '
                             f'at {before.time:.6g}–{after.time:.6g} s')
    if ramp_origin_x is not None:
        first_ramp_x = ramp_origin_x + SPEED_STATIONS[0][0]
        last_ramp_x = ramp_origin_x + SPEED_STATIONS[-1][0]
        if not start.x < first_ramp_x < last_ramp_x < trajectory[-1].x:
            raise ValueError('precontact airborne pad poses must cover both speed ramps')

        for name, (distance, _) in zip(STATION_NAMES, SPEED_STATIONS):
            station_x = ramp_origin_x + distance
            for before, after in pairwise(trajectory):
                if before.x < station_x <= after.x:
                    fraction = (station_x - before.x) / (after.x - before.x)
                    metrics[f'pad_{name}_time_s'] = before.time + fraction * (after.time - before.time)
                    break
        metrics['pad_motion_profile'] = DISTANCE_RAMP_PROFILE
    return finish


def ramp_guidance_issue(events, liftoff, contact, metrics):
    """Check guidance state across the measured ramp windows before handoff."""
    windows = {
        name: (metrics[f'pad_{name}_started_time_s'], metrics[f'pad_{name}_completed_time_s'])
        for name in ('acceleration', 'deceleration')
    }
    guidance_s = dict.fromkeys(windows, 0.0)
    mode = None
    active_since = None
    handoff = contact

    def close_guidance(stamp):
        nonlocal active_since
        if active_since is not None:
            for name, (start, end) in windows.items():
                guidance_s[name] += max(0.0, min(end, stamp) - max(start, active_since))
            active_since = None

    for event in events:
        if event.time > contact:
            break
        key = event.source, event.name
        if key == ('px4', 'mode'):
            mode = event.value.upper()
            if mode != 'OFFBOARD':
                close_guidance(event.time)
        if liftoff <= event.time and (
            (key == ('px4', 'mode') and mode in ('LAND', 'AUTO_LAND'))
            or (key == ('controller', 'phase') and event.value.lower() == 'land')
        ):
            handoff = event.time
            break
        if key == ('controller', 'vision_guidance'):
            if event.value.lower() == 'false':
                close_guidance(event.time)
            elif liftoff <= event.time and mode == 'OFFBOARD' and active_since is None:
                active_since = event.time
    close_guidance(handoff)
    metrics.update({f'pad_{name}_vision_guidance_s': duration for name, duration in guidance_s.items()})
    if handoff <= windows['deceleration'][1]:
        return 'pad speed ramps did not finish before the Land handoff'
    for name, (start, end) in windows.items():
        if not math.isclose(guidance_s[name], end - start, rel_tol=0, abs_tol=1e-9):
            return f'vision guidance was not active throughout pad {name}'
    return None


def selected_pad(events, liftoff, contact, first_guidance_index, metrics):
    selection = [(index, event) for index, event in enumerate(events)
                 if (event.source, event.name) == ('controller', 'pad_selection')]
    if len(selection) != 2:
        return 'missing one pending click and one selection result'
    (_, pending), (selected_index, selected) = selection
    try:
        request, result = json.loads(pending.value), json.loads(selected.value)
        if request['outcome'] != 'pending' or result['outcome'] != 'selected':
            return 'pending click did not select a marker'
        if type(result['marker_id']) is not int or result['marker_id'] != 7:
            return 'selection did not identify marker 7 on the evaluation pad'
        frame = result['frame']
        if (type(frame['frame_id']) is not int or frame['frame_id'] <= 0
                or type(frame['captured_ns']) is not int):
            return 'invalid selected frame identity'
        received_ns = frame.get('received_ns', frame['captured_ns'])
        selected_ns = round(selected.time * 1e9)
        if (type(received_ns) is not int or frame.get('clock', 'simulation') != 'simulation'
                or not frame['captured_ns'] <= received_ns <= selected_ns):
            return 'selected frame has an invalid simulation receipt time'
        frame_time = frame['captured_ns'] / 1e9
        if not (pending.time <= frame_time and liftoff <= frame_time
                and selected_index < first_guidance_index and selected.time <= contact):
            return 'selection was not made from an airborne frame before guidance and touchdown'
        if selected_ns - frame['captured_ns'] >= 200_000_000:
            return 'selected frame expired before selection'
        pixel = tuple(map(finite_number, result['pixel']))
        corners = [tuple(map(finite_number, point)) for point in result['corners_px']]
        if (pixel != tuple(map(finite_number, request['pixel'])) or len(pixel) != 2
                or len(corners) != 4 or any(len(point) != 2 for point in corners)):
            return 'selection result has inconsistent click or marker coordinates'
        points = [*corners, pixel]
        if any(not (0 <= x < 640 and 0 <= y < 480) for x, y in points):
            return 'click or marker coordinates are outside the calibrated image'
        edges = list(zip(corners, corners[1:] + corners[:1]))
        turns, click_sides = [], []
        for ((ax, ay), (bx, by)), (cx, cy) in zip(edges, corners[2:] + corners[:2]):
            turns.append((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
            click_sides.append((bx - ax) * (pixel[1] - ay) - (by - ay) * (pixel[0] - ax))
        if not (min(turns) > 0 and min(click_sides) >= 0
                or max(turns) < 0 and max(click_sides) <= 0):
            return 'click does not fall inside the decoded marker corners'
    except (ValueError, TypeError, KeyError, OverflowError):
        return 'invalid pad selection event payload'
    metrics.update(selection_status='verified', selected_marker_id=7,
                   selection_time_s=selected.time, selection_frame_id=frame['frame_id'],
                   selection_frame_time_s=frame_time, selection_pixel=pixel)
    return None


def evaluate(samples, events, limits, contact_times=None, pad_samples=None, pad_speed=None,
             pad_profile="constant"):
    metrics = {}
    ramps = pad_profile == DISTANCE_RAMP_PROFILE
    if pad_samples is not None:
        metrics['selection_status'] = 'unverified'
    if not samples:
        return report('inconclusive', 'no Gazebo truth samples', metrics)
    run_start = samples[0].time
    deadline = run_start + limits['timeout_s']
    metrics['observed_duration_s'] = samples[-1].time - run_start

    if any(e.source == 'gazebo' and e.name == 'reset' and e.value.lower() == 'true'
           for e in events):
        return report('inconclusive', 'Gazebo reset interrupted run', metrics)

    landed = [e for e in events if (e.source, e.name) == ('px4', 'landed')]
    liftoff = next((event for before, event in zip(landed, landed[1:])
                    if before.value.lower() == 'true' and event.value.lower() == 'false'
                    and run_start <= event.time <= samples[-1].time), None)
    if liftoff is None:
        return report('inconclusive', 'missing PX4 ground-to-air transition', metrics)

    initial_index = max(0, bisect_left([s.time for s in samples], liftoff.time) - 1)
    above_pad = limits['contact_z_m'] + limits['min_airborne_height_m']
    if samples[initial_index].z >= above_pad:
        return report('inconclusive', 'Gazebo truth already airborne at PX4 liftoff', metrics)
    airborne_index = next((index for index in range(initial_index + 1, len(samples))
                           if samples[index].z >= above_pad), None)
    if airborne_index is None:
        return report('inconclusive', 'missing Gazebo evidence of vehicle becoming airborne',
                      metrics)

    if contact_times is None:
        touchdown = first_contact(samples, airborne_index, limits['contact_z_m'])
    else:
        selected = bisect_right(contact_times, samples[airborne_index].time)
        if selected == len(contact_times):
            deadline_index = bisect_left([sample.time for sample in samples], deadline)
            if airborne_index < deadline_index < len(samples):
                before, after = samples[deadline_index - 1:deadline_index + 1]
                state_at_deadline = next(
                    (event.value.lower() for event in reversed(landed) if event.time <= deadline),
                    None,
                )
                if (state_at_deadline == 'false' and min(before.z, after.z) >= above_pad
                        and after.time - before.time <= limits['max_sample_gap_s']):
                    return report('fail', 'vehicle remained airborne at simulation deadline', metrics)
            surface = 'pad contact' if pad_samples is not None else 'contact'
            return report('inconclusive',
                          f'no stamped Gazebo {surface} after verified airborne height', metrics)
        if pad_samples is not None:
            metrics.update(pad_sensor_contact=True, contact_time_s=contact_times[selected])
        try:
            samples, touchdown = with_stamped_touchdown(
                samples, contact_times[selected], limits['max_sample_gap_s'],
            )
        except ValueError as error:
            return report('inconclusive', f'invalid contact pose evidence: {error}', metrics)
    if touchdown is None:
        if samples[-1].time >= deadline:
            return report('fail', 'no touchdown before simulation deadline', metrics)
        return report('inconclusive', 'capture ended before touchdown and deadline', metrics)

    index, contact = touchdown
    metrics.update(contact_time_s=contact.time, contact_elapsed_s=contact.time - run_start,
                   contact_method='gazebo_contact' if contact.contact else 'height_crossing',
                   contact_x_m=contact.x, contact_y_m=contact.y, contact_z_m=contact.z)
    max_gap = limits['max_sample_gap_s']
    pad_x, pad_y = limits['pad_x_m'], limits['pad_y_m']
    if pad_samples is not None:
        try:
            if ramps:
                _, pad_pose = interpolate_pose(pad_samples, contact.time, max_gap)
                metrics.update(pad_contact_x_m=pad_pose.x, pad_contact_y_m=pad_pose.y,
                               pad_contact_z_m=pad_pose.z)
            else:
                pad_pose = moving_pad_motion(pad_samples, samples[airborne_index].time,
                                             contact, max_gap, pad_speed, metrics)
        except ValueError as error:
            return report('inconclusive', f'invalid moving-pad evidence: {error}', metrics)
        pad_x, pad_y = pad_pose.x, pad_pose.y
    center_error = math.hypot(contact.x - pad_x, contact.y - pad_y)
    margin = limits['pad_radius_m'] - limits['vehicle_radius_m'] - center_error
    metrics.update(center_error_m=center_error, footprint_margin_m=margin)
    if contact.time > deadline:
        return report('fail', 'touchdown after simulation deadline', metrics)

    before, latest, after = samples[index - 2:index + 1]
    precontact_interval = latest.time - before.time
    contact_interval = after.time - latest.time
    if max(precontact_interval, contact_interval) > max_gap:
        return report('inconclusive', 'Gazebo samples too sparse around touchdown', metrics)
    sink_rate = (before.z - latest.z) / precontact_interval
    # A teleport in the contact interval can otherwise leave the pre-contact slope unchanged.
    contact_interval_sink = (latest.z - after.z) / contact_interval
    if pad_samples is not None:
        try:
            _, pad_before = interpolate_pose(pad_samples, before.time, max_gap)
            _, pad_latest = interpolate_pose(pad_samples, latest.time, max_gap)
        except ValueError as error:
            return report('inconclusive', f'invalid precontact pad evidence: {error}', metrics)
        sink_rate += (pad_latest.z - pad_before.z) / precontact_interval
        contact_interval_sink += (pad_pose.z - pad_latest.z) / contact_interval
        metrics.update(
            pad_precontact_east_speed_m_s=(pad_latest.x - pad_before.x) / precontact_interval,
            relative_horizontal_speed_m_s=math.hypot(
                (latest.x - before.x) - (pad_latest.x - pad_before.x),
                (latest.y - before.y) - (pad_latest.y - pad_before.y),
            ) / precontact_interval,
            relative_vertical_speed_m_s=-sink_rate,
        )
    metrics.update(sink_rate_m_s=sink_rate, contact_interval_sink_m_s=contact_interval_sink)

    px4_touchdown = next((e for e in landed if e.time > liftoff.time
                          and e.value.lower() == 'true'), None)
    if px4_touchdown is None or not 0 <= px4_touchdown.time - contact.time <= limits[
        'max_landed_delay_s'
    ]:
        return report('inconclusive', 'PX4 landed transition does not corroborate touchdown',
                      metrics)
    metrics['px4_landed_time_s'] = px4_touchdown.time

    mode = None
    used_vision = False
    first_guidance_index = None
    for event_index, event in enumerate(events):
        if event.time > contact.time:
            break
        if (event.source, event.name) == ('px4', 'mode'):
            next_mode = event.value.upper()
            if next_mode != mode and next_mode not in ('LAND', 'AUTO_LAND'):
                used_vision = False
            if next_mode in ('LAND', 'AUTO_LAND') and mode not in (
                'OFFBOARD', 'LAND', 'AUTO_LAND',
            ):
                used_vision = False
            mode = next_mode
        elif (event.source, event.name) == ('controller', 'vision_guidance'):
            if (liftoff.time <= event.time and mode == 'OFFBOARD'
                    and event.value.lower() == 'true'):
                used_vision = True
                if first_guidance_index is None:
                    first_guidance_index = event_index
                metrics['vision_guidance_time_s'] = event.time
    guidance_handoff = mode in ('LAND', 'AUTO_LAND') and used_vision
    if not guidance_handoff and not ramps:
        return report('inconclusive', 'missing vision-guided Offboard to PX4 Land sequence',
                      metrics)

    selection_issue = None
    if pad_samples is not None and guidance_handoff:
        selection_issue = selected_pad(events, liftoff.time, contact.time,
                                       first_guidance_index, metrics)
        if selection_issue is not None:
            metrics['selection_reason'] = selection_issue
    failures = []
    if margin < 0:
        failures.append('vehicle footprint extends beyond pad')
    if max(sink_rate, contact_interval_sink) > limits['max_sink_rate_m_s']:
        failures.append('touchdown sink rate exceeds limit')
    if failures:
        if pad_samples is not None:
            metrics['physical_status'] = 'fail'
        return {'status': 'fail', 'reasons': failures, 'metrics': metrics}
    if pad_samples is not None:
        metrics['physical_status'] = 'pass'
        if not guidance_handoff:
            return report('inconclusive', 'missing vision-guided Offboard to PX4 Land sequence',
                          metrics)
        if selection_issue is not None:
            return report('inconclusive', f'pad selection unverified: {selection_issue}', metrics)
        if ramps:
            try:
                moving_pad_motion(pad_samples, samples[airborne_index].time, contact, max_gap,
                                  pad_speed, metrics, ramp_origin_x=limits['pad_x_m'])
            except ValueError as error:
                return report('inconclusive', f'invalid moving-pad evidence: {error}', metrics)
            if events[first_guidance_index].time > metrics['pad_acceleration_started_time_s']:
                return report('inconclusive', 'pad acceleration began before the selected pad guided flight',
                              metrics)
            guidance_issue = ramp_guidance_issue(events, liftoff.time, contact.time, metrics)
            if guidance_issue is not None:
                return report('inconclusive', guidance_issue, metrics)
    return report('pass', 'touchdown confirmed within limits', metrics)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f'Config JSON fields: {", ".join(CONFIG_FIELDS)}.',
    )
    parser.add_argument('--truth', required=True, help='CSV of Gazebo world-pose samples')
    parser.add_argument('--events', required=True, help='CSV of timestamped flight events')
    parser.add_argument('--config', required=True, help='JSON of predeclared acceptance limits')
    parser.add_argument('--contacts', help='CSV of Gazebo contact stamps from the mission')
    parser.add_argument('--pad-truth', help='CSV of moving-pad Gazebo world-pose samples')
    parser.add_argument('--pad-speed-m-s', help='expected initial positive world-east speed')
    parser.add_argument('--pad-profile', choices=('constant', DISTANCE_RAMP_PROFILE),
                        default='constant', help='expected eastward motion profile')
    parser.add_argument('--capture', help='JSON integrity record from the flight evidence writer')
    args = parser.parse_args()
    try:
        if args.capture is not None:
            with open(args.capture, encoding='utf-8') as stream:
                capture = json.load(stream)
            if capture["complete"] is not True:
                raise ValueError(capture["error"] or "evidence capture incomplete")
        config = read_config(args.config)
        truth = read_truth(args.truth)
        moving = (args.pad_truth is not None or args.pad_speed_m_s is not None
                  or args.pad_profile != "constant")
        pad_samples = pad_speed = None
        if moving:
            if not all((args.pad_truth, args.pad_speed_m_s, args.contacts)):
                raise ValueError('moving-pad evidence requires --pad-truth, --pad-speed-m-s and --contacts')
            pad_speed = finite_number(args.pad_speed_m_s)
            if pad_speed <= 0:
                raise ValueError('pad speed must be positive eastward')
            if args.pad_profile == DISTANCE_RAMP_PROFILE and pad_speed != INITIAL_SPEED_M_S:
                raise ValueError(f'{args.pad_profile} requires --pad-speed-m-s {INITIAL_SPEED_M_S}')
            pad_samples = read_truth(args.pad_truth)
        contacts = read_contact_times(args.contacts, moving) if args.contacts is not None else None
        result = evaluate(truth, read_events(args.events), config, contacts, pad_samples, pad_speed,
                          args.pad_profile)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        result = report('inconclusive', f'invalid capture or config: {error}', {})
    print(json.dumps(result, indent=2))
    return {'pass': 0, 'fail': 1, 'inconclusive': 2}[result['status']]


if __name__ == '__main__':
    raise SystemExit(main())
