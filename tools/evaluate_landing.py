#!/usr/bin/env python3
"""Evaluate one SITL run with two CSVs on the same simulation clock.

Truth CSV: sim_time_s,x_m,y_m,z_m[,contact]. Strictly increasing timestamps.
Positions use Gazebo world ENU and metres. Optional contact is 0 or 1 for
vehicle-to-surface contact. Without it, the first descending crossing of the
configured vehicle reference height at pad contact supplies a contact estimate.
Use --contacts with the mission's Gazebo contact CSV (sim_time_s and collision
metadata) to interpolate pose at actual contact time instead.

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
import json
import math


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


def read_contact_times(path):
    return sorted({
        finite_number(row["sim_time_s"])
        for row in read_rows(path, ("sim_time_s",))
    })


def with_stamped_touchdown(samples, stamp, max_gap):
    """Mark the selected return contact, interpolating the bracketing Gazebo poses."""
    samples = list(samples)
    index = bisect_left([sample.time for sample in samples], stamp)
    if index == len(samples) or index == 0:
        raise ValueError("Gazebo contact is outside the pose capture")
    if samples[index].time == stamp:
        samples[index] = replace(samples[index], contact=True)
    else:
        before, after = samples[index - 1:index + 1]
        if after.time - before.time > max_gap:
            raise ValueError("Gazebo pose samples too sparse to locate stamped contact")
        fraction = (stamp - before.time) / (after.time - before.time)
        samples.insert(index, Sample(
            stamp,
            before.x + fraction * (after.x - before.x),
            before.y + fraction * (after.y - before.y),
            before.z + fraction * (after.z - before.z),
            True,
        ))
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


def evaluate(samples, events, limits, contact_times=None):
    metrics = {}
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
            return report('inconclusive', 'no stamped Gazebo contact after verified airborne height',
                          metrics)
        samples, touchdown = with_stamped_touchdown(
            samples, contact_times[selected], limits['max_sample_gap_s'],
        )
    if touchdown is None:
        if samples[-1].time >= deadline:
            return report('fail', 'no touchdown before simulation deadline', metrics)
        return report('inconclusive', 'capture ended before touchdown and deadline', metrics)

    index, contact = touchdown
    metrics.update(contact_time_s=contact.time, contact_elapsed_s=contact.time - run_start,
                   contact_method='gazebo_contact' if contact.contact else 'height_crossing',
                   contact_x_m=contact.x, contact_y_m=contact.y, contact_z_m=contact.z)
    center_error = math.hypot(contact.x - limits['pad_x_m'], contact.y - limits['pad_y_m'])
    margin = limits['pad_radius_m'] - limits['vehicle_radius_m'] - center_error
    metrics.update(center_error_m=center_error, footprint_margin_m=margin)
    if contact.time > deadline:
        return report('fail', 'touchdown after simulation deadline', metrics)

    max_gap = limits['max_sample_gap_s']
    before, latest, after = samples[index - 2:index + 1]
    precontact_interval = latest.time - before.time
    contact_interval = after.time - latest.time
    if max(precontact_interval, contact_interval) > max_gap:
        return report('inconclusive', 'Gazebo samples too sparse around touchdown', metrics)
    sink_rate = (before.z - latest.z) / precontact_interval
    # A teleport in the contact interval can otherwise leave the pre-contact slope unchanged.
    contact_interval_sink = (latest.z - after.z) / contact_interval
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
    for event in events:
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
                metrics['vision_guidance_time_s'] = event.time
    if mode not in ('LAND', 'AUTO_LAND') or not used_vision:
        return report('inconclusive', 'missing vision-guided Offboard to PX4 Land sequence',
                      metrics)

    failures = []
    if margin < 0:
        failures.append('vehicle footprint extends beyond pad')
    if max(sink_rate, contact_interval_sink) > limits['max_sink_rate_m_s']:
        failures.append('touchdown sink rate exceeds limit')
    if failures:
        return {'status': 'fail', 'reasons': failures, 'metrics': metrics}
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
        contacts = read_contact_times(args.contacts) if args.contacts is not None else None
        result = evaluate(truth, read_events(args.events), config, contacts)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        result = report('inconclusive', f'invalid capture or config: {error}', {})
    print(json.dumps(result, indent=2))
    return {'pass': 0, 'fail': 1, 'inconclusive': 2}[result['status']]


if __name__ == '__main__':
    raise SystemExit(main())
