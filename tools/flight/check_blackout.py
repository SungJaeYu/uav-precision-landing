"""Check camera blackout evidence independently of the landing verdict."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path


def check(events, decisions):
    phases = {
        row["value"]: float(row["sim_time_s"])
        for row in events
        if row["source"] == "controller" and row["event"] == "image_blackout"
    }
    scheduled, active, complete, recovered = (
        phases[phase] for phase in ("scheduled", "active", "complete", "recovered")
    )
    duration, = [
        float(row["value"])
        for row in events
        if row["source"] == "controller" and row["event"] == "blackout_duration_s"
    ]
    if not 0 < duration or not scheduled < active < complete <= recovered:
        raise ValueError("blackout events are out of order")
    if complete < scheduled + duration - 1e-6:
        raise ValueError("camera was restored before the configured blackout ended")

    rows = [(float(row["sim_time_s"]), row) for row in decisions]
    preceding = [row for time, row in rows if time == scheduled]
    if not preceding or float(preceding[-1]["vd_m_s"]) <= 0:
        raise ValueError("blackout was not exercised during commanded descent")
    during = [(time, row) for time, row in rows if active <= time < complete]
    if not during or during[0][0] != active:
        raise ValueError("missing decision evidence at blackout entry")
    times = [time for time, _ in during] + [complete]
    max_gap = max(right - left for left, right in zip(times, times[1:]))
    if max_gap > 0.15 or times[0] - scheduled > 0.15:
        raise ValueError("decision evidence has a gap during blackout")
    for _, row in during:
        velocity = [float(row[key]) for key in ("vn_m_s", "ve_m_s", "vd_m_s")]
        if (row["state"] != "Hold" or row["observation_reason"] != "injected_image_blackout"
                or velocity != [0.0, 0.0, 0.0]):
            raise ValueError("blackout contained a non-hold velocity command")

    recovery = [row for time, row in rows if time == recovered]
    if not recovery or recovery[-1]["state"] not in ("Align", "Descend"):
        raise ValueError("missing vision-guided decision at recovery")
    frame_id = int(recovery[-1]["frame_id"])
    age_ms = float(recovery[-1]["frame_age_ms"])
    if (not isfinite(age_ms) or not 0 <= age_ms <= 200
            or frame_id <= int(preceding[-1]["frame_id"])
            or recovered - age_ms / 1000 < scheduled + duration - 0.002):
        raise ValueError("recovery did not use a fresh post-blackout frame")

    return {
        "status": "pass", "blackout_s": duration, "hold_commands": len(during),
        "max_decision_gap_s": max_gap, "recovery_after_blackout_s": recovered - complete,
        "recovery_frame_id": frame_id, "recovery_frame_age_ms": age_ms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    try:
        with (args.trial / "events.csv").open() as events, (
            args.trial / "decisions.csv").open() as decisions:
            result = check(list(csv.DictReader(events)), csv.DictReader(decisions))
    except (OSError, KeyError, ValueError, csv.Error) as error:
        result = {"status": "fail", "reason": str(error)}
    print(json.dumps(result, indent=2))
    return int(result["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
