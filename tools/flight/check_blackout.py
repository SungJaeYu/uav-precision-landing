"""Check camera blackout evidence independently of the landing verdict."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path


MAX_DECISION_GAP_S = 0.15
MAX_FRAME_AGE_MS = 200
NANOSECONDS_PER_MILLISECOND = 1_000_000
NANOSECONDS_PER_SECOND = 1_000_000_000
TIME_ROUNDING_S = 1e-9
ZERO_VELOCITY = (0, 0, 0)
DEADLINE_ERROR = "RuntimeError: simulation deadline in guidance"


class BlackoutEvidenceError(ValueError):
    """The supplied evidence cannot establish the requested blackout outcome."""


class BlackoutViolation(ValueError):
    """The recorded controller behavior contradicts the requested outcome."""


def finite_number(value):
    number = float(value)
    if not isfinite(number):
        raise BlackoutEvidenceError("blackout evidence contains a nonfinite number")
    return number


def evidence_time(row):
    time = finite_number(row["sim_time_s"])
    if time < 0:
        raise BlackoutEvidenceError("blackout evidence contains a negative time")
    return time


def event_time(events, source, event, value=None):
    matches = [
        evidence_time(row) for row in events
        if row["source"] == source and row["event"] == event
        and (value is None or row["value"] == value)
    ]
    if len(matches) != 1:
        raise BlackoutEvidenceError(f"expected exactly one {source} {event} event for {value}")
    return matches[0]


def check_coverage(times):
    max_gap = max(right - left for left, right in zip(times, times[1:]))
    if max_gap > MAX_DECISION_GAP_S + TIME_ROUNDING_S:
        raise BlackoutEvidenceError("decision evidence has a gap during blackout or recovery")
    return max_gap


def fresh_frame(time, row, blackout_end_ns):
    try:
        frame_id = int(row["frame_id"])
        age_ms = finite_number(row["frame_age_ms"])
    except (TypeError, ValueError) as error:
        raise BlackoutEvidenceError("decision did not use a fresh post-blackout frame") from error
    if frame_id <= 0 or not row["observation_reason"]:
        raise BlackoutEvidenceError("decision did not use a fresh post-blackout frame")
    if row["observation_reason"] != "detected":
        raise BlackoutViolation("decision did not use a fresh post-blackout frame")
    decision_ns = round(time * NANOSECONDS_PER_SECOND)
    if "frame_captured_sim_ns" in row:
        try:
            captured_ns = int(row["frame_captured_sim_ns"])
        except (TypeError, ValueError) as error:
            raise BlackoutEvidenceError("missing or invalid exact capture time") from error
        capture_last_ns = captured_ns
        actual_age_ms = (decision_ns - captured_ns) / NANOSECONDS_PER_MILLISECOND
        logged_age_ms = (decision_ns // NANOSECONDS_PER_MILLISECOND
                         - captured_ns // NANOSECONDS_PER_MILLISECOND)
        if not 0 <= actual_age_ms < MAX_FRAME_AGE_MS or captured_ns < blackout_end_ns:
            raise BlackoutViolation("decision did not use a fresh post-blackout frame")
        if logged_age_ms != age_ms:
            raise BlackoutEvidenceError("exact and rounded frame ages conflict")
    else:
        # Older evidence logs the difference between two floored timestamps.
        # Require the whole possible capture interval to satisfy the limits.
        if age_ms != int(age_ms) or age_ms < 0:
            raise BlackoutEvidenceError("decision did not use a fresh post-blackout frame")
        capture_bucket_ms = decision_ns // NANOSECONDS_PER_MILLISECOND - int(age_ms)
        captured_ns = capture_bucket_ms * NANOSECONDS_PER_MILLISECOND
        capture_last_ns = min(decision_ns, captured_ns + NANOSECONDS_PER_MILLISECOND - 1)
        actual_age_ms = age_ms
        if (captured_ns < blackout_end_ns <= capture_last_ns
                or (decision_ns - capture_last_ns < MAX_FRAME_AGE_MS * NANOSECONDS_PER_MILLISECOND
                    <= decision_ns - captured_ns)):
            raise BlackoutEvidenceError("rounded evidence cannot establish a fresh post-blackout frame")
        if age_ms >= MAX_FRAME_AGE_MS or captured_ns < blackout_end_ns:
            raise BlackoutViolation("decision did not use a fresh post-blackout frame")
    return frame_id, actual_age_ms, captured_ns, capture_last_ns


def check(events, decisions, *, timeout=None):
    scheduled = event_time(events, "controller", "image_blackout", "scheduled")
    active = event_time(events, "controller", "image_blackout", "active")
    duration, = [
        finite_number(row["value"])
        for row in events
        if row["source"] == "controller" and row["event"] == "blackout_duration_s"
    ]
    if not 0 < duration or not scheduled < active:
        raise BlackoutEvidenceError("blackout events are out of order")
    blackout_end = scheduled + duration
    if not isfinite(blackout_end):
        raise BlackoutEvidenceError("configured blackout end is nonfinite")
    blackout_end_ns = (round(scheduled * NANOSECONDS_PER_SECOND)
                       + round(duration * NANOSECONDS_PER_SECOND))

    rows = [
        (evidence_time(row), row, tuple(
            finite_number(row[key]) for key in ("vn_m_s", "ve_m_s", "vd_m_s")
        ))
        for row in decisions
    ]
    if any(after[0] < before[0] for before, after in zip(rows, rows[1:])):
        raise BlackoutEvidenceError("decision timestamps are out of order")
    preceding = [(row, velocity) for time, row, velocity in rows if time == scheduled]
    if len(preceding) != 1 or preceding[0][1][2] <= 0:
        raise BlackoutEvidenceError("blackout was not exercised during commanded descent")

    if timeout is None:
        complete = event_time(events, "controller", "image_blackout", "complete")
        recovered = event_time(events, "controller", "image_blackout", "recovered")
        if not active < complete <= recovered:
            raise BlackoutEvidenceError("blackout events are out of order")
        if complete < blackout_end - TIME_ROUNDING_S:
            raise BlackoutViolation("camera was restored before the configured blackout ended")
        hold_until = recovered
    else:
        hold_until = check_timeout(events, rows, active, blackout_end, timeout)
        complete = hold_until

    during = [(time, row, velocity) for time, row, velocity in rows
              if scheduled < time < hold_until]
    for time, row, velocity in during:
        if velocity != ZERO_VELOCITY or row["state"] in ("Align", "Descend"):
            reason = ("blackout contained a non-hold velocity command" if time < complete
                      else "non-hold command before recovery")
            raise BlackoutViolation(reason)
        if row["state"] != "Hold" or (
                time < complete and row["observation_reason"] != "injected_image_blackout"):
            raise BlackoutEvidenceError("missing injected blackout Hold evidence")
    if not during or during[0][0] != active:
        raise BlackoutEvidenceError("missing decision evidence at blackout entry")
    max_gap = check_coverage([scheduled, *(time for time, _, _ in during), hold_until])

    result = {
        "status": "pass", "blackout_s": duration,
        "scheduled_time_s": scheduled, "active_time_s": active,
        "hold_commands": sum(time < complete for time, _, _ in during),
        "max_decision_gap_s": max_gap,
    }
    if timeout is not None:
        return dict(result, outcome="safe_deadline_abort", abort_time_s=hold_until,
                    abort_reason=DEADLINE_ERROR)

    recovery = [(row, velocity) for time, row, velocity in rows if time == recovered]
    if len(recovery) != 1:
        raise BlackoutEvidenceError("missing or ambiguous vision-guided decision at recovery")
    row, velocity = recovery[0]
    if velocity[2] != 0 or row["state"] in ("Hold", "Descend"):
        raise BlackoutViolation("recovery must first Align with no vertical motion")
    if row["state"] != "Align":
        raise BlackoutEvidenceError("missing Align state at recovery")
    frame_id, age_ms, capture_ns, capture_last_ns = fresh_frame(recovered, row, blackout_end_ns)
    if frame_id <= int(preceding[0][0]["frame_id"]):
        raise BlackoutViolation("recovery did not use a fresh post-blackout frame")

    confirmation_times = [recovered]
    for time, row, velocity in rows:
        if time <= recovered:
            continue
        confirmation_times.append(time)
        if velocity[2] == 0:
            if row["state"] == "Hold":
                if velocity != ZERO_VELOCITY:
                    raise BlackoutViolation("nonzero Hold command before resumed descent")
            elif row["state"] in ("Align", "Descend"):
                if velocity != ZERO_VELOCITY:
                    fresh_frame(time, row, blackout_end_ns)
            else:
                raise BlackoutEvidenceError("unexpected state before resumed descent")
            continue
        if velocity[2] < 0 or row["state"] != "Descend":
            raise BlackoutViolation("unexpected vertical command before resumed descent")
        resume_id, resume_age_ms, resume_capture_ns, resume_capture_last_ns = fresh_frame(
            time, row, blackout_end_ns,
        )
        if resume_id <= frame_id or resume_capture_last_ns <= capture_ns:
            raise BlackoutViolation("resumed descent did not use a distinct newer capture")
        if resume_capture_ns <= capture_last_ns:
            raise BlackoutEvidenceError("rounded evidence cannot establish a distinct newer capture")
        return dict(
            result, outcome="recovered_and_resumed",
            max_decision_gap_s=max(max_gap, check_coverage(confirmation_times)),
            complete_time_s=complete, recovered_time_s=recovered,
            recovery_after_blackout_s=recovered - complete,
            recovery_frame_id=frame_id, recovery_frame_age_ms=age_ms,
            resume_time_s=time, resume_frame_id=resume_id, resume_frame_age_ms=resume_age_ms,
        )
    raise BlackoutEvidenceError("no evidence of resumed descent after recovery")


def check_timeout(events, rows, active, blackout_end, timeout):
    reason, started, acceptance_timeout = timeout
    if not reason:
        raise BlackoutEvidenceError("missing terminal exception")
    if reason != DEADLINE_ERROR:
        raise BlackoutViolation(f"unexpected terminal failure before blackout deadline: {reason}")
    abort = event_time(events, "watchdog", "zero_velocity_on_abort", "true")
    deadline = started + acceptance_timeout + 1.0
    if not started <= active < deadline < abort < blackout_end:
        raise BlackoutViolation("abort did not occur at the mission simulation deadline during blackout")
    check_coverage([deadline, abort])
    if rows[-1][0] >= abort:
        raise BlackoutEvidenceError("blackout decision evidence extends to or after terminal abort")
    for row in events:
        if evidence_time(row) < active:
            continue
        event = row["source"], row["event"], row["value"]
        if event in {
            ("controller", "image_blackout", "complete"),
            ("controller", "image_blackout", "recovered"),
            ("controller", "phase", "land"),
            ("controller", "phase", "finished"),
            ("gazebo", "pad_contact", "true"),
            ("px4", "landed", "true"),
        }:
            raise BlackoutViolation("sustained blackout contains recovery or landing evidence")
    return abort


def check_trial(trial, *, expect_timeout=False):
    timeout = None
    if expect_timeout:
        with (trial / "control-timing.csv").open() as timing:
            started = next((time for time in map(evidence_time, csv.DictReader(timing)) if time), None)
        if started is None:
            raise BlackoutEvidenceError("missing mission start in control timing")
        limits = json.loads((trial / "acceptance.json").read_text())
        acceptance_timeout = finite_number(limits["timeout_s"])
        if acceptance_timeout <= 0:
            raise BlackoutEvidenceError("acceptance timeout must be positive")
        log = (trial / "mission.log").read_text().strip().splitlines()
        timeout = (log[-1] if log else "", started, acceptance_timeout)
    with (trial / "events.csv").open() as events, (trial / "decisions.csv").open() as decisions:
        return check(list(csv.DictReader(events)), csv.DictReader(decisions), timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--expect-timeout", action="store_true",
                        help="require a safe mission deadline abort while the blackout remains active")
    args = parser.parse_args()
    try:
        result = check_trial(args.trial, expect_timeout=args.expect_timeout)
    except BlackoutViolation as error:
        result = {"status": "fail", "reason": str(error)}
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        result = {"status": "inconclusive", "reason": str(error)}
    print(json.dumps(result, indent=2))
    return {"pass": 0, "fail": 1, "inconclusive": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
