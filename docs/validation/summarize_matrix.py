"""Summarize the completed 30-trial SITL matrix from saved evidence."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re


DETECTORS = ("classical", "learned")


def load(path):
    return json.loads(path.read_text())


def event_values(directory):
    events = directory / "events.csv"
    values = {}
    if events.is_file():
        with events.open(newline="") as file:
            for row in csv.DictReader(file):
                values.setdefault((row["source"], row["event"]), []).append(row["value"])
    return values


def failure_evidence(directory, reasons):
    events = event_values(directory)
    log = directory / "mission.log"
    terminal = None
    if log.is_file():
        for line in log.read_text(errors="replace").splitlines():
            if re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception): ", line):
                terminal = line

    labels = []
    phases = events.get(("controller", "phase"), [])
    armed = events.get(("px4", "armed"), [])
    if armed and "true" not in armed:
        labels.append("never_observed_armed")
    if any("deadline" in text for text in [*reasons, terminal or ""]):
        labels.append("deadline")
    guidance = events.get(("controller", "vision_guidance"), [])
    if phases and phases[-1] == "guidance":
        if guidance and "true" not in guidance:
            labels.append("no_usable_vision_guidance")
        elif guidance and guidance[-1] == "false":
            labels.append("vision_guidance_inactive_at_end")
    if (events.get(("watchdog", "velocity_intent_expired"))
            or "velocity intent expired" in (terminal or "")):
        labels.append("velocity_intent_expired")
    if "vehicle footprint extends beyond pad" in reasons:
        labels.append("footprint_out_of_bounds")
    if "touchdown sink rate exceeds limit" in reasons:
        labels.append("excessive_sink_rate")
    return {"labels": labels, "terminal_exception": terminal,
            "last_mission_phase": phases[-1] if phases else None,
            "watchdog_guidance_abort": events.get(("watchdog", "guidance_abort"), [])}


def trial_summary(root, entry):
    trial = entry["trial"]
    directory = root / trial["name"]
    evaluation = directory / "evaluation.json"
    try:
        score = load(evaluation) if evaluation.is_file() else {}
    except (ValueError, OSError):
        score = {}
    metrics = score.get("metrics", {})
    reason_list = list(dict.fromkeys(entry["reasons"] + score.get("reasons", [])))
    passed = (entry["outcome"] == "pass" and entry["exit_code"] == 0
              and entry["phase"] == "evaluation" and score.get("status") == "pass")
    outcome = "pass" if passed else entry["outcome"]
    if outcome == "pass" and not passed:
        outcome = "unverified_pass"
    error = metrics.get("center_error_m")
    if (metrics.get("contact_method") != "gazebo_contact"
            or not isinstance(error, (int, float)) or not math.isfinite(error) or error < 0):
        error = None
    return {
        **trial, "passed": passed, "outcome": outcome,
        "exit_code": entry["exit_code"], "wrapper_phase": entry["phase"],
        "evaluator_status": score.get("status"), "center_error_m": error,
        "reasons": reason_list,
        "failure_evidence": None if passed else failure_evidence(directory, reason_list),
    }


def stats(rows):
    observed = [row["center_error_m"] for row in rows if row["center_error_m"] is not None]
    return {
        "attempted": len(rows), "pass": sum(row["passed"] for row in rows),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "observed_contacts": len(observed), "missing_contact_error": len(rows) - len(observed),
        "max_error_m": max(observed, default=None),
        "failure_labels": dict(Counter(label for row in rows if row["failure_evidence"]
                                       for label in row["failure_evidence"]["labels"])),
    }


def summarize(root):
    plan = load(root / "matrix.json")["trials"]
    results = load(root / "summary.json")["results"]
    expected = {(position, repeat, detector) for position in range(1, 4)
                for repeat in range(1, 6) for detector in DETECTORS}
    cells = {(trial["position"], trial["repeat"], trial["detector"]) for trial in plan}
    if (len(plan) != 30 or cells != expected or len({trial["name"] for trial in plan}) != 30
            or [result["trial"] for result in results] != plan):
        raise ValueError("Expected all 30 completed trials of the fixed baseline in plan order")

    rows = [trial_summary(root, entry) for entry in results]
    outcomes = {(row["position"], row["repeat"], row["detector"]): row["passed"] for row in rows}
    pair_labels = {(True, True): "pass_pass", (True, False): "classical_only",
                   (False, True): "learned_only", (False, False): "neither_passed"}
    pairs = dict.fromkeys(pair_labels.values(), 0)
    for position in range(1, 4):
        for repeat in range(1, 6):
            key = (outcomes[position, repeat, "classical"], outcomes[position, repeat, "learned"])
            pairs[pair_labels[key]] += 1
    pairs["discordant"] = pairs["classical_only"] + pairs["learned_only"]
    worst = max((row for row in rows if row["center_error_m"] is not None),
                key=lambda row: row["center_error_m"], default=None)
    return {
        "overall": stats(rows),
        "by_detector": {detector: stats([row for row in rows if row["detector"] == detector])
                        for detector in DETECTORS},
        "by_position": [
            {"position": position,
             "spawn_xy_m": next(row["spawn_xy_m"] for row in rows if row["position"] == position),
             "detectors": {detector: stats([row for row in rows if row["position"] == position
                                           and row["detector"] == detector])
                           for detector in DETECTORS}}
            for position in range(1, 4)
        ],
        "pairs": pairs,
        "max_error": ({"trial": worst["name"], "center_error_m": worst["center_error_m"]}
                      if worst else None),
        "scope": "15 paired launches across 3 fixed positions. Descriptive SITL results only.",
        "trials": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    args = parser.parse_args()
    try:
        report = summarize(args.matrix)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Cannot summarize matrix: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
