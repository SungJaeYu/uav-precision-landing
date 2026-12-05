"""Run the paired 30-flight PX4/Gazebo detector baseline in fresh containers."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
POSITIONS = ((0, 0), (-0.30, 0.45), (0.65, -0.35))
DETECTORS = ("classical", "learned")
MODEL = "/project/vision/models/uav-corners-gazebo-like.onnx"
SCORE_EXIT = {"pass": 0, "fail": 1, "inconclusive": 2}


def plan():
    trials = []
    for position, spawn_xy in enumerate(POSITIONS, start=1):
        for repeat in range(1, 6):
            seed = 1000 + (position - 1) * 5 + repeat
            order = DETECTORS if seed % 2 else DETECTORS[::-1]
            for detector in order:
                trials.append({
                    "name": f"p{position}-r{repeat}-{detector}",
                    "position": position, "repeat": repeat, "detector": detector,
                    "spawn_xy_m": list(spawn_xy), "seed": seed,
                })
    return trials


def docker_inspect(kind, ref):
    output = subprocess.check_output(["docker", kind, "inspect", ref], text=True)
    return json.loads(output)[0]


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    paths = subprocess.check_output([
        "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
        "--", "include", "src", "sim/pad", "tools/evaluate_landing.py",
        "tools/flight", "tools/sitl", "vision",
    ], cwd=ROOT).decode().split("\0")
    return {path: file_hash(ROOT / path) for path in sorted(set(paths) - {""})
            if (ROOT / path).is_file()}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_text(path):
    return path.read_text().strip() if path.is_file() else None


def run_trial(output, image, network, trial):
    destination = output / trial["name"]
    if destination.exists():
        result = json.loads((destination / "result.json").read_text())
        if result["trial"] != trial:
            raise ValueError(f"Existing trial does not match plan: {destination}")
        return result

    staging = Path(tempfile.mkdtemp(prefix=f".partial-{trial['name']}-", dir=output))
    x, y = trial["spawn_xy_m"]
    command = [
        "docker", "run", "--rm", "--init", "--pull=never", "--platform=linux/arm64",
        "--network", network,
        "--mount", f"type=bind,src={ROOT},dst=/project,readonly",
        "--mount", f"type=bind,src={staging},dst=/evidence",
        "--env", f"SITL_SPAWN_EAST_M={x}", "--env", f"SITL_SPAWN_NORTH_M={y}",
        "--env", f"SITL_GAZEBO_SEED={trial['seed']}",
        image, "trial", "--detector", trial["detector"],
    ]
    if trial["detector"] == "learned":
        command += ["--model", MODEL]
    wrapper_log = staging / "wrapper.log"
    with wrapper_log.open("wb") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)

    evidence = staging / "trial"
    evidence.mkdir(exist_ok=True)
    wrapper_log.rename(evidence / wrapper_log.name)
    phase = read_text(evidence / "trial-phase")
    applied_seed = read_text(evidence / "gazebo-seed")
    score = None
    reasons = []
    try:
        score = json.loads((evidence / "evaluation.json").read_text())
        reasons = score["reasons"]
        outcome = score["status"]
        if process.returncode != SCORE_EXIT[outcome] or phase != "evaluation":
            raise ValueError("Wrapper exit or phase does not match evaluation")
        if applied_seed != str(trial["seed"]):
            raise ValueError("Gazebo seed receipt is missing or does not match")
    except (OSError, ValueError, KeyError, TypeError) as error:
        outcome = "wrapper_error"
        reasons = [f"Trial exited {process.returncode} in {phase or 'container startup'}: {error}",
                   *reasons]
    result = {
        "trial": trial, "outcome": outcome, "exit_code": process.returncode, "phase": phase,
        "gazebo_seed_configured": applied_seed == str(trial["seed"]),
        "reasons": reasons, "metrics": score.get("metrics", {}) if isinstance(score, dict) else {},
    }
    write_json(evidence / "result.json", result)
    evidence.rename(destination)
    staging.rmdir()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--image", default="uav-landing-sitl:verified")
    parser.add_argument("--network", default="uav-landing-sitl")
    args = parser.parse_args()
    output = args.output.resolve()
    if "," in str(output) or "," in str(ROOT):
        parser.error("Docker mount paths must not contain commas")

    try:
        image = docker_inspect("image", args.image)
        if (image["Os"], image["Architecture"]) != ("linux", "arm64"):
            raise ValueError("Expected a local Linux ARM64 image")
        network = docker_inspect("network", args.network)
        if not network["Internal"]:
            raise ValueError("Expected an internal Docker network")
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = {
                "image_id": image["Id"], "network_id": network["Id"],
                "inputs_sha256": inputs(), "trials": plan(),
            }
            manifest_path = output / "matrix.json"
            if manifest_path.exists():
                if json.loads(manifest_path.read_text()) != manifest:
                    raise ValueError("Existing matrix inputs differ. Choose a new output directory.")
            else:
                write_json(manifest_path, manifest)
            results = []
            for trial in manifest["trials"]:
                result = run_trial(output, image["Id"], network["Id"], trial)
                results.append(result)
                counts = {
                    detector: dict(Counter(row["outcome"] for row in results
                                           if row["trial"]["detector"] == detector))
                    for detector in DETECTORS
                }
                write_json(output / "summary.json", {
                    "planned": len(manifest["trials"]), "completed": len(results),
                    "counts_by_detector": counts, "results": results,
                })
                print(f"{trial['name']} {result['outcome']}: {', '.join(result['reasons'])}", flush=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"Matrix stopped: {error}\n")
    return int(any(result["outcome"] != "pass" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
