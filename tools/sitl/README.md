# PX4 + Gazebo landing trial

Run these commands from the repository root on a Docker host with Linux
ARM64 support. The build uses the pinned PX4 1.18.0 Gazebo Harmonic runtime.

```sh
docker build --platform linux/arm64 -t uav-landing-sitl -f tools/sitl/Dockerfile tools/sitl
mkdir -p build/sitl-evidence
docker network create --internal uav-landing-sitl
docker run --rm --init --platform linux/arm64 --network uav-landing-sitl \
  --mount "type=bind,src=$PWD,dst=/project,readonly" \
  --mount "type=bind,src=$PWD/build/sitl-evidence,dst=/evidence" \
  uav-landing-sitl trial-01
```

Create the internal network once. Choose a new trial name and container on each
run. Each container starts a fresh PX4 working directory and Gazebo partition.
The project mount supplies the marker, scene, mission code, and acceptance
limits. The simulator and companion communicate within the container, with
MAVLink on the container's loopback and no published ports.

The mission checks that capture timestamps strictly increase within each
camera epoch before running detection. An accepted frame advances this check
even when detection fails. Descent starts or resumes after two distinct,
consecutive aligned frames. A cached authorized frame keeps its original
deadline. The standalone `landing_decision` command accepts one observation per
line and leaves camera history to its caller.

Append `--blackout-s 1` after the trial name to suppress camera frames for one
simulated second when the controller first permits descent. For paired
classical and learned trials, run separate containers with the same blackout
setting. Select `--detector classical` for one trial and
`--detector learned --model /project/vision/models/uav-corners-gazebo-like.onnx`
for the other. The packaged model was trained on independent synthetic scenes
that reproduce the platform geometry and camera orientation. Its JSON manifest
must stay beside the ONNX file. The benchmark gives the training and export
commands. [Perception benchmark](../benchmark/README.md)

Run `python3 tools/flight/check_blackout.py build/sitl-evidence/TRIAL_NAME` to
verify the camera outage independently from touchdown. It checks the published
movement commands and the capture time of the first frame used after recovery.

Use separate trials with `--inject-fault stalled_guidance`, `--inject-fault
stalled_bridge`, `--inject-fault exited_bridge`, or `--inject-fault
px4_mode_loss` to exercise aborted guidance. Inspect `events.csv` for the
injection and the watchdog response, and `mission.log` for the terminal
reason. An intentional abort exits nonzero.

For frame-boundary tests, run `--inject-fault aged_image` or
`--inject-fault previous_image_epoch` in a separate trial. These replay a frame
with an expired timestamp or previous logical worker epoch and then release
fresh images. Compare `image_rejected` and `fresh_image_reacquired` events
against the zero commands in `decisions.csv`.

Use `--inject-fault restarted_worker` to exercise an actual child-process
restart. This trial starts perception in a separate process, sends a zero
setpoint on restart, and resumes guidance only after accepting a new-epoch
frame. `events.csv` records the old and new PIDs and the reacquired frame.

With `--inject-fault setpoint_stream_loss`, the companion stops setpoint
transmission and keeps collecting PX4 telemetry and Gazebo truth. This records
PX4's own mode change and either disarmed touchdown or five simulated seconds
after mode change. It is a response test, so the nominal landing evaluator may
report failure or insufficient landing evidence. `safety.csv` records watchdog
zero-velocity sends with their monotonic send time and the simulation time at
which the mission collected the record.

The trial directory contains the generated world, a copy of the acceptance
limits, simulator and mission logs, CSV evidence, and `evaluation.json`. The
trial scores touchdown using stamped Gazebo pad contact and PX4 landed
telemetry. The evaluator returns 0 for pass, 1 for fail, and 2 for inconclusive.
Startup or mission errors return a nonzero status and retain the available
evidence.

To independently score a completed run on the host, set `trial` to its
directory and use the saved limits and contact stamps.

```sh
trial=build/sitl-evidence/trial-01
python3 tools/evaluate_landing.py --truth "$trial/truth.csv" \
  --events "$trial/events.csv" --contacts "$trial/contacts.csv" \
  --capture "$trial/capture.json" \
  --config "$trial/acceptance.json"
```

`control-timing.csv` records wall-clock loop periods and stage times alongside
simulation timestamps. `capture.json` records capture integrity and dropped
optional camera samples. Missing or incomplete integrity evidence prevents
the trial wrapper from reporting a pass.

To render the saved camera frames and flight telemetry, install ImageMagick
and ffmpeg on the host.

```sh
python3 tools/flight/report.py --mission "$trial" \
  --config "$trial/acceptance.json" --evaluation "$trial/evaluation.json" \
  --out "$trial/replay"
```
