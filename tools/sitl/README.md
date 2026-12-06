# Marker-based landing baseline in PX4 and Gazebo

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

### Select a pad moving at constant speed

Run from the repository root after building the image and creating the network
above. This example uses the classical detector, clear light, the field surface
and a straight eastward slide at 0.02 m/s from the start of simulation. Use a
fresh trial name each time. Set the image tag to your local build.

```sh
docker run --rm --init --platform linux/arm64 --network uav-landing-sitl \
  -e SITL_PAD_SPEED_M_S=0.02 -e SITL_GAZEBO_SEED=42 -e SITL_GROUND_SURFACE=field \
  -e LP_NUM_THREADS=2 -e SITL_MISSION_WALL_TIMEOUT_S=900 \
  --mount "type=bind,src=$PWD,dst=/project,readonly" \
  --mount "type=bind,src=$PWD/build/sitl-evidence,dst=/evidence" \
  uav-landing-sitl moving-east-01 --detector classical --camera-recording dense \
  --select-pad-pixel 229 75
```

`--select-pad-pixel U V` supplies one scripted click in the 640 × 480 detector
image, measured right and down from its top left. The mission checks that click
on the first fresh airborne guidance frame containing the designated marker.
A miss holds the vehicle even if the pad later passes under that pixel. A hit
binds the decoded marker ID for the rest of visual guidance. This scene contains
one pad, marked with ID 7. PX4 handles the final descent after the visual
handoff. Camera pose at selection can vary between runs. Inspect the deciding
frame in `camera/first-valid.png` and its pixel, corners, timestamp and outcome
in the `pad_selection` event in `events.csv`.

The contact sensor identifies the vehicle and the pad surface. `pad_truth.csv`
records the pad's measured world position for independent scoring. The scorer
checks each measured displacement before impact against the configured eastward
velocity (10% tolerance). A moving trial needs a verified single marker
selection as well as a passing physical landing. A confirmed touchdown with no
selection evidence is reported as inconclusive for the full trial. The scorer
uses the pad center at the contact timestamp and reports the precontact
horizontal and vertical speeds relative to the pad. The horizontal speed is
reported for inspection. Footprint, vertical speed, PX4 landing confirmation
and the 75 s simulation deadline use the existing landing criteria. Omit
`SITL_PAD_SPEED_M_S` or set it to zero to generate the stationary scene.

### Select a pad that accelerates and decelerates at fixed positions

Run from the repository root with the SITL image and network set up as above.
Use a fresh trial name and the tag of your local image build.

```sh
docker run --rm --init --platform linux/arm64 --network uav-landing-sitl \
  -e SITL_PAD_PROFILE=distance-ramps -e SITL_PAD_SPEED_M_S=0.02 \
  -e SITL_GAZEBO_SEED=42 -e SITL_GROUND_SURFACE=field \
  -e LP_NUM_THREADS=2 -e SITL_MISSION_WALL_TIMEOUT_S=900 \
  --mount "type=bind,src=$PWD,dst=/project,readonly" \
  --mount "type=bind,src=$PWD/build/sitl-evidence,dst=/evidence" \
  uav-landing-sitl moving-distance-ramps-01 --detector classical --camera-recording dense \
  --select-pad-pixel 250 98
```

The scripted click can miss if the first airborne detection frame differs
between runs. Check `camera/first-valid.png` and the `pad_selection` event.
The following values define this simulation trial. Distances are eastward
from the pad's initial center at world x = 0.48 m.

| Eastward travel | Pad speed |
| --- | --- |
| 0 to 0.320 m | 0.020 m/s |
| 0.320 to 0.375 m | 0.020 to 0.035 m/s at +0.0075 m/s² |
| 0.375 to 0.450 m | 0.035 m/s |
| 0.450 to 0.500 m | 0.035 to 0.015 m/s at −0.010 m/s² |
| From 0.500 m onward | 0.015 m/s |

A Gazebo-side process uses the pad's measured eastward position to update the
slide velocity. The flight controller receives the same camera observations and
PX4 telemetry as in the constant-speed trial. The logged click must select
marker 7 and drive visual guidance before the first ramp. The scorer requires
airborne pad poses spanning both ramps before contact and checks each
precontact displacement against the profile (10% tolerance). Both ramps must
complete before the landing handoff. Visual guidance must stay active through
both ramp windows. `evaluation.json` records the four measured crossing times and guidance
duration in each ramp. The same contact and landing limits apply. Replay the
score using the saved evidence and profile name.

```sh
trial=build/sitl-evidence/moving-distance-ramps-01
python3 tools/evaluate_landing.py --truth "$trial/truth.csv" --events "$trial/events.csv" \
  --contacts "$trial/contacts.csv" --config "$trial/acceptance.json" \
  --capture "$trial/capture.json" --pad-truth "$trial/pad_truth.csv" \
  --pad-speed-m-s 0.02 --pad-profile "$(cat "$trial/pad-profile")"
```

### Camera observations and fault injection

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

For an airborne blackout trial, add `-e SITL_CAPTURE_BLACKOUT=1` to the
`docker run` options. The Linux container needs its default packet-capture
capability (`CAP_NET_RAW`). The trial saves outbound MAVLink datagrams and the
PX4 ULog alongside the regular evidence. Run the transport checker on the host
with `pyulog` installed.

```sh
python3 tools/sitl/check_blackout_transport.py build/sitl-evidence/TRIAL_NAME
```

For a sustained outage that exceeds the mission deadline, use
`--blackout-s 90` on the mission and `--expect-timeout` on the checker. It
checks the interval through the mission deadline, 76 simulated seconds from
the first nonzero simulation time with the default limits, including the final
outbound zero. The three reported evidence streams are outbound MAVLink
commands, PX4 trajectory and mode samples, and Gazebo clearance and contact
evidence. This checker returns 0 for pass, 1 for an observed violation, and
2 for incomplete or ambiguous evidence. Score touchdown separately.

On an eight-vCPU Linux guest with container CPU IDs 0 through 7 available,
the following settings reproduced the three-second recovery and the sustained
outage through the mission deadline. Use a fresh trial name for each run.

```sh
docker run --rm --init --platform linux/arm64 --network uav-landing-sitl \
  -e LP_NUM_THREADS=2 -e SITL_GAZEBO_SEED=42 -e SITL_CAPTURE_BLACKOUT=1 \
  -e SITL_GAZEBO_CPUS=0-3 -e SITL_COMPANION_CPUS=4-5 -e SITL_PX4_CPUS=6-7 \
  --mount "type=bind,src=$PWD,dst=/project,readonly" \
  --mount "type=bind,src=$PWD/build/sitl-evidence,dst=/evidence" \
  uav-landing-sitl blackout-3s-affinity --blackout-s 3
```

For the sustained trial, use `blackout-90s-affinity --blackout-s 90` and
check its evidence with `--expect-timeout`. `LP_NUM_THREADS=2` limits the
software renderer's worker threads. The three CPU lists constrain Gazebo, the
companion and its perception worker, and PX4 to subsets of the guest CPUs.
Each CPU list accepts comma-separated CPU IDs and inclusive ranges and requires
`taskset` in the container. An omitted or empty list leaves that process with
its inherited CPU affinity. Treat these results as evidence for this CPU
allocation and renderer setting.

Use separate trials with `--inject-fault stalled_guidance`, `--inject-fault
stalled_bridge`, `--inject-fault exited_bridge`, or `--inject-fault
px4_mode_loss` to exercise aborted guidance. Inspect `events.csv` for the
injection and the watchdog response, and `mission.log` for the terminal
reason. An intentional abort exits nonzero.

In `events.csv`, the PX4 `rx_resync` event records the first discarded
receive batch and the reason (`cpu_limit`, `message_limit`, or
`parser_pending`), followed by where unread data was observed (`socket` or
`parser`). The first completely drained batch is also discarded. Its event
lists the messages still needed from later batches. This list shrinks as
messages are accepted and ends with `restored` once heartbeat, local
position, and attitude have all been accepted. A new incomplete batch
restarts recovery and requires all three messages again. Flight commands
still require the mission's separate freshness and authority checks.
If clean polls recover position and attitude and provide a fresh landed
state while heartbeat is still missing, the companion gets one opportunity
to send MAVLink `REQUEST_MESSAGE` for `HEARTBEAT`. A one-second cooldown
applies across recovery episodes. Look for `rx_resync_heartbeat_requested`
in `events.csv`. If the request is skipped, unsupported, or unanswered,
recovery continues with the regular heartbeat stream and the existing hold
and abort checks.
A command acknowledgement cannot satisfy the heartbeat requirement.

### Functional tests on a shared VM

With Python 3.10 or newer available to CMake, build and run the lockstep test
from the repository root. The test supplies its own clock.

```sh
cmake -S . -B build/host -DBUILD_TESTING=ON
cmake --build build/host
ctest --test-dir build/host -R landing_lockstep --no-tests=error --output-on-failure
```

The test steps camera time and monotonic time separately. It runs the mission
loop, C++ decision executable, velocity watchdog and `Vehicle.setpoint` with
scripted detections and telemetry. It records the arguments passed to a mock
MAVLink sender, including the first zero after a stall. The Docker trial can
measure the next two boundaries using the outbound datagrams and PX4 ULog.

For routine Docker trials the execution watchdog allows 5 seconds between
publications and the decision bridge allows a 1-second wait for a reply.
Camera observations still expire at 200 ms. The trial records both configured
execution budgets in `events.csv`. Append both `--execution-lease-s 0.20` and
`--decision-timeout-s 0.10` to reproduce the earlier budgets. Direct invocation
of `mission.py` keeps those earlier defaults.

If the entire companion stops responding, its in-process watchdog stops too.
PX4 handles loss of the Offboard setpoint stream. A separate Linux process
limits the mission to 300 seconds of guest wall time and allows another five
seconds for termination. Set `SITL_MISSION_WALL_TIMEOUT_S` on the container
to override the outer limit. The wrapper records `mission_timeout` and exits
with 124 or 137 on timeout or forced kill. A forced kill can have other causes.
Inspect the packet capture and PX4 log for the flight outcome. The simulator
deadline for scoring a landing is independent of this process supervision.
Real hardware requires its own end-to-end latency measurements.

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

After a confirmed PX4 LAND handoff and a fresh on-ground report within the
original mission window, the companion can spend up to five extra simulation
seconds waiting for a fresh disarmed heartbeat. During this confirmation it
sends no movement or mode-change requests. The touchdown evaluator still
scores physical contact against the original 75-second limit.

`control-timing.csv` records wall-clock loop periods and stage times alongside
simulation timestamps. `capture.json` records capture integrity and dropped
optional camera samples. Missing or incomplete integrity evidence prevents
the trial wrapper from reporting a pass.

## 야외 시험장 미리보기와 12 m 착륙 시험

저장소 루트에서 Linux ARM64 컨테이너를 지원하는 Docker로 실행합니다. 먼저 PX4·Gazebo 이미지를 빌드합니다.

```sh
docker build --platform linux/arm64 -t uav-landing-sitl -f tools/sitl/Dockerfile tools/sitl
```

### Gazebo GUI에서 시험장 보기

```sh
docker build --platform linux/arm64 -t uav-landing-sitl-gui -f tools/sitl/Dockerfile.gui tools/sitl
docker run --rm --init --platform linux/arm64 -p 127.0.0.1:6080:6080 \
  --mount "type=bind,src=$PWD,dst=/project,readonly" \
  uav-landing-sitl-gui
```

브라우저에서 [Gazebo GUI 열기](http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale)를 누르면
이륙 위치의 x500과 착륙 패드를 함께 담은 사선 시점으로 시험장을 볼 수 있습니다.
미리보기는 정지 상태에서 시작합니다. 종료하려면 실행한 터미널에서 `Ctrl+C`를 누릅니다.

### 같은 시험장에서 12 m 착륙 시험

이륙 지점과 착륙 패드 중심 사이의 수평 거리는 12 m입니다. 기체는 7.5 m까지 상승한 후
접근 지점으로 이동합니다. 이후 ArUco 기반으로 착륙을 유도하고, 첫 하강 허용 시점에
3초간 카메라 입력을 차단합니다. 각 실행은 새 시험 이름을 사용합니다.

```sh
mkdir -p build/sitl-evidence
docker network inspect uav-landing-sitl >/dev/null 2>&1 || docker network create --internal uav-landing-sitl
trial="test-yard-12m-$(date +%Y%m%d-%H%M%S)"
docker run --rm --init --platform linux/arm64 --network uav-landing-sitl \
  -e SITL_SITE_LAYOUT=test-yard -e SITL_GROUND_SURFACE=field -e SITL_LIGHTING=clear \
  -e SITL_SPAWN_EAST_M=-8.005281374 -e SITL_SPAWN_NORTH_M=-8.165281374 \
  -e SITL_GAZEBO_SEED=42 -e SITL_CAPTURE_BLACKOUT=1 \
  --mount "type=bind,src=$PWD,dst=/project,readonly" \
  --mount "type=bind,src=$PWD/build/sitl-evidence,dst=/evidence" \
  uav-landing-sitl "$trial" --takeoff-height-m 7.5 \
  --approach-offset-ne-m 8.485281374 6.085281374 \
  --detector classical --camera-weather clear --camera-recording dense --blackout-s 3
```

`build/sitl-evidence/$trial/`에 생성된 월드, 카메라 기록, 비행 로그, 착륙 판정(`evaluation.json`)을
저장합니다. 카메라 차단 검증과 재생 명령은 이 문서의 해당 항목을 사용합니다.

### Ground surface comparison

Set `-e SITL_GROUND_SURFACE=concrete` on the Docker run to render a textured
ground around the landing pad. The default is `plain`. The concrete option
uses a bundled, procedurally generated grayscale tile that repeats every
2 metres across the 20 m ground visual. Both options use the same collision
plane, pad, lighting and camera. The generated `landing_flight.sdf` in the
trial directory records the chosen visual and its asset references. To regenerate
the bundled tile on a host with Pillow, run
`python3 sim/pad/concrete_ground/generate_texture.py` from the repository root.

For a paired flight, use the same `SITL_GAZEBO_SEED`, spawn position and
detector, and pass `--camera-recording dense --blackout-s 3` to both trials.
Compare images with similar camera height and pad position, then run the
blackout transport checker and touchdown evaluator on each trial.

Set `SITL_GROUND_SURFACE=grass` to use the bundled procedural grass tile.
Set `SITL_GROUND_SURFACE=field` to use a photographed aerial grass-and-rock
surface with 2K diffuse and normal maps at the source scale of 15 m per
tile. Both options use the same ground collision and landing pad.
[Field asset source and license](../../sim/pad/field_ground/README.md).

Use `SITL_LIGHTING=overcast` to raise the ambient contribution, reduce direct
sunlight and disable sun shadows in the rendered camera view. Lighting
defaults to `clear` and can be selected independently of the surface.

### Weather in the simulator

Choose the ground, lighting, surface moisture and wind separately using Docker
environment variables. Camera degradation is a mission option after the trial
name. All defaults keep the original clear camera, dry materials and calm air.

| Input | Setting | Effect |
| --- | --- | --- |
| Camera | `--camera-weather rain` | Falling particles projected through the mounted camera, plus five fixed droplets on a simulated wet lens |
| Camera | `--camera-weather snow` | Falling, drifting flakes projected into the downward camera at capture time |
| Camera | `--camera-vibration micro` | Small periodic image displacement and roll averaged over a simulated exposure |
| Camera | `--camera-weather fog` | A light veil reduces contrast, with spatially varying transmission |
| Camera | `--camera-weather lowlight` | Reduced exposure and capture-time-dependent sensor noise |
| Surfaces | `SITL_SURFACE_MOISTURE=wet` | Darker diffuse materials and lower roughness on the ground, platform and printed marker |
| Pad top | `SITL_PAD_COVER=none\|wet\|snow-light\|snow\|snow-full\|leaves` | Dry baseline, patchy wet surface, light or extensive snow drifts, fully obscured marker, or fallen leaves |
| Wind | `SITL_WIND_EAST_M_S`, `SITL_WIND_NORTH_M_S`, `SITL_WIND_UP_M_S` | Constant wind velocity components in the Gazebo world frame |

For a rainy camera on wet grass, add `-e SITL_GROUND_SURFACE=grass`,
`-e SITL_LIGHTING=overcast` and `-e SITL_SURFACE_MOISTURE=wet` before
the image name. Add `--camera-weather rain --camera-recording dense` after
the trial name. Rain version 2 projects seeded particles falling 5–9 m/s
in Gazebo world coordinates, with horizontal wind, using the camera intrinsics
and mounted pose near capture time. In a level hover without wind, a drop
below the camera moves away from it and its projection approaches the image
center. Pitch, roll and horizontal wind change the image direction. The lens
droplets stay fixed in image coordinates. If no model pose is available
within 50 ms of capture, the rain image shows only those lens droplets.
The projection holds the camera pose fixed during each 12 ms exposure.
Version 1 trials used diagonal streaks moving down the image.

For falling snow over a lightly covered pad in a winter field, pass
`-e SITL_GROUND_SURFACE=field-snow -e SITL_PAD_COVER=snow-light`
before the Docker image and `--camera-weather snow --camera-vibration micro`
after the trial name. Flakes follow a seeded world-space pattern with downward fall speeds,
horizontal wind and lateral flutter. When a capture has no timely camera pose,
the renderer omits its airborne flakes and counts the frame in
`camera-weather.json`. Pad cover stays fixed to the 1.1 m platform in Gazebo,
including when airborne precipitation is off. Full snow hides the marker
throughout the trial. The collision surface and contact sensor retain their
original geometry. Deposition over time, wet friction and loose debris
dynamics are outside this model.

The fixed camera follows the vehicle's pitch and roll. The optional
`micro` profile adds a continuous sensor disturbance, including while parked.
At 640 px width the horizontal and vertical amplitudes are 1.8 and 1.2 px,
with 0.12° of roll. Three samples across 8 ms approximate exposure blur.
These are illustrative stress settings. The physical camera's mount response,
rotor speed and shutter readout require measurements for calibration.

Fog and low light are image-space approximations. Saved non-clear or vibration-affected images use
lossless PNG and carry the same pixels passed to the perception worker.
`camera-weather.json` records the profile, version and rain rendering settings.
The wet setting changes optical materials only. Field rainfall rate,
visibility, lux, wet friction and water accumulation require separate models
or measurements.

Positive east wind flows **toward the east**. A negative up component
represents a downdraft. Nonzero wind enables Gazebo WindEffects on the
merged vehicle. The test coefficient is 0.2 per second for a linear force
proportional to link mass and wind-relative velocity. Flight performance and
signed free-body motion are distinct measurements. The coefficient is
uncalibrated for the physical aircraft. [Gazebo WindEffects source](https://github.com/gazebosim/gz-sim/blob/gz-sim8_8.15.0/src/systems/wind_effects/WindEffects.cc)

The classical observer uses OpenCV ArUco to decode the designated marker.
The learned observer runs the bundled ONNX corner and presence network via
OpenCV DNN. Both turn accepted corners into a relative position with the
same calibrated pose estimator. Freshness, alignment and landing control
are checked downstream.

### Distant takeoff and visual handoff

`SITL_SPAWN_EAST_M` and `SITL_SPAWN_NORTH_M` place the vehicle in the
Gazebo world. The default launch is 0.58 m horizontally from the pad. The
mission first climbs vertically by `--takeoff-height-m` (default 2.8 m).
An optional `--approach-offset-ne-m NORTH EAST` then moves to one supplied
local waypoint at the takeoff altitude. The two waypoint numbers are in
north/east order relative to the launch point. By default both are zero and
the mission goes directly from takeoff to visual guidance.

For a static launch, the mission streams the takeoff position during its
existing warmup and may request OFFBOARD once warmup ends. Before requesting
ARM, it requires 1 s of fresh, distinct PX4 position samples while PX4 reports
ON_GROUND. The reported and position-derived horizontal speed and vertical
speed magnitude must each stay below 0.15 m/s. The mission collects these samples
during warmup and will not request ARM again once it has observed fresh airborne
telemetry.

Before starting the transfer or visual guidance, the mission holds the takeoff
position until fresh airborne and OFFBOARD telemetry qualify, altitude is
within 0.12 m of the target, and PX4 reports a vertical speed below 0.15 m/s
in magnitude. These conditions must hold across 500 ms of PX4 uptime using
distinct position samples observed by the mission loop. Gaps over 150 ms in
PX4 uptime restart the dwell. The altitude change between adjacent samples
must also imply a vertical speed below 0.15 m/s in magnitude. Repeated samples
do not advance the dwell, and out-of-order samples restart it. The mission
checks receive freshness against its existing host-clock telemetry leases.

For the 12 m example, add these options **before** the Docker image name:

```sh
-e SITL_SPAWN_EAST_M=-8.005281374 -e SITL_SPAWN_NORTH_M=-8.165281374 \
-e SITL_GROUND_SURFACE=grass -e SITL_LIGHTING=overcast
```

Append the mission options **after** the trial name:

```sh
--takeoff-height-m 7.5 --approach-offset-ne-m 8.485281374 6.085281374 \
--detector classical --camera-recording dense --blackout-s 3
```

The waypoint leaves a nominal 2.40 m horizontal offset from the pad at visual
handoff. Moving through the waypoint leg uses PX4 local position. At stable
arrival the mission checks current flight status and records the guidance entry
position in `events.csv`. Visual guidance requires a capture newer than arrival.
Use Gazebo `truth.csv` to measure actual launch, handoff and contact positions.
For an out-of-view trial use the same launch coordinates with default altitude
and zero waypoint offset, and omit the blackout injection. Enable packet capture
with `-e SITL_CAPTURE_BLACKOUT=1` to inspect the neutral velocity packets.
Record the terminal reason separately from touchdown.

### Fixed-camera approach from the side, front and rear

The camera points along body down and is rigidly mounted 0.13 m below the
body origin, with no gimbal. Visual guidance uses the newest available MAVLink
roll, pitch and yaw. At the start of the guidance tick the age of the
conservative telemetry polling timestamp must be below 200 ms. It uses this attitude to rotate the recovered pad
offset into NED, with no interpolation to the image capture timestamp.

After building the image and creating the network and evidence directory above,
run the left takeoff example on the eight-vCPU guest described above. For the
other cases, change both spawn coordinates and use a fresh trial name. The pad
center is at east 0.48 m, north 0.32 m.

| Case | East (m) | North (m) |
| --- | ---: | ---: |
| Left | 0.48 | -3.68 |
| Right | 0.48 | 4.32 |
| Diagonal | -2.348427125 | -2.508427125 |
| Forward | -3.52 | 0.32 |
| Backward | 4.48 | 0.32 |

```sh
docker run --rm --init --platform linux/arm64 --network uav-landing-sitl \
  -e LP_NUM_THREADS=2 -e SITL_GAZEBO_SEED=42 -e SITL_CAPTURE_BLACKOUT=1 \
  -e SITL_GAZEBO_CPUS=0-3 -e SITL_COMPANION_CPUS=4-5 -e SITL_PX4_CPUS=6-7 \
  -e SITL_SPAWN_EAST_M=0.48 -e SITL_SPAWN_NORTH_M=-3.68 \
  -e SITL_GROUND_SURFACE=grass -e SITL_LIGHTING=overcast \
  --mount "type=bind,src=$PWD,dst=/project,readonly" \
  --mount "type=bind,src=$PWD/build/sitl-evidence,dst=/evidence" \
  uav-landing-sitl fixed-camera-left \
  --takeoff-height-m 10.8 --detector classical --camera-recording dense --blackout-s 3
```

The command uses the default 300-second guest wall limit and default simulation
gates. For a slower host, optionally add `-e SITL_MISSION_WALL_TIMEOUT_S=900`
before the image name to extend the wrapper timeout. The mission also has an
internal 180-second wall-clock guard. The waypoint option is
omitted so visual guidance handles the full horizontal approach after the climb.

Use logged yaw near visual guidance entry to verify the body-relative
horizontal direction to the pad. The camera pitches with the aircraft during
forward or backward acceleration and braking, and rolls with it during lateral
maneuvers. Sensor tilt is the angle of the optical axis
from world down. The off-axis angle to the pad is the angle between the optical
axis and the camera-to-pad ray. Roll and pitch in `frames.csv` give a tilt
estimate from the latest PX4 attitude. For capture-time tilt, match the Gazebo
model quaternion (`qx,qy,qz,qw` in `truth.csv`) to the simulation timestamp
of the image. Interpolate between bracketing pose samples when the stamps
differ. Older trial files may contain position only.

Run `tools/flight/check_blackout.py` and `tools/sitl/check_blackout_transport.py`
on each trial directory, and score touchdown independently with
`tools/evaluate_landing.py` as shown above.

### Camera recording and replay

The default `--camera-recording sampled` requests an image roughly every third
of a simulation second plus the first valid detection. For a denser replay,
append `--camera-recording dense` to the trial command. Dense mode attempts
each distinct capture available to the evidence writer once. In guidance this
requires a completed perception result. A frame can be recorded even when its
result says that the pad is absent. The injected blackout suppresses that
input. Both modes share a bounded asynchronous writer with two camera slots.

Use `capture.json` and `frames.csv` to compare the two modes.

| Field | What it counts |
| --- | --- |
| `camera_callback_advances` | Positive simulation capture timestamps that advance the run's timestamp watermark in the Gazebo camera callback |
| `camera_snapshot_frames` | Frame IDs assigned when the mission consumes a new camera snapshot |
| `camera_eligible_frames` | Distinct advancing capture timestamps offered for recording |
| `camera_admitted`, `camera_saved` | Camera jobs admitted to the writer and successfully written, respectively |
| `camera_dropped` | Optional recording jobs refused because the camera slots or writer queue were full |

For image density, count distinct `captured_sim_s` values in `frames.csv`.
Sampled mode can also save an already recorded capture as `first-valid.png`.
Dense mode names its first newly admitted valid capture `first-valid.png`.
The callback counter describes images received in this process. The Gazebo
camera is configured for 20 Hz.

To render the saved camera frames and flight telemetry, install ImageMagick
and ffmpeg on the host. Choose `--fps 20` to sample the timeline 20 times per
simulation second. The default is 4 fps. The MP4 uses the chosen rate. Each
camera image keeps its capture timestamp. The replay marks a suppressed input
during blackout and waits for a recorded post-blackout image before displaying
the camera view again.

```sh
python3 tools/flight/report.py --mission "$trial" \
  --config "$trial/acceptance.json" --evaluation "$trial/evaluation.json" \
  --out "$trial/replay" --fps 20
```
