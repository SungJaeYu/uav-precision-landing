#!/usr/bin/env bash
# Run one fresh PX4/Gazebo landing trial inside the SITL container.
set -euo pipefail

if [[ $# == 0 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "Usage: trial.sh TRIAL_NAME [mission options]" >&2
    exit 2
fi

mission_wall_timeout_s=${SITL_MISSION_WALL_TIMEOUT_S:-300}
if [[ ! $mission_wall_timeout_s =~ ^[0-9]+([.][0-9]+)?$ || ! $mission_wall_timeout_s =~ [1-9] ]]; then
    echo "SITL_MISSION_WALL_TIMEOUT_S must be a positive duration in seconds." >&2
    exit 2
fi

for option in SITL_GAZEBO_CPUS SITL_COMPANION_CPUS SITL_PX4_CPUS; do
    cpus=${!option:-}
    [[ -n $cpus ]] || continue
    if ! command -v taskset >/dev/null; then
        echo "$option requires taskset inside the SITL container." >&2
        exit 2
    fi
    if [[ ! $cpus =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] ||
            ! taskset -c "$cpus" python3 -c '
import os
import sys

available = os.sched_getaffinity(0)
for item in sys.argv[1].split(","):
    first, _, last = item.partition("-")
    begin, end = int(first), int(last or first)
    if begin > end or any(cpu not in available for cpu in range(begin, end + 1)):
        sys.exit(1)
' "$cpus"; then
        echo "$option='$cpus' is invalid or includes unavailable container CPUs." >&2
        exit 2
    fi
done

exec_on_cpus() {
    local cpus=$1
    shift
    if [[ -n $cpus ]]; then
        exec taskset -c "$cpus" "$@"
    fi
    exec "$@"
}

project=/project
flight=$project/tools/flight
px4=/opt/px4-gazebo
gz_share=$px4/share/gz
out=/evidence/$1
shift
mkdir "$out"
work=$(mktemp -d)
gz_pid= px4_pid= gcs_pid= mission_pid= capture_pid= pad_driver_pid=
phase=setup
kill_mission_group() {
    if [[ -n $mission_pid ]]; then
        # GNU timeout makes its PID the process group ID.
        kill -KILL -- "-$mission_pid" 2>/dev/null || true
    fi
}

cleanup() {
    printf '%s\n' "$phase" >"$out/trial-phase"
    local pid attempt running
    local -a children=()
    for pid in "$mission_pid" "$pad_driver_pid" "$px4_pid" "$gcs_pid" "$gz_pid"; do
        if [[ -n $pid ]] && kill "$pid" 2>/dev/null; then
            children+=("$pid")
        fi
    done
    for ((attempt = 0; ${#children[@]} > 0 && attempt < 25; ++attempt)); do
        running=false
        for pid in "${children[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                running=true
            fi
        done
        [[ $running == true ]] || break
        sleep 0.2
    done
    for pid in "${children[@]}"; do
        kill -KILL "$pid" 2>/dev/null || true
    done
    kill_mission_group
    for pid in "${children[@]}"; do
        wait "$pid" || true
    done
    if [[ ${SITL_CAPTURE_BLACKOUT:-0} == 1 ]]; then
        if [[ -n $capture_pid ]]; then
            kill "$capture_pid" 2>/dev/null || true
            wait "$capture_pid" || true
        fi
        if [[ -d "$work/log" ]]; then
            cp -R "$work/log" "$out/px4-ulog"
        fi
    fi
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export PYTHONDONTWRITEBYTECODE=1
export GZ_PARTITION="landing-${HOSTNAME}-$$"
export GZ_SIM_RESOURCE_PATH="$project/sim/pad:$gz_share/models:$gz_share/worlds"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$px4/lib/gz/plugins"
export LIBGL_ALWAYS_SOFTWARE=1 HEADLESS=1
export PATH="$px4/bin:$PATH"

world=$out/landing_flight.sdf
limits=$out/acceptance.json
pad_speed=${SITL_PAD_SPEED_M_S:-0}
pad_profile=${SITL_PAD_PROFILE:-constant}
cp "$flight/acceptance.json" "$limits"
python3 "$flight/scene.py" "$world" \
    --spawn-xy "${SITL_SPAWN_EAST_M:-0}" "${SITL_SPAWN_NORTH_M:-0}" \
    --ground-surface "${SITL_GROUND_SURFACE:-plain}" \
    --surface-moisture "${SITL_SURFACE_MOISTURE:-dry}" \
    --pad-cover "${SITL_PAD_COVER:-none}" \
    --pad-speed-m-s "$pad_speed" --pad-profile "$pad_profile" \
    --site-layout "${SITL_SITE_LAYOUT:-none}" \
    --lighting "${SITL_LIGHTING:-clear}" \
    --wind-enu-m-s "${SITL_WIND_EAST_M_S:-0}" "${SITL_WIND_NORTH_M_S:-0}" "${SITL_WIND_UP_M_S:-0}"
pad_capture=()
pad_evaluation=()
# scene.py validates the finite, nonnegative speed before either process starts.
if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$pad_speed"; then
    pad_capture=(--record-pad-truth)
    pad_evaluation=(--pad-truth "$out/pad_truth.csv" --pad-speed-m-s "$pad_speed"
                    --pad-profile "$pad_profile")
fi
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -I"$project/include" \
    "$project/src/landing.cpp" "$flight/decision.cpp" -o "$work/decision"
cd "$work"
phase=gazebo
gz_options=()
if [[ -n ${SITL_GAZEBO_SEED:-} ]]; then
    gz_options+=(--seed "$SITL_GAZEBO_SEED")
    printf '%s\n' "$SITL_GAZEBO_SEED" >"$out/gazebo-seed"
fi
exec_on_cpus "${SITL_GAZEBO_CPUS:-}" gz sim -s -r --headless-rendering "${gz_options[@]}" "$world" \
    >"$out/gazebo.log" 2>&1 &
gz_pid=$!
python3 "$project/tools/sitl/gcs_heartbeat.py" >"$out/gcs.log" 2>&1 &
gcs_pid=$!

ready=false
for ((attempt = 0; attempt < 30; ++attempt)); do
    if gz topic -l | grep -Fx '/world/landing_flight/clock' >/dev/null; then
        ready=true
        break
    fi
    kill -0 "$gz_pid"
    sleep 1
done
if [[ $ready != true ]]; then
    echo "Gazebo clock topic missing. See $out/gazebo.log." >&2
    exit 2
fi

if [[ $pad_profile == distance-ramps ]]; then
    printf '%s\n' "$pad_profile" >"$out/pad-profile"
    exec_on_cpus "${SITL_GAZEBO_CPUS:-}" python3 "$flight/pad_motion.py" \
        >"$out/pad-driver.log" 2>&1 &
    pad_driver_pid=$!
fi

if [[ ${SITL_CAPTURE_BLACKOUT:-0} == 1 ]]; then
    phase=mavlink_capture
    python3 "$project/tools/sitl/capture_mavlink.py" "$out" >"$out/mavlink-capture.log" 2>&1 &
    capture_pid=$!
    for ((attempt = 0; attempt < 100; ++attempt)); do
        [[ ! -f "$out/mavlink.ready" ]] || break
        kill -0 "$capture_pid"
        sleep 0.05
    done
    [[ -f "$out/mavlink.ready" ]]
fi

phase=mission
PX4_GZ_STANDALONE=1 PX4_GZ_MODEL_NAME=landing_x500 PX4_GZ_WORLD=landing_flight \
    PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 \
    exec_on_cpus "${SITL_PX4_CPUS:-}" px4-gazebo -d "$px4/etc" >"$out/px4.log" 2>&1 &
px4_pid=$!

exec_on_cpus "${SITL_COMPANION_CPUS:-}" timeout --kill-after=5s "${mission_wall_timeout_s}s" \
    python3 "$flight/mission.py" \
    "${pad_capture[@]}" \
    --execution-lease-s 5.0 --decision-timeout-s 1.0 "$@" --out "$out" --decision "$work/decision" \
    >"$out/mission.log" 2>&1 &
mission_pid=$!
mission_status=0
wait "$mission_pid" || mission_status=$?
kill_mission_group
mission_pid=

if (( mission_status == 124 || mission_status == 137 )); then
    phase=mission_timeout
    echo "Mission hit the wall-clock timeout or was killed (status $mission_status). See $out/mission.log." >&2
    exit "$mission_status"
fi

phase=evaluation
evaluation_status=0
python3 "$project/tools/evaluate_landing.py" --truth "$out/truth.csv" \
    "${pad_evaluation[@]}" \
    --events "$out/events.csv" --contacts "$out/contacts.csv" \
    --capture "$out/capture.json" \
    --config "$limits" \
    >"$out/evaluation.json" || evaluation_status=$?
cat "$out/evaluation.json"
if (( mission_status != 0 )); then
    phase=mission
    echo "Mission exited with status $mission_status. See $out/mission.log." >&2
    exit "$mission_status"
fi
exit "$evaluation_status"
