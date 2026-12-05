#!/usr/bin/env bash
# Run one fresh PX4/Gazebo landing trial inside the SITL container.
set -euo pipefail

if [[ $# == 0 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "Usage: trial.sh TRIAL_NAME [mission options]" >&2
    exit 2
fi

project=/project
flight=$project/tools/flight
px4=/opt/px4-gazebo
gz_share=$px4/share/gz
out=/evidence/$1
shift
mkdir "$out"
work=$(mktemp -d)
gz_pid= px4_pid= gcs_pid= mission_pid=
phase=setup
cleanup() {
    printf '%s\n' "$phase" >"$out/trial-phase"
    local pid attempt running
    local -a children=()
    for pid in "$mission_pid" "$px4_pid" "$gcs_pid" "$gz_pid"; do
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
    wait || true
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
cp "$flight/acceptance.json" "$limits"
python3 "$flight/scene.py" "$world" --spawn-xy "${SITL_SPAWN_EAST_M:-0}" "${SITL_SPAWN_NORTH_M:-0}"
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -I"$project/include" \
    "$project/src/landing.cpp" "$flight/decision.cpp" -o "$work/decision"
cd "$work"
phase=gazebo
gz_options=()
if [[ -n ${SITL_GAZEBO_SEED:-} ]]; then
    gz_options+=(--seed "$SITL_GAZEBO_SEED")
    printf '%s\n' "$SITL_GAZEBO_SEED" >"$out/gazebo-seed"
fi
gz sim -s -r --headless-rendering "${gz_options[@]}" "$world" >"$out/gazebo.log" 2>&1 &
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

phase=mission
PX4_GZ_STANDALONE=1 PX4_GZ_MODEL_NAME=landing_x500 PX4_GZ_WORLD=landing_flight \
    PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 \
    px4-gazebo -d "$px4/etc" >"$out/px4.log" 2>&1 &
px4_pid=$!

python3 "$flight/mission.py" "$@" --out "$out" --decision "$work/decision" \
    >"$out/mission.log" 2>&1 &
mission_pid=$!
mission_status=0
wait "$mission_pid" || mission_status=$?
mission_pid=

phase=evaluation
evaluation_status=0
python3 "$project/tools/evaluate_landing.py" --truth "$out/truth.csv" \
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
