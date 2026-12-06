#!/usr/bin/env bash
# Preview the test-yard scene in the Gazebo client on a container-local display.
set -euo pipefail

project=/project
px4=/opt/px4-gazebo
work=$(mktemp -d)
x_pid= vnc_pid= web_pid= gazebo_pid=
cleanup() {
    for pid in "$gazebo_pid" "$web_pid" "$vnc_pid" "$x_pid"; do
        if [[ -n $pid ]]; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export DISPLAY=:99
export LIBGL_ALWAYS_SOFTWARE=1
export GZ_PARTITION="yard-view-${HOSTNAME}-$$"
export GZ_SIM_RESOURCE_PATH="$project/sim/pad:$px4/share/gz/models:$px4/share/gz/worlds"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$px4/lib/gz/plugins"
export PYTHONDONTWRITEBYTECODE=1

python3 "$project/tools/flight/scene.py" "$work/landing_flight.sdf" \
    --site-layout test-yard --ground-surface field --lighting clear \
    --spawn-xy -8.005281374 -8.165281374

# Disable the Gazebo grid in this preview copy of the world.
sed -i 's@<scene>@<scene>\n      <grid>false</grid>@' "$work/landing_flight.sdf"

# Keep navigation and playback controls and give the 3D view the full window.
sed -E \
    -e 's@(dialog name="quick_start" show_again=)"true"@\1"false"@' \
    -e 's@<width>1000</width>@<width>1440</width>@' \
    -e 's@<height>845</height>@<height>900</height>@' \
    -e 's@<camera_pose>[^<]*</camera_pose>@<camera_pose>7 -15 7 0 0.382 2.288</camera_pose>\n  <horizontal_fov>59.6</horizontal_fov>@' \
    -e '/<plugin filename="(ComponentInspector|EntityTree|Shapes|Lights|TransformControl|CopyPaste|Screenshot)"/,/<\/plugin>/d' \
    /usr/share/gz/gz-sim8/gui/gui.config > "$work/overview.config"

Xvfb "$DISPLAY" -screen 0 1440x900x24 -nolisten tcp &
x_pid=$!
display_ready=false
for ((attempt = 0; attempt < 50; ++attempt)); do
    if xdpyinfo >/dev/null 2>&1; then
        display_ready=true
        break
    fi
    kill -0 "$x_pid"
    sleep 0.1
done
if [[ $display_ready != true ]]; then
    echo "The virtual display did not start." >&2
    exit 1
fi

x11vnc -display "$DISPLAY" -localhost -rfbport 5900 -nopw -forever -shared &
vnc_pid=$!
websockify --web /usr/share/novnc 6080 127.0.0.1:5900 &
web_pid=$!
gz sim --gui-config "$work/overview.config" "$work/landing_flight.sdf" &
gazebo_pid=$!
wait -n "$x_pid" "$vnc_pid" "$web_pid" "$gazebo_pid"
