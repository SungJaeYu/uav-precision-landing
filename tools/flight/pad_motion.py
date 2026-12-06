"""Distance-triggered eastward motion for the Gazebo evaluation pad."""

from math import sqrt
from threading import Event


DISTANCE_RAMP_PROFILE = "distance-ramps"
INITIAL_SPEED_M_S = 0.02
SPEED_STATIONS = (
    (0.32, INITIAL_SPEED_M_S),
    (0.375, 0.035),
    (0.45, 0.035),
    (0.50, 0.015),
)
STATION_NAMES = (
    "acceleration_started",
    "acceleration_completed",
    "deceleration_started",
    "deceleration_completed",
)


def distance_ramp_speed(distance_m):
    # Interpolating squared speed over distance gives constant acceleration.
    start_distance, start_speed = SPEED_STATIONS[0]
    if distance_m <= start_distance:
        return start_speed
    for end_distance, end_speed in SPEED_STATIONS[1:]:
        if distance_m <= end_distance:
            fraction = (distance_m - start_distance) / (end_distance - start_distance)
            return sqrt(start_speed**2 + fraction * (end_speed**2 - start_speed**2))
        start_distance, start_speed = end_distance, end_speed
    return start_speed


def drive_gazebo_pad():
    from gz.msgs10.double_pb2 import Double
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node

    from scene import PAD_MODEL, PAD_SLIDE_JOINT, PAD_X, WORLD

    node = Node()
    command = node.advertise(f"/model/{PAD_MODEL}/joint/{PAD_SLIDE_JOINT}/cmd_vel", Double)
    last_speed = INITIAL_SPEED_M_S

    def update(message):
        nonlocal last_speed
        for pose in message.pose:
            if pose.name == PAD_MODEL:
                speed = distance_ramp_speed(pose.position.x - PAD_X)
                if speed != last_speed:
                    command.publish(Double(data=speed))
                    last_speed = speed
                break

    if not node.subscribe(Pose_V, f"/world/{WORLD}/dynamic_pose/info", update):
        raise RuntimeError("could not subscribe to Gazebo pad poses")
    Event().wait()


if __name__ == "__main__":
    drive_gazebo_pad()
