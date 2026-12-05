"""Frame conversion and velocity limits for the x500 simulation mission."""

from math import cos, hypot, sin


CAMERA_MOUNT_DOWN_M = 0.13


def camera_pose_ned(roll, pitch, yaw):
    """Return the optical-to-NED rotation and camera origin relative to the body."""
    sr, cr = sin(roll), cos(roll)
    sp, cp = sin(pitch), cos(pitch)
    sy, cy = sin(yaw), cos(yaw)
    forward = (cy * cp, sy * cp, -sp)
    right = (cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr)
    down = (cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr)
    # Optical right, image down, and line of sight in body FRD.
    optical_to_ned = tuple(zip(right, (-v for v in forward), down))
    origin_ned = tuple(CAMERA_MOUNT_DOWN_M * v for v in down)
    return optical_to_ned, origin_ned


def velocity_request(state, descent_allowed, offset_ned):
    """Translate a C++ landing decision and its frame into bounded NED velocity."""
    if state == "Hold" or offset_ned is None:
        return 0, 0, 0
    north, east, height = offset_ned
    distance = hypot(north, east)
    gain = 0.8 if distance <= 0.35 / 0.8 else 0.35 / distance
    down = min(0.32, max(0.0, 0.5 * (height - 0.42))) if descent_allowed else 0
    return gain * north, gain * east, down
