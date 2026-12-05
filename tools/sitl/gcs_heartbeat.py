"""Provide the GCS heartbeat for one local PX4 SITL trial."""

import time

from pymavlink import mavutil


def main():
    link = mavutil.mavlink_connection("udpin:0.0.0.0:14550", source_system=255)
    mav = mavutil.mavlink
    while True:
        link.recv_match(blocking=True, timeout=1)
        link.mav.heartbeat_send(
            mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, mav.MAV_STATE_ACTIVE,
        )
        time.sleep(1)


if __name__ == "__main__":
    main()
