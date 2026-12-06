"""MAVLink telemetry and bounded setpoint transport for PX4 SITL."""

from contextlib import nullcontext
from threading import Lock
import time

from pymavlink import mavutil

from px4_modes import decode_px4_mode


MAV = mavutil.mavlink


class Vehicle:
    def __init__(self):
        self.link = mavutil.mavlink_connection("udpin:127.0.0.1:14540", source_system=245)
        self.send_lock = Lock()
        self.started = time.monotonic()
        self.last_heartbeat_sent = float("-inf")
        self.received = {}
        self.heartbeat = None
        self.attitude = None
        self.position = None
        self.mode = "UNKNOWN"
        self.landed = None
        self.armed = False

    def poll(self, now, on_event):
        if now - self.last_heartbeat_sent >= 1.0:
            with self.send_lock:
                self.link.mav.heartbeat_send(MAV.MAV_TYPE_ONBOARD_CONTROLLER,
                                             MAV.MAV_AUTOPILOT_INVALID, 0, 0,
                                             MAV.MAV_STATE_ACTIVE)
            self.last_heartbeat_sent = now
        while (message := self.link.recv_match(blocking=False)) is not None:
            kind = message.get_type()
            if message.get_srcSystem() != 1 or message.get_srcComponent() != 1:
                continue
            self.received[kind] = now
            if kind == "HEARTBEAT":
                self.heartbeat = message
                self.mode = decode_px4_mode(message.custom_mode, mavutil.mode_string_v10(message))
                self.armed = bool(message.base_mode & MAV.MAV_MODE_FLAG_SAFETY_ARMED)
                on_event("px4", "mode", self.mode)
                on_event("px4", "armed", str(self.armed).lower())
            elif kind == "EXTENDED_SYS_STATE":
                if message.landed_state != MAV.MAV_LANDED_STATE_UNDEFINED:
                    self.landed = message.landed_state == MAV.MAV_LANDED_STATE_ON_GROUND
                    on_event("px4", "landed", str(self.landed).lower())
            elif kind == "ATTITUDE":
                self.attitude = message.roll, message.pitch, message.yaw
            elif kind == "LOCAL_POSITION_NED":
                self.position = message
            elif kind == "COMMAND_ACK":
                on_event("px4", f"command_{message.command}_ack", message.result)

    def command(self, command, *params, send_guard=None):
        with self.send_lock:
            with send_guard() if send_guard else nullcontext(True) as authorized:
                if authorized:
                    self.link.mav.command_long_send(
                        1, 1, command, 0, *params, *[0] * (7 - len(params)),
                    )
                return authorized

    def request_streams(self):
        for message_id, interval_us in [(30, 50000), (32, 50000), (245, 100000)]:
            self.command(MAV.MAV_CMD_SET_MESSAGE_INTERVAL, message_id, interval_us)

    def offboard(self):
        self.command(MAV.MAV_CMD_DO_SET_MODE, MAV.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6)

    def arm(self):
        self.command(MAV.MAV_CMD_COMPONENT_ARM_DISARM, 1)

    def land(self, *, send_guard=None):
        return self.command(MAV.MAV_CMD_NAV_LAND, 0, 0, 0, float("nan"),
                            float("nan"), float("nan"), float("nan"), send_guard=send_guard)

    def setpoint(self, *, position=None, velocity=None, send_guard=None):
        ignored_aux = (MAV.POSITION_TARGET_TYPEMASK_AX_IGNORE
                       | MAV.POSITION_TARGET_TYPEMASK_AY_IGNORE
                       | MAV.POSITION_TARGET_TYPEMASK_AZ_IGNORE
                       | MAV.POSITION_TARGET_TYPEMASK_YAW_IGNORE
                       | MAV.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE)
        if position is None:
            mask = (ignored_aux | MAV.POSITION_TARGET_TYPEMASK_X_IGNORE
                    | MAV.POSITION_TARGET_TYPEMASK_Y_IGNORE | MAV.POSITION_TARGET_TYPEMASK_Z_IGNORE)
        else:
            mask = (ignored_aux | MAV.POSITION_TARGET_TYPEMASK_VX_IGNORE
                    | MAV.POSITION_TARGET_TYPEMASK_VY_IGNORE | MAV.POSITION_TARGET_TYPEMASK_VZ_IGNORE)
        with self.send_lock:
            with send_guard() if send_guard else nullcontext(True) as authorized:
                if not authorized:
                    velocity = (0, 0, 0)
                self.link.mav.set_position_target_local_ned_send(
                    int((time.monotonic() - self.started) * 1000), 1, 1, MAV.MAV_FRAME_LOCAL_NED, mask,
                    *(position or (0, 0, 0)), *(velocity or (0, 0, 0)), 0, 0, 0, 0, 0,
                )
                return velocity
