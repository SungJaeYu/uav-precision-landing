"""MAVLink telemetry and bounded setpoint transport for PX4 SITL."""

from contextlib import nullcontext
from threading import Lock
import time

from pymavlink import mavutil

from px4_modes import decode_px4_mode
from watchdog import AIRBORNE_STATE_LIFETIME_S


MAV = mavutil.mavlink
TELEMETRY_POLL_MAX_MESSAGES = 64
TELEMETRY_POLL_CPU_S = 0.02
HEARTBEAT_REQUEST_MIN_INTERVAL_S = 1.0


class Vehicle:
    def __init__(self):
        self.link = mavutil.mavlink_connection("udpin:127.0.0.1:14540", source_system=245)
        self.send_lock = Lock()
        self.started = time.monotonic()
        self.last_drained = self.started
        self.discard_until_drained = False
        self.resync_required = set()
        self.can_request_resync_heartbeat = False
        self.last_heartbeat_request = float("-inf")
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
        # Do not publish a partial batch. A mode revocation may be queued behind it.
        received_before = self.last_drained
        cpu_deadline = time.thread_time() + TELEMETRY_POLL_CPU_S
        messages = []
        pending = True
        limit = "message_limit"
        for _ in range(TELEMETRY_POLL_MAX_MESSAGES):
            message = self.link.recv_match(blocking=False)
            if message is None:
                if not self.link.select(0):
                    pending = self.link.mav.buf_len() > 0
                    limit = "parser_pending"
                    break
            elif message.get_srcSystem() == 1 and message.get_srcComponent() == 1:
                messages.append(message)
            if time.thread_time() >= cpu_deadline:
                limit = "cpu_limit"
                break
        socket_pending = pending and self.link.select(0)
        parser_pending = pending and not socket_pending and self.link.mav.buf_len()
        if socket_pending or parser_pending:
            entering_discard = not self.discard_until_drained
            self.resync_required = {"HEARTBEAT", "LOCAL_POSITION_NED", "ATTITUDE"}
            self.attitude = None
            self.position = None
            self.landed = None
            self.discard_until_drained = True
            if entering_discard:
                remainder = "socket" if socket_pending else "parser"
                on_event("px4", "rx_resync", f"batch_discarded:{limit}:{remainder}")
            return False
        self.last_drained = now
        if self.discard_until_drained:
            self.discard_until_drained = False
            self.can_request_resync_heartbeat = True
            missing = ",".join(sorted(self.resync_required))
            on_event("px4", "rx_resync", f"drained_batch_discarded:missing={missing}")
            return False

        missing_before = len(self.resync_required)
        for message in messages:
            kind = message.get_type()
            if (kind == "EXTENDED_SYS_STATE"
                    and message.landed_state == MAV.MAV_LANDED_STATE_UNDEFINED):
                self.landed = None
                continue
            # The UDP receiver has no arrival timestamps. Use the earlier poll
            # boundary so delayed processing cannot give buffered data a new lease.
            self.received[kind] = received_before
            self.resync_required.discard(kind)
            if kind == "HEARTBEAT":
                self.heartbeat = message
                self.mode = decode_px4_mode(message.custom_mode, mavutil.mode_string_v10(message))
                self.armed = bool(message.base_mode & MAV.MAV_MODE_FLAG_SAFETY_ARMED)
                on_event("px4", "mode", self.mode)
                on_event("px4", "armed", str(self.armed).lower())
            elif kind == "EXTENDED_SYS_STATE":
                self.landed = message.landed_state == MAV.MAV_LANDED_STATE_ON_GROUND
                on_event("px4", "landed", str(self.landed).lower())
            elif kind == "ATTITUDE":
                self.attitude = message.roll, message.pitch, message.yaw
            elif kind == "LOCAL_POSITION_NED":
                self.position = message
            elif kind == "COMMAND_ACK":
                on_event("px4", f"command_{message.command}_ack", message.result)
        if len(self.resync_required) < missing_before:
            missing = ",".join(sorted(self.resync_required))
            on_event("px4", "rx_resync", f"missing={missing}" if missing else "restored")
        if (self.can_request_resync_heartbeat and self.resync_required == {"HEARTBEAT"}
                and self.landed is not None
                and now - self.received["EXTENDED_SYS_STATE"] < AIRBORNE_STATE_LIFETIME_S):
            # Accelerate heartbeat only once the other recovery inputs have arrived.
            # An ACK never satisfies resync, and skipped requests are not retried.
            self.can_request_resync_heartbeat = False
            if time.monotonic() - self.last_heartbeat_request >= HEARTBEAT_REQUEST_MIN_INTERVAL_S:
                self.command(MAV.MAV_CMD_REQUEST_MESSAGE, MAV.MAVLINK_MSG_ID_HEARTBEAT)
                self.last_heartbeat_request = time.monotonic()
                on_event("px4", "rx_resync_heartbeat_requested", self.last_heartbeat_request)
        return (not self.resync_required
                and "HEARTBEAT" in self.received and "LOCAL_POSITION_NED" in self.received)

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
        with self.send_lock:
            with send_guard() if send_guard else nullcontext(True) as authorized:
                if not authorized:
                    position = None
                    velocity = (0, 0, 0)
                if position is None:
                    mask = (ignored_aux | MAV.POSITION_TARGET_TYPEMASK_X_IGNORE
                            | MAV.POSITION_TARGET_TYPEMASK_Y_IGNORE | MAV.POSITION_TARGET_TYPEMASK_Z_IGNORE)
                else:
                    mask = (ignored_aux | MAV.POSITION_TARGET_TYPEMASK_VX_IGNORE
                            | MAV.POSITION_TARGET_TYPEMASK_VY_IGNORE | MAV.POSITION_TARGET_TYPEMASK_VZ_IGNORE)
                self.link.mav.set_position_target_local_ned_send(
                    int((time.monotonic() - self.started) * 1000), 1, 1, MAV.MAV_FRAME_LOCAL_NED, mask,
                    *(position or (0, 0, 0)), *(velocity or (0, 0, 0)), 0, 0, 0, 0, 0,
                )
                return velocity
