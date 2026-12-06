"""Replay LAND and disarm telemetry against the mission's simulation clock."""

from contextlib import nullcontext
from queue import Queue
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_mission_perception import load_mission


class MissionLandingTest(unittest.TestCase):
    def replay(self, landing_ticks, *, failure=None):
        # Ground samples cover the 1.5 s warmup. The armed samples then cover
        # ascent, the 0.5 s takeoff dwell, and the terminal camera dwell.
        flight_ticks = [
            (elapsed, "OFFBOARD", False, True) for elapsed in range(0, 1_501, 50)
        ] + [
            (elapsed, "OFFBOARD", True, False) for elapsed in range(1_550, 5_501, 50)
        ]
        ticks = flight_ticks + landing_ticks
        index = 0
        gazebo = Mock(lock=Lock(), reset=False)
        gazebo.observation_current.side_effect = lambda *_: nullcontext(True)
        clock = Mock(monotonic=lambda: 1 + index * 0.05)
        clock.sleep.side_effect = lambda _: advance()
        evidence = Mock(clock_ns=0, states={})
        evidence.timing.measure.side_effect = lambda *_: nullcontext()
        watchdog = Mock(expirations=Queue(), expired=False)
        watchdog.publish.side_effect = lambda velocity, **_: velocity
        bridge = Mock()
        bridge.decide.return_value = ("Descend", "1", "aligned")
        vehicle = Mock(land=Mock(return_value=True), received={})

        def advance():
            nonlocal index
            index += 1

        def snapshot():
            elapsed_ms = ticks[index][0]
            stamp = (1000 + elapsed_ms) * 1_000_000
            gazebo.clock_ns = stamp
            frame = SimpleNamespace(captured_ns=stamp, run_id=1, epoch=0, frame_id=index + 1)
            image = (frame, clock.monotonic(), None) if index < len(flight_ticks) else None
            return stamp, image, [], [], False, False

        def poll(now, _event):
            elapsed_ms, vehicle.mode, vehicle.armed, vehicle.landed, *fault = ticks[index]
            ascent_s = max(0, (elapsed_ms - 1_500) / 1_000)
            vehicle.position = SimpleNamespace(
                x=0, y=0, z=-min(ascent_s, 2.8), vx=0, vy=0,
                vz=-1 if 0 < ascent_s < 2.8 else 0, time_boot_ms=elapsed_ms,
            )
            vehicle.attitude = (0, 0, 0)
            vehicle.received = dict.fromkeys(
                ("HEARTBEAT", "EXTENDED_SYS_STATE", "LOCAL_POSITION_NED", "ATTITUDE"), now,
            )
            if fault and fault[0] in vehicle.received:
                vehicle.received[fault[0]] = now - 3.0
            if fault == ["clock_advanced"]:
                gazebo.clock_ns = (1_000 + elapsed_ms + 100) * 1_000_000
            watchdog.expired = fault == ["watchdog"]
            return fault != ["overrun"]

        def observe(_observer, image, _attitude):
            frame, received, _ = image
            return {"frame": vars(frame), "offset_ned_m": (0, 0, 0.94),
                    "valid": True, "reason": "detected"}, received

        def check_no_motion(*_, **__):
            self.assertLess(index, len(flight_ticks), "sent motion during PX4 LAND")

        vehicle.setpoint.side_effect = check_no_motion
        watchdog.publish.side_effect = lambda velocity, **kw: check_no_motion(**kw) or velocity
        gazebo.snapshot.side_effect = snapshot
        vehicle.poll.side_effect = poll
        with (load_mission() as mission, patch.object(mission, "time", clock),
              patch.object(mission, "raw_observation", side_effect=observe)):
            if failure is None:
                mission.run(gazebo, vehicle, None, bridge, watchdog, evidence, 76, 0, None)
            else:
                with self.assertRaisesRegex(RuntimeError, failure):
                    mission.run(gazebo, vehicle, None, bridge, watchdog, evidence, 76, 0, None)
        vehicle.land.assert_called_once()
        vehicle.arm.assert_called_once_with()
        vehicle.offboard.assert_not_called()
        finished = ("controller", "phase", "finished")
        self.assertEqual(finished in [call.args for call in evidence.event.call_args_list],
                         failure is None)
        return index - len(flight_ticks)

    def test_normal_fresh_disarm_finishes(self):
        self.assertEqual(self.replay([
            (74_000, "LAND", True, False), (75_000, "LAND", True, True),
            (75_900, "LAND", False, True),
        ]), 2)

    def test_on_time_landed_allows_passive_disarm_after_mission_cutoff(self):
        self.assertEqual(self.replay([
            (74_000, "LAND", True, False), (75_264, "LAND", True, True),
            (76_001, "LAND", True, True), (77_000, "LAND", False, True),
        ]), 3)

    def test_fresh_disarm_can_restore_px4_mode_in_same_heartbeat(self):
        self.assertEqual(self.replay([
            (74_000, "AUTO_LAND", True, False), (75_264, "AUTO_LAND", True, True),
            (77_000, "OFFBOARD", False, True),
        ]), 2)

    def test_observed_land_mode_is_required_even_if_grounded_and_disarmed(self):
        self.assertEqual(self.replay([
            (74_000, "AUTO_LOITER", True, False), (75_264, "OFFBOARD", False, True),
            (76_001, "OFFBOARD", False, True),
        ], failure="simulation deadline in land"), 2)

    def test_first_landed_after_cutoff_cannot_extend_mission(self):
        self.assertEqual(self.replay([
            (74_000, "LAND", True, False), (75_950, "LAND", True, False),
            (76_001, "LAND", False, True),
        ], failure="simulation deadline in land"), 2)

    def test_poll_crossing_cutoff_cannot_authorize_confirmation(self):
        self.assertEqual(self.replay([
            (74_000, "LAND", True, False), (75_950, "LAND", True, True, "clock_advanced"),
            (76_001, "LAND", False, True),
        ], failure="simulation deadline in land"), 1)

    def test_poll_crossing_cutoff_cannot_send_offboard_setpoint(self):
        self.assertEqual(self.replay([
            (74_000, "LAND", True, False),
            (75_950, "OFFBOARD", True, False, "clock_advanced"),
            (76_001, "OFFBOARD", True, False),
        ], failure="simulation deadline in land"), 1)

    def test_stale_land_heartbeat_or_landed_cannot_authorize_grace(self):
        for stale in ("HEARTBEAT", "EXTENDED_SYS_STATE"):
            with self.subTest(stale=stale):
                self.assertEqual(self.replay([
                    (74_000, "LAND", True, False), (75_900, "LAND", True, True, stale),
                    (76_001, "LAND", False, True),
                ], failure="simulation deadline in land"), 2)

    def test_revoked_landing_or_fault_aborts_passive_confirmation(self):
        for revoked, reason in (
            ((76_001, "AUTO_LOITER", True, True), "px4_left_land"),
            ((76_001, "LAND", True, False), "px4_landing_state_revoked"),
            ((76_001, "LAND", False, True, "HEARTBEAT"), "stale_px4_heartbeat"),
            ((76_001, "LAND", False, True, "EXTENDED_SYS_STATE"), "stale_px4_landed_state"),
            ((76_001, "LAND", False, None), "px4_landing_state_revoked"),
            ((76_001, "LAND", False, True, "overrun"), "telemetry_unavailable"),
            ((76_001, "LAND", False, True, "watchdog"), "companion velocity intent expired"),
        ):
            with self.subTest(revoked=revoked):
                self.assertEqual(self.replay([
                    (74_000, "LAND", True, False), (75_264, "LAND", True, True), revoked,
                ], failure=reason), 2)

    def test_fresh_armed_heartbeat_cannot_finish_and_grace_expires(self):
        self.assertEqual(self.replay([
            (74_000, "LAND", True, False), (75_264, "LAND", True, True),
            (76_001, "LAND", True, True), (80_000, "LAND", True, True),
            (81_001, "LAND", True, True),
        ], failure="simulation deadline in confirm_disarm"), 4)

    def test_poll_crossing_grace_cutoff_cannot_finish(self):
        self.assertEqual(self.replay([
            (74_000, "LAND", True, False), (75_264, "LAND", True, True),
            (80_950, "OFFBOARD", False, True, "clock_advanced"),
        ], failure="simulation deadline in confirm_disarm"), 2)


if __name__ == "__main__":
    unittest.main()
