import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import report


class CameraReplayTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        mission = Path(self.temporary.name)
        (mission / "truth.csv").write_text("sim_time_s,x_m,y_m,z_m\n0,0,0,1\n4,0,0,0\n")
        (mission / "frames.csv").write_text(
            "captured_sim_s,frame_id,path\n"
            "1.9,1,camera.jpg\n2.4,2,camera.jpg\n2.55,3,camera.jpg\n"
        )
        (mission / "camera.jpg").write_bytes(b"recorded image")
        (mission / "decisions.csv").write_text("sim_time_s,state\n")
        (mission / "events.csv").write_text(
            "sim_time_s,source,event,value\n2,controller,image_blackout,active\n"
        )
        self.mission = mission
        self.limits = dict(pad_x_m=0, pad_y_m=0, pad_radius_m=0.5, vehicle_radius_m=0.2)

    def make_report(self, metrics=None, status="fail"):
        return report.Report(self.mission, self.limits, dict(metrics=metrics or {}, status=status))

    def test_sustained_blackout_hides_all_recorded_images(self):
        replay = self.make_report()
        self.assertIn("Frame 1", replay.svg(1.9, replay=True))
        for stamp in (2, 2.3, 2.4, 4):
            with self.subTest(stamp=stamp):
                svg = replay.svg(stamp, replay=True)
                self.assertIn("CAMERA INPUT SUPPRESSED", svg)
                self.assertNotIn("data:image/", svg)

    def test_waits_for_post_blackout_camera_frame_without_looking_ahead(self):
        with (self.mission / "events.csv").open("a") as events:
            events.write("1.99,controller,image_blackout,scheduled\n")
            events.write("1.99,controller,blackout_duration_s,0.51\n")
            events.write("2.6,controller,image_blackout,complete\n")
        replay = self.make_report()
        before_capture = replay.svg(2.54, replay=True)
        self.assertNotIn("data:image/", before_capture)
        self.assertIn("Frame 3", replay.svg(2.6, replay=True))
        self.assertNotIn("data:image/", replay.svg(1.89, replay=True))

    def test_complete_without_fresh_capture_reports_unavailable(self):
        with (self.mission / "events.csv").open("a") as events:
            events.write("2.5,controller,image_blackout,complete\n")
        svg = self.make_report().svg(2.54, replay=True)
        self.assertIn("Waiting for a post-blackout capture", svg)
        self.assertNotIn("data:image/", svg)

    def test_capture_at_mission_rounded_blackout_end_is_available(self):
        with (self.mission / "events.csv").open("a") as events:
            events.write("1.99,controller,image_blackout,scheduled\n")
            events.write("1.99,controller,blackout_duration_s,0.5600000004\n")
            events.write("2.55,controller,image_blackout,complete\n")
        self.assertIn("Frame 3", self.make_report().svg(2.55, replay=True))

    def test_failed_trial_can_be_rendered_with_no_saved_images(self):
        (self.mission / "frames.csv").write_text("captured_sim_s,frame_id,path\n")
        svg = self.make_report().svg(3.95, replay=True, final_frame=True)
        self.assertIn("CAMERA INPUT SUPPRESSED", svg)
        self.assertIn("Final evaluation FAIL", svg)
        self.assertNotIn("data:image/", svg)

    def test_final_regular_slot_before_contact_omits_contact_detail(self):
        replay = self.make_report(dict(contact_time_s=4, center_error_m=0.01,
                                       contact_method="gazebo_contact"), status="pass")
        svg = replay.svg(3.95, replay=True, final_frame=True)
        self.assertIn("Final evaluation PASS", svg)
        self.assertNotIn("pad contact error", svg)
        self.assertIn("pad contact error 1.0 cm", replay.svg(4, replay=False))


class ReplayEncodeTest(unittest.TestCase):
    def test_render_grid_and_encoder_use_selected_fps(self):
        self.assertEqual(report.replay_stamps(1, 1.2, 20), [1, 1.05, 1.1, 1.15])
        self.assertEqual(report.replay_stamps(0, 0.11, 20), [0, 0.05, 0.1])
        with patch.object(report.subprocess, "run") as run:
            report.encode_replay(Path("frames"), Path("replay.mp4"), 20)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("-framerate") + 1], "20")
            self.assertNotIn("-r", command)
            self.assertNotIn("-vf", command)


if __name__ == "__main__":
    unittest.main()
