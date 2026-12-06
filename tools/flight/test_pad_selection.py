import unittest

from pad_selection import PadSelection


class PadSelectionTest(unittest.TestCase):
    def test_only_valid_frames_can_bind_and_later_id_changes_are_rejected(self):
        selection = PadSelection((110, 120))
        invalid = {"valid": False, "reason": "ambiguous_marker"}
        self.assertIs(selection.filter(invalid), invalid)
        self.assertIsNone(selection.result)

        observation = {
            "valid": True, "marker_id": 7,
            "frame": {"frame_id": 3, "captured_ns": 120},
            "corners_px": [[100, 100], [140, 105], [130, 140], [105, 135]],
        }
        self.assertIs(selection.filter(observation), observation)
        self.assertEqual(selection.result, {
            "outcome": "selected", "pixel": (110, 120), "marker_id": 7,
            "frame": observation["frame"], "corners_px": observation["corners_px"],
        })
        later = dict(observation, frame={"frame_id": 4, "captured_ns": 160},
                     corners_px=[[200, 200], [240, 200], [240, 240], [200, 240]])
        self.assertIs(selection.filter(later), later)
        wrong = selection.filter(dict(later, marker_id=8))
        self.assertFalse(wrong["valid"])
        self.assertEqual(wrong["reason"], "pad_selection_wrong_marker")
        self.assertEqual(selection.result["frame"]["frame_id"], 3)

    def test_click_outside_polygon_stays_missed_when_pad_moves_under_it(self):
        selection = PadSelection((101, 139))
        observation = {
            "valid": True, "marker_id": 7,
            "frame": {"frame_id": 3, "captured_ns": 120},
            "corners_px": [[100, 100], [140, 105], [130, 140], [105, 135]],
        }
        # The click is within the bounding box but outside the quadrilateral.
        self.assertFalse(selection.filter(observation)["valid"])
        self.assertEqual(selection.result["outcome"], "missed")
        later = dict(observation, frame={"frame_id": 4, "captured_ns": 160},
                     corners_px=[[100, 100], [140, 100], [140, 140], [100, 140]])
        self.assertEqual(selection.filter(later)["reason"], "pad_selection_missed")
        self.assertEqual(selection.result["frame"]["frame_id"], 3)
