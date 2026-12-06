from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from scene import ROOT, write_world


GROUND_LINK = "world/model[@name='ground']/link"
GROUND_VISUAL = f"{GROUND_LINK}/visual[@name='ground']"


class FlightSceneTest(unittest.TestCase):
    def test_plain_default_preserves_original_ground(self):
        with TemporaryDirectory() as directory:
            default = Path(directory) / "default.sdf"
            explicit = Path(directory) / "plain.sdf"
            write_world(default, (0.4, -0.8))
            write_world(explicit, (0.4, -0.8), ground_surface="plain")
            self.assertEqual(default.read_bytes(), explicit.read_bytes())

            fixture = ET.parse(ROOT / "sim/pad/observation.sdf")
            actual = ET.parse(default)
            ET.indent(fixture)
            self.assertEqual(ET.tostring(actual.find(GROUND_LINK)),
                             ET.tostring(fixture.find(GROUND_LINK)))

    def test_concrete_cli_changes_only_ground_visual_and_uses_bundled_assets(self):
        with TemporaryDirectory() as directory:
            plain = Path(directory) / "plain.sdf"
            concrete = Path(directory) / "concrete.sdf"
            write_world(plain, (0.4, -0.8))
            subprocess.run(
                [sys.executable, str(ROOT / "tools/flight/scene.py"), str(concrete),
                 "--spawn-xy", "0.4", "-0.8", "--ground-surface", "concrete"],
                check=True, cwd=directory,
            )
            expected = ET.parse(plain).getroot()
            actual = ET.parse(concrete).getroot()

            visual = actual.find(GROUND_VISUAL)
            asset_paths = []
            for element in ("geometry/mesh/uri", "material/pbr/metal/albedo_map"):
                uri = visual.findtext(element)
                self.assertTrue(uri.startswith("model://"))
                asset = ROOT / "sim/pad" / uri.removeprefix("model://")
                self.assertTrue(asset.is_file())
                asset_paths.append(asset)
            self.assertTrue(asset_paths[1].read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            actual_link = actual.find(GROUND_LINK)
            actual_link.remove(visual)
            actual_link.append(expected.find(GROUND_VISUAL))
            self.assertEqual(ET.tostring(expected), ET.tostring(actual))
