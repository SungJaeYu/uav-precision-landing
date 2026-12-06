from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from scene import write_world


class WetSurfaceTest(unittest.TestCase):
    def test_wet_scene_preserves_physics_lighting_and_marker_art(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for ground in ("plain", "concrete", "grass", "field"):
                with self.subTest(ground=ground):
                    dry, wet = root / "dry.sdf", root / "wet.sdf"
                    write_world(dry, ground_surface=ground, lighting="overcast")
                    write_world(wet, ground_surface=ground, lighting="overcast",
                                surface_moisture="wet")
                    expected = ET.parse(dry).getroot()
                    actual = ET.parse(wet).getroot()
                    for model, name in (("ground", "ground"), ("evaluation_pad", "surface"),
                                        ("evaluation_pad", "marker")):
                        path = f"world/model[@name='{model}']/link/visual[@name='{name}']"
                        visual = actual.find(path)
                        material = visual.find("material")
                        reference = expected.find(path).find("material")
                        self.assertEqual(material.findtext("pbr/metal/roughness"), "0.18")
                        self.assertLess(float(material.findtext("diffuse").split()[0]),
                                        float(reference.findtext("diffuse").split()[0]))
                        self.assertEqual(material.findtext("pbr/metal/albedo_map"),
                                         reference.findtext("pbr/metal/albedo_map"))
                        self.assertEqual(material.findtext("pbr/metal/normal_map"),
                                         reference.findtext("pbr/metal/normal_map"))
                        visual.remove(material)
                        visual.append(reference)
                    self.assertEqual(ET.tostring(actual), ET.tostring(expected))
