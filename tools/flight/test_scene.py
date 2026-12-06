from pathlib import Path
import subprocess
from struct import unpack
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from scene import PAD_COVERS, PAD_X, PAD_Y, ROOT, write_world


GROUND_LINK = "world/model[@name='ground']/link"
GROUND_VISUAL = f"{GROUND_LINK}/visual[@name='ground']"
PAD_LINK = "world/model[@name='evaluation_pad']/link"
PAD_PATH = "world/model[@name='evaluation_pad']"


class FlightSceneTest(unittest.TestCase):
    def test_moving_pad_preserves_marker_and_contact_face(self):
        with TemporaryDirectory() as directory:
            stationary = Path(directory) / "stationary.sdf"
            zero = Path(directory) / "zero.sdf"
            moving = Path(directory) / "moving.sdf"
            write_world(stationary)
            write_world(zero, pad_speed_m_s=0)
            self.assertEqual(stationary.read_bytes(), zero.read_bytes())
            subprocess.run(
                [sys.executable, str(ROOT / "tools/flight/scene.py"), str(moving),
                 "--pad-speed-m-s", "0.15"],
                check=True, cwd=directory,
            )
            fixed_pad = ET.parse(stationary).find(PAD_PATH)
            moving_pad = ET.parse(moving).find(PAD_PATH)
            self.assertEqual(fixed_pad.findtext("static"), "true")
            self.assertEqual(moving_pad.findtext("static"), "false")
            self.assertEqual(moving_pad.findtext("joint/parent"), "world")
            self.assertEqual(moving_pad.findtext("joint/child"), "platform")
            self.assertEqual(moving_pad.findtext("joint/axis/xyz"), "1 0 0")
            self.assertEqual(moving_pad.findtext("plugin/joint_name"),
                             moving_pad.find("joint").get("name"))
            self.assertEqual(moving_pad.findtext("plugin/initial_velocity"), "0.15")
            for child in ("pose", "link/visual[@name='marker']", "link/sensor"):
                self.assertEqual(ET.tostring(moving_pad.find(child)),
                                 ET.tostring(fixed_pad.find(child)))
            origin_z = float(moving_pad.findtext("pose").split()[2])
            collision_z = float(moving_pad.findtext("link/collision/pose").split()[2])
            thickness = float(moving_pad.findtext("link/collision/geometry/box/size").split()[2])
            self.assertAlmostEqual(origin_z + collision_z + thickness / 2, 0.020)
            self.assertGreater(origin_z + collision_z - thickness / 2, 0)

    def test_pad_speed_rejects_negative_or_nonfinite_values(self):
        for bad_speed in (-0.1, float("nan"), float("inf")):
            with self.subTest(bad_speed=bad_speed):
                with self.assertRaisesRegex(ValueError, "Pad speed must be finite and nonnegative"):
                    write_world(None, pad_speed_m_s=bad_speed)

    def test_plain_default_preserves_original_ground(self):
        with TemporaryDirectory() as directory:
            default = Path(directory) / "default.sdf"
            explicit = Path(directory) / "plain.sdf"
            write_world(default, (0.4, -0.8))
            write_world(explicit, (0.4, -0.8), ground_surface="plain", lighting="clear")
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

    def test_grass_cli_uses_existing_mesh_and_changes_only_albedo_vs_concrete(self):
        with TemporaryDirectory() as directory:
            concrete = Path(directory) / "concrete.sdf"
            grass = Path(directory) / "grass.sdf"
            write_world(concrete, ground_surface="concrete")
            subprocess.run(
                [sys.executable, str(ROOT / "tools/flight/scene.py"), str(grass),
                 "--ground-surface", "grass"],
                check=True, cwd=directory,
            )
            expected = ET.parse(concrete).getroot()
            actual = ET.parse(grass).getroot()
            albedo = f"{GROUND_VISUAL}/material/pbr/metal/albedo_map"
            uri = actual.findtext(albedo)
            self.assertEqual(uri, "model://grass_ground/materials/grass.png")
            asset = ROOT / "sim/pad" / uri.removeprefix("model://")
            self.assertTrue(asset.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            actual.find(albedo).text = expected.findtext(albedo)
            self.assertEqual(ET.tostring(expected), ET.tostring(actual))

    def test_field_cli_uses_15_meter_tiles_and_preserves_the_world(self):
        with TemporaryDirectory() as directory:
            plain = Path(directory) / "plain.sdf"
            field = Path(directory) / "field.sdf"
            write_world(plain, (0.4, -0.8))
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/flight/scene.py"), str(field),
                 "--spawn-xy", "0.4", "-0.8", "--ground-surface", "field"],
                cwd=directory, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = ET.parse(plain).getroot()
            actual = ET.parse(field).getroot()
            visual = actual.find(GROUND_VISUAL)
            material = visual.find("material/pbr/metal")
            for tag, filename in (
                ("albedo_map", "aerial_grass_rock_diff_2k.jpg"),
                ("normal_map", "aerial_grass_rock_nor_gl_2k.jpg"),
            ):
                uri = material.findtext(tag)
                self.assertEqual(uri, f"model://field_ground/materials/{filename}")
                asset = ROOT / "sim/pad" / uri.removeprefix("model://")
                self.assertTrue(asset.read_bytes().startswith(bytes.fromhex("ffd8ff")))
            uri = visual.findtext("geometry/mesh/uri")
            self.assertTrue(uri.startswith("model://"))
            mesh = ROOT / "sim/pad" / uri.removeprefix("model://")
            rows = [line.split() for line in mesh.read_text().splitlines()]
            vertices = [tuple(map(float, row[1:])) for row in rows if row and row[0] == "v"]
            texcoords = [tuple(map(float, row[1:])) for row in rows if row and row[0] == "vt"]
            self.assertEqual(vertices, [(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)])
            for index, (x, y, _) in enumerate(vertices):
                u, v = texcoords[index]
                self.assertAlmostEqual(15 * (u - texcoords[0][0]), x + 10)
                self.assertAlmostEqual(15 * (v - texcoords[0][1]), y + 10)

            ground = actual.find(GROUND_LINK)
            ground.remove(visual)
            ground.append(expected.find(GROUND_VISUAL))
            self.assertEqual(ET.tostring(expected), ET.tostring(actual))

    def test_field_snow_cli_changes_only_the_field_albedo(self):
        with TemporaryDirectory() as directory:
            field = Path(directory) / "field.sdf"
            snowy = Path(directory) / "snowy.sdf"
            write_world(field, ground_surface="field", pad_cover="snow-light")
            subprocess.run(
                [sys.executable, str(ROOT / "tools/flight/scene.py"), str(snowy),
                 "--ground-surface", "field-snow", "--pad-cover", "snow-light"],
                check=True, cwd=directory,
            )
            expected = ET.parse(field).getroot()
            actual = ET.parse(snowy).getroot()
            albedo = f"{GROUND_VISUAL}/material/pbr/metal/albedo_map"
            texture_uri = actual.findtext(albedo)
            self.assertEqual(
                texture_uri, "model://field_ground/materials/aerial_grass_rock_snow_diff_2k.jpg",
            )
            texture = ROOT / "sim/pad" / texture_uri.removeprefix("model://")
            with texture.open("rb") as stream:
                self.assertEqual(stream.read(3), bytes.fromhex("ffd8ff"))
            actual.find(albedo).text = expected.findtext(albedo)
            self.assertEqual(ET.tostring(expected), ET.tostring(actual))

    def test_overcast_cli_changes_only_lighting_across_ground_surfaces(self):
        for surface in ("plain", "grass", "field", "field-snow"):
            with self.subTest(surface=surface), TemporaryDirectory() as directory:
                clear = Path(directory) / "clear.sdf"
                overcast = Path(directory) / "overcast.sdf"
                write_world(clear, ground_surface=surface)
                subprocess.run(
                    [sys.executable, str(ROOT / "tools/flight/scene.py"), str(overcast),
                     "--ground-surface", surface, "--lighting", "overcast"],
                    check=True, cwd=directory,
                )
                expected = ET.parse(clear).getroot()
                actual = ET.parse(overcast).getroot()
                sun_path = "world/light[@name='sun']"
                ambient_path = "world/scene/ambient"
                self.assertGreater(
                    float(actual.findtext(ambient_path).split()[0]),
                    float(expected.findtext(ambient_path).split()[0]),
                )
                self.assertLess(
                    float(actual.findtext(f"{sun_path}/diffuse").split()[0]),
                    float(expected.findtext(f"{sun_path}/diffuse").split()[0]),
                )
                self.assertEqual(actual.findtext(f"{sun_path}/cast_shadows"), "false")
                world = actual.find("world")
                for path in ("world/scene", sun_path):
                    node = actual.find(path)
                    index = list(world).index(node)
                    world.remove(node)
                    world.insert(index, expected.find(path))
                self.assertEqual(ET.tostring(expected), ET.tostring(actual))

    def test_unknown_controls_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown ground surface"):
            write_world(None, ground_surface="wood")
        with self.assertRaisesRegex(ValueError, "Unknown lighting"):
            write_world(None, lighting="night")
        with self.assertRaisesRegex(ValueError, "Unknown pad cover"):
            write_world(None, pad_cover="mud")
        with self.assertRaisesRegex(ValueError, "Unknown site layout"):
            write_world(None, site_layout="park")

    def test_yard_is_opt_in_and_independent_of_surface_and_weather(self):
        with TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.sdf"
            selected = Path(directory) / "selected.sdf"
            default = Path(directory) / "default.sdf"
            scene = ROOT / "tools/flight/scene.py"
            for surface, lighting, moisture, cover in (
                ("plain", "clear", "dry", "none"),
                ("field-snow", "overcast", "wet", "snow-light"),
            ):
                with self.subTest(surface=surface):
                    write_world(default, ground_surface=surface, lighting=lighting,
                                surface_moisture=moisture, pad_cover=cover)
                    command = [
                        sys.executable, str(scene), str(baseline),
                        "--ground-surface", surface, "--lighting", lighting,
                        "--surface-moisture", moisture, "--pad-cover", cover,
                        "--site-layout", "none",
                    ]
                    subprocess.run(command, check=True, cwd=directory)
                    self.assertEqual(baseline.read_bytes(), default.read_bytes())
                    command[2] = str(selected)
                    command[-1] = "test-yard"
                    subprocess.run(command, check=True, cwd=directory)
                    tree = ET.parse(selected)
                    world = tree.find("world")
                    site = world.find("include")
                    self.assertEqual(site.findtext("uri"), "model://test_yard")
                    world.remove(site)
                    self.assertEqual(ET.tostring(tree.getroot()),
                                     ET.tostring(ET.parse(baseline).getroot()))

    def test_yard_assets_are_visual_only_and_apron_clears_the_landing_pad(self):
        models = ROOT / "sim/pad"
        yard = models / "test_yard"
        config = ET.parse(yard / "model.config")
        model = ET.parse(yard / config.findtext("sdf")).find("model")
        self.assertEqual(model.findtext("static"), "true")
        for element in ("collision", "sensor", "plugin"):
            self.assertFalse(model.findall(f".//{element}"))
        for element in ("uri", "albedo_map"):
            for asset in model.findall(f".//{element}"):
                self.assertTrue(asset.text.startswith("model://test_yard/"))
                self.assertTrue((models / asset.text.removeprefix("model://")).is_file())

        apron = model.find(".//visual[@name='pad_apron']")
        mesh_uri = apron.findtext("geometry/mesh/uri")
        mesh = models / mesh_uri.removeprefix("model://")
        vertices = [tuple(map(float, row.split()[1:])) for row in mesh.read_text().splitlines()
                    if row.startswith("v ")]
        self.assertEqual(len(vertices), 16)
        for index in range(0, len(vertices), 4):
            x, y, z = zip(*vertices[index:index + 4])
            self.assertTrue(all(0 < height < .009 for height in z))
            self.assertTrue(max(x) < PAD_X - .55 or min(x) > PAD_X + .55
                            or max(y) < PAD_Y - .55 or min(y) > PAD_Y + .55)

    def test_pad_covers_change_only_the_fixed_platform_visual(self):
        with TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.sdf"
            covered = Path(directory) / "covered.sdf"
            write_world(baseline, (0.4, -0.8), ground_surface="field", lighting="overcast")
            for cover in PAD_COVERS:
                with self.subTest(cover=cover):
                    subprocess.run(
                        [sys.executable, str(ROOT / "tools/flight/scene.py"), str(covered),
                         "--spawn-xy", "0.4", "-0.8", "--ground-surface", "field",
                         "--lighting", "overcast", "--pad-cover", cover],
                        cwd=directory, check=True,
                    )
                    if cover == "none":
                        self.assertEqual(baseline.read_bytes(), covered.read_bytes())
                        continue

                    actual = ET.parse(covered).getroot()
                    pad = actual.find(PAD_LINK)
                    visual = pad.find("visual[@name='pad_cover']")
                    self.assertEqual(visual.findtext("pose"), "0 0 0.014 0 0 0")
                    mesh_uri = visual.findtext("geometry/mesh/uri")
                    mesh = ROOT / "sim/pad" / mesh_uri.removeprefix("model://")
                    vertices = [line.split()[1:] for line in mesh.read_text().splitlines()
                                if line.startswith("v ")]
                    self.assertEqual([tuple(map(float, vertex)) for vertex in vertices],
                                     [(-0.55, -0.55, 0), (0.55, -0.55, 0),
                                      (0.55, 0.55, 0), (-0.55, 0.55, 0)])
                    texture_uri = visual.findtext("material/pbr/metal/albedo_map")
                    self.assertEqual(texture_uri, f"model://landing_pad/materials/cover_{cover}.png")
                    texture = ROOT / "sim/pad" / texture_uri.removeprefix("model://")
                    with texture.open("rb") as stream:
                        header = stream.read(26)
                    self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
                    self.assertEqual(unpack(">IIBB", header[16:]), (1100, 1100, 8, 2))
                    pad.remove(visual)
                    ET.indent(actual)
                    self.assertEqual(ET.tostring(ET.parse(baseline).getroot()), ET.tostring(actual))

    def test_explicit_zero_wind_preserves_default_world(self):
        with TemporaryDirectory() as directory:
            default = Path(directory) / "default.sdf"
            zero = Path(directory) / "zero.sdf"
            write_world(default)
            write_world(zero, wind_enu_m_s=(0.0, -0.0, 0.0))
            self.assertEqual(default.read_bytes(), zero.read_bytes())

    def test_wind_cli_couples_signed_enu_velocity_to_merged_vehicle(self):
        with TemporaryDirectory() as directory:
            windy = Path(directory) / "windy.sdf"
            subprocess.run(
                [sys.executable, str(ROOT / "tools/flight/scene.py"), str(windy),
                 "--wind-enu-m-s", "4", "0.5", "-3"],
                check=True, cwd=directory,
            )
            world = ET.parse(windy).find("world")
            self.assertEqual(world.findtext("wind/linear_velocity"), "4.0 0.5 -3.0")
            plugin = world.find("plugin[@filename='gz-sim-wind-effects-system']")
            self.assertEqual(plugin.get("name"), "gz::sim::systems::WindEffects")
            self.assertEqual(plugin.findtext("force_approximation_scaling_factor"), "0.2")
            for axis in ("horizontal/magnitude", "horizontal/direction", "vertical"):
                self.assertEqual(plugin.findtext(f"{axis}/time_for_rise"),
                                 world.findtext("physics/max_step_size"))
            vehicle = world.find("model[@name='landing_x500']")
            self.assertEqual(vehicle.findtext("include[@merge='true']/uri"), "model://x500")
            self.assertEqual(vehicle.findtext("enable_wind"), "true")
            self.assertEqual(len(world.findall(".//enable_wind")), 1)

    def test_wind_rejects_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, "three finite ENU components"):
            write_world(None, wind_enu_m_s=(0, 0, float("inf")))
