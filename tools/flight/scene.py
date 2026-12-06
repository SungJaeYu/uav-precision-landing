"""Generate the flight world from the project marker and camera fixture."""

import argparse
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

from geometry import CAMERA_MOUNT_DOWN_M
from pad_motion import DISTANCE_RAMP_PROFILE, INITIAL_SPEED_M_S


ROOT = Path(__file__).resolve().parents[2]
WORLD = "landing_flight"
CAMERA_TOPIC = "/landing_flight/camera"
VEHICLE = "landing_x500"
PAD_MODEL = "evaluation_pad"
PAD_SLIDE_JOINT = "east_slide"
PAD_X = 0.48
PAD_Y = 0.32
FIELD_ALBEDOS = {
    "field": "aerial_grass_rock_diff_2k.jpg",
    "field-snow": "aerial_grass_rock_snow_diff_2k.jpg",
}
GROUND_SURFACES = ("plain", "concrete", "grass", *FIELD_ALBEDOS)
LIGHTING = ("clear", "overcast")
SITE_LAYOUTS = ("none", "test-yard")
PAD_COVER_ROUGHNESS = {
    "wet": 0.20, "snow": 0.93, "snow-light": 0.93, "snow-full": 0.93, "leaves": 0.85,
}
PAD_COVERS = ("none", *PAD_COVER_ROUGHNESS)
PHYSICS_STEP_S = 0.004
WIND_FORCE_SCALE_S_INV = 0.2
PAD_CONTACT_TOPIC = (
    f"/world/{WORLD}/model/{PAD_MODEL}/link/platform/sensor/platform_contact/contact"
)


def wet_material(material):
    # Optical approximation of a darker, smoother wet surface.
    for color_name in ("ambient", "diffuse"):
        color = material.find(color_name)
        red, green, blue, alpha = map(float, color.text.split())
        color.text = " ".join(f"{v:g}" for v in (0.62 * red, 0.62 * green, 0.62 * blue, alpha))
    ET.SubElement(material, "specular").text = "0.45 0.45 0.45 1"
    metal = material.find("pbr/metal")
    if metal is None:
        metal = ET.SubElement(ET.SubElement(material, "pbr"), "metal")
        ET.SubElement(metal, "metalness").text = "0"
        ET.SubElement(metal, "roughness")
    metal.find("roughness").text = "0.18"


def pad_cover_visual(pad_cover):
    roughness = PAD_COVER_ROUGHNESS[pad_cover]
    # A top-face visual sits 2 mm above the marker mesh. It shares the
    # platform's frame and adds no collision or contact geometry.
    return ET.fromstring(f"""
    <visual name="pad_cover">
      <pose>0 0 0.014 0 0 0</pose>
      <cast_shadows>false</cast_shadows>
      <geometry>
        <mesh><uri>model://landing_pad/meshes/platform_top.obj</uri></mesh>
      </geometry>
      <material>
        <ambient>1 1 1 1</ambient>
        <diffuse>1 1 1 1</diffuse>
        <pbr>
          <metal>
            <albedo_map>model://landing_pad/materials/cover_{pad_cover}.png</albedo_map>
            <roughness>{roughness:g}</roughness>
            <metalness>0</metalness>
          </metal>
        </pbr>
      </material>
    </visual>
    """)


def write_world(path, spawn_xy=(0, 0), ground_surface="plain", lighting="clear",
                wind_enu_m_s=(0, 0, 0), surface_moisture="dry", pad_cover="none",
                site_layout="none", pad_speed_m_s=0, pad_profile="constant"):
    if not isfinite(pad_speed_m_s) or pad_speed_m_s < 0:
        raise ValueError("Pad speed must be finite and nonnegative")
    if pad_profile not in ("constant", DISTANCE_RAMP_PROFILE):
        raise ValueError(f"Unknown pad profile: {pad_profile}")
    if pad_profile == DISTANCE_RAMP_PROFILE and pad_speed_m_s != INITIAL_SPEED_M_S:
        raise ValueError(f"{pad_profile} requires --pad-speed-m-s {INITIAL_SPEED_M_S}")
    if site_layout not in SITE_LAYOUTS:
        raise ValueError(f"Unknown site layout: {site_layout}")
    if pad_cover not in PAD_COVERS:
        raise ValueError(f"Unknown pad cover: {pad_cover}")
    if surface_moisture not in ("dry", "wet"):
        raise ValueError(f"Unknown surface moisture: {surface_moisture}")
    if ground_surface not in GROUND_SURFACES:
        raise ValueError(f"Unknown ground surface: {ground_surface}")
    if lighting not in LIGHTING:
        raise ValueError(f"Unknown lighting: {lighting}")
    if len(wind_enu_m_s) != 3 or not all(map(isfinite, wind_enu_m_s)):
        raise ValueError("Wind must contain three finite ENU components")
    x, y = spawn_xy
    tree = ET.parse(ROOT / "sim/pad/observation.sdf")
    world = tree.getroot().find("world")
    world.set("name", WORLD)
    if lighting == "overcast":
        world.find("scene/ambient").text = "0.85 0.86 0.90 1"
        world.find("scene/background").text = "0.62 0.65 0.69 1"
        sun = world.find("light[@name='sun']")
        sun.find("diffuse").text = "0.32 0.34 0.38 1"
        ET.SubElement(sun, "specular").text = "0.08 0.08 0.09 1"
        ET.SubElement(sun, "cast_shadows").text = "false"
    if ground_surface != "plain":
        albedo = f"{ground_surface}_ground/materials/{ground_surface}.png"
        mesh = "concrete_ground/meshes/surface.obj"
        if ground_surface in FIELD_ALBEDOS:
            mesh = "field_ground/meshes/surface.obj"
            albedo = f"field_ground/materials/{FIELD_ALBEDOS[ground_surface]}"
        ground_link = world.find("model[@name='ground']/link")
        ground_link.remove(ground_link.find("visual[@name='ground']"))
        ground_visual = ET.fromstring(f"""
        <visual name="ground">
          <geometry>
            <mesh><uri>model://{mesh}</uri></mesh>
          </geometry>
          <material>
            <ambient>1 1 1 1</ambient>
            <diffuse>1 1 1 1</diffuse>
            <pbr>
              <metal>
                <albedo_map>model://{albedo}</albedo_map>
                <roughness>1</roughness>
                <metalness>0</metalness>
              </metal>
            </pbr>
          </material>
        </visual>
        """)
        if ground_surface in FIELD_ALBEDOS:
            material = ground_visual.find("material/pbr/metal")
            normal = ET.SubElement(material, "normal_map", {"type": "tangent"})
            normal.text = "model://field_ground/materials/aerial_grass_rock_nor_gl_2k.jpg"
        ground_link.append(ground_visual)
    physics = ET.Element("physics", {"name": "physics", "type": "ignored"})
    ET.SubElement(physics, "max_step_size").text = str(PHYSICS_STEP_S)
    ET.SubElement(physics, "real_time_factor").text = "1"
    world.insert(0, physics)
    for filename, name in (
        ("user-commands", "UserCommands"),
        ("imu", "Imu"),
        ("air-pressure", "AirPressure"),
        ("air-speed", "AirSpeed"),
        ("apply-link-wrench", "ApplyLinkWrench"),
        ("navsat", "NavSat"),
        ("magnetometer", "Magnetometer"),
        ("contact", "Contact"),
    ):
        ET.SubElement(world, "plugin", {
            "filename": f"gz-sim-{filename}-system",
            "name": f"gz::sim::systems::{name}",
        })
    ET.SubElement(world, "gravity").text = "0 0 -9.8"
    ET.SubElement(world, "magnetic_field").text = "6e-06 2.3e-05 -4.2e-05"
    ET.SubElement(world, "atmosphere", {"type": "adiabatic"})
    world.append(ET.fromstring("""
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>0</elevation>
    </spherical_coordinates>
    """))

    world.remove(world.find("include"))

    surface = ET.fromstring(f"""
    <model name="{PAD_MODEL}">
      <static>true</static>
      <pose>{PAD_X} {PAD_Y} 0.009 0 0 0</pose>
      <link name="platform">
        <collision name="surface">
          <geometry><box><size>1.1 1.1 0.022</size></box></geometry>
        </collision>
        <visual name="surface">
          <geometry><box><size>1.1 1.1 0.020</size></box></geometry>
          <material><ambient>0.65 0.65 0.65 1</ambient><diffuse>0.65 0.65 0.65 1</diffuse></material>
        </visual>
        <sensor name="platform_contact" type="contact">
          <always_on>true</always_on>
          <update_rate>50</update_rate>
          <contact><collision>surface</collision></contact>
        </sensor>
      </link>
    </model>""")
    marker_model = ET.parse(ROOT / "sim/pad/landing_pad/model.sdf")
    marker_visual = marker_model.getroot().find("model/link/visual[@name='marker']")
    # The marker mesh sits just above the platform's single collision surface.
    marker_visual.find("pose").text = "0 0 0.012 0 0 0"
    surface.find("link").append(marker_visual)
    if surface_moisture == "wet":
        wet_material(world.find("model[@name='ground']/link/visual/material"))
        for material in surface.findall("link/visual/material"):
            wet_material(material)
    if pad_cover != "none":
        surface.find("link").append(pad_cover_visual(pad_cover))
    if pad_speed_m_s > 0:
        surface.find("static").text = "false"
        collision = surface.find("link/collision")
        # Keep the landing face at z=0.020 m while giving the underside
        # clearance above the ground plane throughout the slide.
        ET.SubElement(collision, "pose").text = "0 0 0.002 0 0 0"
        collision.find("geometry/box/size").text = "1.1 1.1 0.018"
        surface.append(ET.fromstring(f"""
        <joint name="{PAD_SLIDE_JOINT}" type="prismatic">
          <parent>world</parent>
          <child>platform</child>
          <axis><xyz>1 0 0</xyz></axis>
        </joint>
        """))
        surface.append(ET.fromstring(f"""
        <plugin filename="gz-sim-joint-controller-system"
                name="gz::sim::systems::JointController">
          <joint_name>{PAD_SLIDE_JOINT}</joint_name>
          <initial_velocity>{pad_speed_m_s}</initial_velocity>
        </plugin>
        """))
    world.append(surface)
    if site_layout == "test-yard":
        site = ET.SubElement(world, "include")
        ET.SubElement(site, "uri").text = "model://test_yard"

    fixture = world.find("model[@name='downward_camera']")
    camera = fixture.find("link/sensor")
    camera.insert(0, ET.Element("pose"))
    camera.find("pose").text = f"0 0 {-CAMERA_MOUNT_DOWN_M} 0 1.5707963267948966 0"
    camera.find("topic").text = CAMERA_TOPIC
    camera.find("update_rate").text = "20"
    camera.find("camera").remove(camera.find("camera/save"))
    camera.find("camera/clip/near").text = "0.03"
    world.remove(fixture)

    vehicle = ET.fromstring(f"""
    <model name="{VEHICLE}">
      <pose>{x:g} {y:g} 0.30 0 0 0</pose>
      <include merge="true"><uri>model://x500</uri></include>
      <link name="landing_camera">
        <pose relative_to="base_link">0 0 0 0 0 0</pose>
        <inertial><mass>0.001</mass><inertia>
          <ixx>0.00001</ixx><iyy>0.00001</iyy><izz>0.00001</izz>
        </inertia></inertial>
      </link>
      <joint name="camera_mount" type="fixed">
        <parent>base_link</parent><child>landing_camera</child>
      </joint>
    </model>""")
    vehicle.find("link").append(camera)
    if any(wind_enu_m_s):
        wind = ET.SubElement(world, "wind")
        ET.SubElement(wind, "linear_velocity").text = " ".join(
            str(component) for component in wind_enu_m_s
        )
        plugin = ET.SubElement(world, "plugin", {
            "filename": "gz-sim-wind-effects-system",
            "name": "gz::sim::systems::WindEffects",
        })
        ET.SubElement(plugin, "force_approximation_scaling_factor").text = str(
            WIND_FORCE_SCALE_S_INV
        )
        # The filter gain is dt / time_for_rise. A one-step rise gives
        # the configured velocity from the first advancing physics step.
        horizontal = ET.SubElement(plugin, "horizontal")
        for axis in ("magnitude", "direction"):
            ET.SubElement(ET.SubElement(horizontal, axis), "time_for_rise").text = str(
                PHYSICS_STEP_S
            )
        vertical = ET.SubElement(plugin, "vertical")
        ET.SubElement(vertical, "time_for_rise").text = str(PHYSICS_STEP_S)
        # Gazebo inherits model wind mode on the links in the merged model.
        ET.SubElement(vehicle, "enable_wind").text = "true"
    world.append(vehicle)
    ET.indent(tree)
    tree.write(path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spawn-xy", type=float, nargs=2, default=(0, 0),
                        metavar=("EAST_M", "NORTH_M"))
    parser.add_argument("--ground-surface", choices=GROUND_SURFACES, default="plain")
    parser.add_argument("--lighting", choices=LIGHTING, default="clear")
    parser.add_argument("--surface-moisture", choices=("dry", "wet"), default="dry")
    parser.add_argument("--pad-cover", choices=PAD_COVERS, default="none")
    parser.add_argument("--site-layout", choices=SITE_LAYOUTS, default="none")
    parser.add_argument("--pad-profile", choices=("constant", DISTANCE_RAMP_PROFILE),
                        default="constant", help="eastward motion profile")
    parser.add_argument("--pad-speed-m-s", type=float, default=0,
                        help="eastbound pad speed in m/s (default: stationary)")
    parser.add_argument("--wind-enu-m-s", type=float, nargs=3, default=(0, 0, 0),
                        metavar=("EAST", "NORTH", "UP"))
    args = parser.parse_args()
    if not all(map(isfinite, args.spawn_xy)):
        parser.error("--spawn-xy must contain finite coordinates")
    if not all(map(isfinite, args.wind_enu_m_s)):
        parser.error("--wind-enu-m-s must contain finite components")
    if not isfinite(args.pad_speed_m_s) or args.pad_speed_m_s < 0:
        parser.error("--pad-speed-m-s must be finite and nonnegative")
    if args.pad_profile == DISTANCE_RAMP_PROFILE and args.pad_speed_m_s != INITIAL_SPEED_M_S:
        parser.error(f"{args.pad_profile} requires --pad-speed-m-s {INITIAL_SPEED_M_S}")
    write_world(args.output, args.spawn_xy, ground_surface=args.ground_surface,
                lighting=args.lighting, wind_enu_m_s=args.wind_enu_m_s,
                surface_moisture=args.surface_moisture, pad_cover=args.pad_cover,
                site_layout=args.site_layout, pad_speed_m_s=args.pad_speed_m_s,
                pad_profile=args.pad_profile)
