"""Create the ArUco pad albedo texture used by model.sdf."""

import json
from pathlib import Path

import cv2

pad_directory = Path(__file__).resolve().parent
config = json.loads((pad_directory / "camera.json").read_text())
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker = cv2.aruco.generateImageMarker(dictionary, config["marker_id"], 600)
texture = cv2.copyMakeBorder(marker, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
destination = pad_directory / "landing_pad/materials/aruco.png"
if not cv2.imwrite(str(destination), texture):
    raise SystemExit(f"could not write {destination}")
