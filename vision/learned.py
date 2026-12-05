"""CPU corner detector for a single learned target ArUco ID."""

from hashlib import sha256
import json
from pathlib import Path
import torch
from torch import nn

from vision.learned_runtime import INPUT_SIZE, LearnedDetector
from vision.observation import Observer


class CornerNet(nn.Module):
    """Predict one spatial heatmap per ordered corner and a target-presence logit."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, dilation=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, dilation=4, padding=4),
            nn.ReLU(),
        )
        self.corners = nn.Conv2d(24, 4, 1)
        self.presence = nn.Linear(48, 1)

    def forward(self, pixels):
        features = self.features(pixels)
        pooled = torch.cat((features.mean(dim=(2, 3)), features.amax(dim=(2, 3))), dim=1)
        return self.corners(features), self.presence(pooled).squeeze(1)


def export_model(model, path, marker_id, *, export_onnx=False):
    """Save weights, target ID and optional identical OpenCV DNN model."""
    payload = {"schema": 1, "marker_id": marker_id, "weights": model.state_dict()}
    if export_onnx:
        onnx_path = path.with_suffix(".onnx")
        torch.onnx.export(
            model, torch.zeros(1, 1, *INPUT_SIZE[::-1]), onnx_path,
            input_names=["pixels"], output_names=["corners", "presence"], opset_version=13,
        )
        metadata = {"schema": 1, "marker_id": marker_id,
                    "onnx_sha256": sha256(onnx_path.read_bytes()).hexdigest()}
        onnx_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    torch.save(payload, path)


class LearnedObserver(Observer):
    def __init__(self, config, checkpoint_path: Path, confidence_threshold=0.5):
        checkpoint_path = Path(checkpoint_path)
        super().__init__(config)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if payload["schema"] != 1 or payload["marker_id"] != self.marker_id:
            raise ValueError("checkpoint schema or marker ID does not match configuration")
        model = CornerNet().eval()
        model.load_state_dict(payload["weights"])
        self.detector = LearnedDetector(TorchEager(model), self.marker_id, confidence_threshold)


class TorchEager:
    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def __call__(self, pixels):
        heatmaps, confidence = self.model(torch.from_numpy(pixels))
        return heatmaps.numpy(), confidence.numpy()
