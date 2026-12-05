# Synthetic perception benchmark

Run from the repository root with Python, NumPy, OpenCV with ArUco, PyTorch and ONNX installed. The recorded run used Python 3.11, OpenCV 4.8.0 and PyTorch 2.7.0 on macOS arm64. Both PyTorch and OpenCV used one CPU thread.

```sh
python -B -m unittest tools.benchmark.test_perception
python -B -m tools.benchmark.perception \
  --camera sim/pad/camera.json \
  --training-episodes 160 --eval-episodes 40 --epochs 20 --seed 7 \
  --threshold 0.5 --budget-ms 50 \
  --checkpoint /tmp/uav-corners.pt --report /tmp/uav-perception.json
```

The benchmark trains on 160 synthetic camera episodes and evaluates 40 disjoint episodes. Each episode has five views of a stationary pad under a clear, dim, partially occluded, absent-marker, or wrong-ID condition. It projects the marker corners with the calibrated camera and keeps the exact projection and offset as labels. ArUco, eager PyTorch, and ONNX run on the same grayscale images and use the same four-point pose estimator and reprojection gates. Learned corner predictions are refined against the source image with OpenCV subpixel refinement.

The benchmark warms each backend and rotates their invocation order across frames. Timing covers the observation call, including preprocessing, detector execution and pose validation. It excludes camera transport, queuing, model load, and flight control. The 50 ms budget corresponds to a 20 Hz camera. The report records perception rejections and measured budget overruns separately.

## Recorded result

Measured on 200 held-out synthetic frames. The JSON report captures scenario counts, rejection reasons, and latency percentiles. [Machine-readable report](results-synthetic.json)

| Backend | Clear accepted / 40 | Dim accepted / 40 | Partial occlusion accepted / 40 | False accepts / 80 | Median accepted position error | Observe p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| ArUco | 40 | 40 | 7 | 0 | 0.0234 m | 2.01 / 2.30 ms |
| Learned, PyTorch eager | 38 | 37 | 17 | 0 | 0.0238 m | 3.88 / 4.39 ms |
| Learned, ONNX with OpenCV DNN | 38 | 37 | 17 | 0 | 0.0238 m | 2.75 / 3.06 ms |

All backends stayed below the 50 ms per-frame budget in this run. Of the 120 frames with a target present, ArUco rejected 33 and the learned backends rejected 28. The learned backend gained ten accepted views under partial occlusion and lost five across clear and dim views.

The eager profile put forward inference at 2.25 ms median and preprocessing at 1.53 ms. Exporting the same weights to ONNX and running them with OpenCV DNN brought median forward inference to 1.10 ms and median observation time down 29%. All 200 observation records agreed between the two learned runtimes.

This evaluation covers synthetic optics, marker appearance and perturbations from the renderer. Camera transport, Gazebo appearance, controller stability and touchdown outcomes require a separate matched flight evaluation.

## Observer API

```python
from vision.learned_runtime import OnnxObserver

observer = OnnxObserver(camera_config, "/tmp/uav-corners.onnx")
observation = observer.observe(image, frame)
```

Deploy only the `.onnx` file and sibling JSON manifest. The runtime uses OpenCV and NumPy and verifies the ONNX digest and marker ID against the manifest. The eager training backend loads the separate PyTorch checkpoint. Both require detector confidence of at least 0.5 by default before ordered corners enter the shared pose estimator. A rerun over the same 200 held-out frames after separating the runtime produced identical eager and OpenCV observation records, with median observe latency of 4.20 ms and 2.88 ms respectively.

## Gazebo-like synthetic training and independent camera replay

The Gazebo-like variant draws the 1.1 m platform separately, uses the marker texture proportions from the world, and projects a range of poses around the nominal vehicle-camera and marker orientation. It varies distance, position, contrast, noise and blur. This renderer has no access to flight images. The original renderer and weights remain the baseline.

```sh
mkdir -p build/benchmark
python -B -m tools.benchmark.perception \
  --scene gazebo-like --training-episodes 112 --eval-episodes 30 --epochs 14 --seed 13 \
  --checkpoint build/benchmark/uav-corners-gazebo-like.pt \
  --report build/benchmark/gazebo-like-synthetic.json
python -B -m tools.benchmark.replay \
  --archive build/sitl-evidence/flight05 \
  --model build/benchmark/uav-corners.onnx \
  --model build/benchmark/uav-corners-gazebo-like.onnx \
  --report build/benchmark/flight05-paired-replay.json
```

The packaged ONNX model and JSON manifest are under `vision/models/`. Use
`vision/models/uav-corners-gazebo-like.onnx` for inference from a clean checkout.
Training outputs remain under `build/benchmark/`.

The replay uses the archived attitude for camera alignment and applies both backends to the same saved guidance images. Its timings include observation processing and exclude disk reads and control. Pose disagreement against ArUco is a consistency measurement. An archived flight replays camera frames along the original controller's trajectory, so its replay cannot establish what another backend's trajectory or touchdown would be.

The Gazebo-like model accepted all 27 archived guidance images from flight05. ArUco also accepted all 27, and the original learned model accepted nine. The candidate and ArUco had a median position disagreement of 0.79 mm on the 27 paired observations. Replay wall-time measurements were taken under concurrent host load and exhibited large spikes across all backends.

On a separate 150-frame synthetic holdout, the candidate accepted 57 of 90 target-present images and rejected all 60 absent-marker or wrong-ID images. Its eager and OpenCV DNN observation records agreed on every frame. OpenCV DNN observation p95 was 8.23 ms and all 150 frames stayed within the 50 ms processing budget on this host run.
