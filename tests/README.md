# Host verification

From the repository root, configure a C++20 toolchain and run the tests with CMake 3.20 or newer.

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/host
ctest --test-dir build/host --output-on-failure
./build/host/landing_demo
```

The demo uses a synthetic millisecond clock. An aligned observation at age 200 ms permits descent. At 201 ms it expires and the decision changes to Hold. A new observation at 202 ms returns the state to Align, and the next decision at 203 ms permits descent.

The `velocity_watchdog` CTest exercises the C++ adapter with a fake monotonic clock and a periodic sender. It checks that an expired observation or stalled decision producer replaces motion with a zero velocity and that loss of Offboard, arming or link validity suppresses outgoing commands. The embedding application supplies current control status and a bounded transport callback. The PX4 trial uses its Python MAVLink transport and watchdog.

To check the flight harness and the landing evaluator separately on the host, run:

```sh
python -B -m unittest discover -s tools/flight -p 'test_*.py'
python -B -m unittest discover -s tests -p 'test_*.py'
```

To test the image-to-observation path, use a Python environment with NumPy and OpenCV exposing `cv2.aruco.ArucoDetector`. The test renders markers in memory and checks detection, signed metric offsets, rejection conditions and agreement between the pad geometry and its texture.

```sh
python -B -m unittest discover -s vision -v
```

For a camera-guided flight and an independent touchdown score from PX4 and Gazebo, follow the [SITL trial instructions](../tools/sitl/README.md). For paired synthetic-image comparisons and model export, see the [perception benchmark](../tools/benchmark/README.md).
