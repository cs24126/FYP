# xArm 6 + Intel RealSense D435 — Robotics & Vision FYP

A collection of runnable Python tutorials for the **UFACTORY xArm 6** manipulator and the **Intel RealSense D435** depth camera. The examples cover joint and Cartesian motion, vacuum suction control, pick-and-place, depth measurement, eye-to-hand calibration, vision-guided grasping, and real-time hand following.

All scripts fall back to a built-in mock simulator when the robot is unreachable, so most demos can be tested offline.

## Features

- Joint-space and Cartesian control for the xArm 6
- UFACTORY vacuum suction gripper control
- Pick-and-place state machine with approach/retreat heights
- RealSense D435 + OpenCV depth measurement
- Camera-to-robot coordinate transformation
- Vision-guided pick-and-place
- Real-time hand following with MediaPipe Hands
- Workspace safety limits and automatic mock fallback

## Repository Structure

| File | Description |
| :--- | :--- |
| `requirements.txt` | Python dependencies |
| `config.py` | Robot IP, workspace limits, speeds, and joint presets |
| `robot_utils.py` | Connection, initialization, safety checks, and shutdown helpers |
| `mock_xarm.py` | Mock `XArmAPI` simulator for offline development |
| `01_test_connection.py` | Network, firmware, joint, and TCP telemetry check |
| `02_joint_control.py` | Joint-space positioning and homing |
| `03_cartesian_control.py` | Cartesian linear motion and relative offsets |
| `04_gripper_control.py` | UFACTORY vacuum suction gripper control |
| `05_pick_and_place.py` | Suction-based pick-and-place pipeline |
| `06_realsense_depth_measurement.py` | RealSense + OpenCV square detection and depth measurement |
| `07_vision_guided_pick_and_place.py` | Camera-to-robot transform and autonomous suction pick-and-place |
| `08_hand_following.py` | Real-time hand tracking and constant-height following |

## Requirements

- Python 3.8+
- UFACTORY xArm 6 (optional; the mock simulator is used otherwise)
- Intel RealSense D435 on a USB 3.0 port (for the vision demos)

Install dependencies:

```powershell
pip install -r requirements.txt
```

Dependencies include `xarm-python-sdk`, `pyrealsense2`, `opencv-python`, `numpy`, and `mediapipe`.

## Quick Start

### 1. Offline / mock mode

Run any demo without a robot:

```powershell
python 01_test_connection.py
python 05_pick_and_place.py
python 07_vision_guided_pick_and_place.py
```

To force the mock simulator without attempting a hardware connection, set:

```python
# config.py
USE_MOCK = True
```

### 2. Hardware mode

Connect the PC to the xArm control box and verify the network link:

```powershell
ping 192.168.1.185
```

Then run a demo:

```powershell
python 01_test_connection.py
```

The default robot IP is `192.168.1.185`. Override it with the `XARM_IP` environment variable:

```powershell
$env:XARM_IP = "192.168.1.185"
```

The PC must be on the same subnet, for example `192.168.1.100` with subnet mask `255.255.255.0`.

## Robot Initialization

Every demo uses `connect_robot()` from `robot_utils.py`, which performs the required handshake:

```python
arm.clean_error()
arm.clean_warn()
arm.motion_enable(True)
arm.set_mode(0)   # Position control mode
arm.set_state(0)  # Motion ready state
```

`connect_robot()` first tries the real SDK with a 2-second timeout, then silently falls back to `MockXArmAPI`. If `xarm-python-sdk` is not installed, the mock is used automatically.

Motions should always be sent with `wait=True` unless a continuous tracking loop explicitly needs asynchronous commands.

## Vacuum Suction Gripper

The pick-and-place demos use the **UFACTORY vacuum suction gripper** through the controller's digital pneumatic I/O.

```python
# Pick / hold
arm.set_vacuum_gripper(on=True, wait=True)

# Release
arm.set_vacuum_gripper(on=False, wait=True)

# Read state (1 = ON, 0 = OFF)
code, state = arm.get_vacuum_gripper()
```

Run the dedicated suction test:

```powershell
python 04_gripper_control.py
```

The pick-and-place examples (`05` and `07`) use the same API in place of a parallel jaw gripper.

## RealSense Depth Measurement

`06_realsense_depth_measurement.py` streams aligned RGB and depth frames from the D435 and detects square objects using:

1. Grayscale and Gaussian blur
2. Canny edge detection
3. Morphological dilation
4. External contour extraction
5. Polygon approximation with four vertices
6. Convexity and aspect-ratio filtering

Depth is sampled from a median-filtered window around the object centroid, then deprojected into 3D camera coordinates:

```python
point_3d = rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], depth_m)
```

Run it with a D435 connected:

```powershell
python 06_realsense_depth_measurement.py
```

Press `q` or `ESC` to exit. The script requires a USB 3.0 connection.

## Eye-to-Hand Calibration

`07_vision_guided_pick_and_place.py` converts camera coordinates into robot base coordinates:

```text
P_robot = R_CAM_TO_BASE * P_camera + T_CAM_TO_BASE
```

The values of `R_CAM_TO_BASE` and `T_CAM_TO_BASE` in the script are **placeholders**, not measured calibration data. Replace them with your own measured transform before running on real hardware.

The demo also uses a hardcoded camera detection point, so it can run without a live camera.

## Hand Following

`08_hand_following.py` combines MediaPipe Hands with RealSense depth:

- Detects the palm center in the color image
- Reads the median depth around the palm
- Deprojects the pixel to a 3D camera point
- Transforms the point to robot base coordinates
- Moves the TCP to stay a fixed height above the hand

Behavior:

- Initial hover: **500 mm above the first detected hand**
- Tracking height: **200 mm above the hand**
- Speed is halved when the target is within **50 mm** of any workspace limit
- Targets are clamped to `config.WORKSPACE_LIMITS`

Run it with a D435 and robot connected:

```powershell
python 08_hand_following.py
```

Use the same camera-to-robot calibration values as in `07`; the placeholders will produce inaccurate tracking.

## Safety

- Keep the physical **Emergency Stop** button within reach whenever hardware is connected.
- Set `USE_MOCK = True` or disconnect the robot while testing new trajectories.
- Verify all Cartesian targets with `is_within_limits()` before sending them.
- Never descend below `z_min = 60 mm`.
- Keep `wait=True` on discrete motion commands so the script does not queue commands faster than the robot can execute them.
- Verify the camera-to-robot calibration before running vision-guided or hand-following demos.

## Troubleshooting

| Problem | Check |
| :--- | :--- |
| Robot not found | `ping 192.168.1.185`, confirm the PC is on `192.168.1.0/24`, check `XARM_IP` |
| Script runs but robot does not move | Check the console for `SIMULATOR/MOCK mode`; the hardware connection probably failed |
| RealSense not detected | Use a USB 3.0 port and test the camera in Intel RealSense Viewer |
| MediaPipe import error | Run `pip install -r requirements.txt` |
| `module 'mediapipe' has no attribute 'solutions'` | `08` tries all known MediaPipe import paths; if it persists, check for a local `mediapipe` file/folder shadowing the package |
| Depth reads zero | Avoid reflective/dark surfaces and keep the hand within 0.3–2.0 m |
| Safety abort in `03_cartesian_control.py` | Its target `(35, 0, 25)` is outside the configured limits; update the coordinates before running |

## Notes

- Units are degrees and millimeters (`IS_RADIAN = False`).
- `get_position()` and `set_position()` use `[x, y, z, roll, pitch, yaw]`.
- A tool pointing straight down is `(180, 0, 0)`.
- The mock simulator implements only a subset of the real SDK. Guard optional calls with `hasattr` when adding new SDK methods.
