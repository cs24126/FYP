# xArm 6 + Intel RealSense D435i — Robotics & Vision FYP

A collection of runnable Python tutorials for the **UFACTORY xArm 6** manipulator and the **Intel RealSense D435i** depth camera. The examples cover joint and Cartesian motion, vacuum suction control, pick-and-place, depth measurement, eye-in-hand calibration, vision-guided grasping, and real-time hand following.

Most robot demos fall back to a built-in mock simulator when the robot is unreachable. `09` and `08`'s first-run visual-servo calibration require a real xArm; `08` also requires the D435i and a stationary visible hand during its small probe moves.

## Features

- Joint-space and Cartesian control for the xArm 6
- UFACTORY vacuum suction gripper control
- Pick-and-place state machine with approach/retreat heights
- RealSense D435i + OpenCV depth measurement
- Camera-to-robot coordinate transformation
- Live square detection with RGB + depth feedback in `07`
- Vision-guided suction pick-and-place
- Real-time hand following with the MediaPipe Tasks `HandLandmarker`
- Workspace safety limits and automatic mock fallback

## Repository Structure

| File | Description |
| :--- | :--- |
| `requirements.txt` | Python dependencies |
| `config.py` | Robot IP, workspace limits, speeds, and joint presets |
| `robot_utils.py` | Connection, initialization, safety checks, and shutdown helpers |
| `camera_calibration.py` | Loads/validates the shared `camera_calibration.json` |
| `mock_xarm.py` | Mock `XArmAPI` simulator for offline development |
| `01_test_connection.py` | Network, firmware, joint, and TCP telemetry check |
| `02_joint_control.py` | Joint-space positioning and homing |
| `03_cartesian_control.py` | Cartesian linear motion and relative offsets |
| `04_gripper_control.py` | UFACTORY vacuum suction gripper control |
| `05_pick_and_place.py` | Suction-based pick-and-place pipeline |
| `06_realsense_depth_measurement.py` | RealSense + OpenCV square detection and depth measurement |
| `07_vision_guided_pick_and_place.py` | Live square detection, camera feedback, and autonomous suction pick-and-place |
| `08_hand_following.py` | Real-time hand tracking and constant-height following (MediaPipe Tasks backend) |
| `09_eye_in_hand_calibration.py` | Interactive checkerboard eye-in-hand calibration |
| `10_vision_guided_pick_and_place_servo.py` | White-cube pick-and-place using visual servoing and the xArm 6 vacuum gripper |
| `11_tennis_ball_tracking.py` | Predictive horizontal tennis-ball centering |

## Requirements

- Python 3.8+
- UFACTORY xArm 6 (optional; the mock simulator is used otherwise)
- Intel RealSense D435i on a USB 3.0 port (for the vision demos)

Install dependencies:

```powershell
pip install -r requirements.txt
```

Dependencies include `xarm-python-sdk`, `pyrealsense2`, `opencv-python`, `numpy`, and `mediapipe`.

## Quick Start

### 1. Offline / mock mode

Run non-calibration demos without a robot:

```powershell
python 01_test_connection.py
python 05_pick_and_place.py
$env:USE_LIVE_CAMERA = "0"
python 07_vision_guided_pick_and_place.py
```

For `07`, calibrate the camera-to-TCP transform first:

```powershell
python 09_eye_in_hand_calibration.py
```

`08` does not use `09`. On its first run, follow the prompt to measure and save a local visual-servo configuration; later runs reuse `hand_following_config.json`.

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

Set `USE_MOCK = False` in `config.py` for hardware. Clear the path to the ready pose before starting any robot demo, including the connection check.

```powershell
python 01_test_connection.py
```

The default robot IP is `192.168.1.185`. Override it with the `XARM_IP` environment variable:

```powershell
$env:XARM_IP = "192.168.1.185"
```

The PC must be on the same subnet, for example `192.168.1.100` with subnet mask `255.255.255.0`.

## Robot Initialization

Every robot demo uses `connect_robot()` from `robot_utils.py`, which performs the required handshake:

```python
arm.clean_error()
arm.clean_warn()
arm.motion_enable(True)
arm.set_mode(0)   # Position control mode
arm.set_state(0)  # Motion ready state
arm.set_servo_angle(angle=JOINT_READY_POSE, speed=DEFAULT_JOINT_SPEED,
                    mvacc=DEFAULT_JOINT_ACC, is_radian=False, wait=True)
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

`06_realsense_depth_measurement.py` streams aligned RGB and depth frames from the D435i and detects square objects using:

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

Run it with a D435i connected:

```powershell
python 06_realsense_depth_measurement.py
```

Press `q` or `ESC` to exit. The script requires a USB 3.0 connection.

## Eye-in-Hand Calibration

Both `07_vision_guided_pick_and_place.py` and `08_hand_following.py` use an **eye-in-hand** camera mounted on the robot/gripper. They read the current TCP pose from `arm.get_position()` and apply:

```text
P_tcp  = R_TCP_CAM * P_camera + T_TCP_CAM
P_base = R_base_tcp * P_tcp + T_base_tcp
```

`09_eye_in_hand_calibration.py` estimates `R_TCP_CAM` and `T_TCP_CAM` from a stationary checkerboard and varied robot TCP poses, then saves them to `camera_calibration.json`. `07` requires that confirmed calibration. `08` is independent of `09`: it measures its own pixel-to-motion Jacobian and camera viewing ray, then saves them to `hand_following_config.json`. It also uses the known camera mount translation `[80, 0, 100]` mm from `config.py`.

Recommended checkerboard: **9 x 6 inner corners**, with **25 mm square sides**. The printed board is 10 x 7 squares, about 250 x 175 mm overall. Measure the actual square side accurately. Fix the board to the table/base, keep it stationary, and capture at least 10 poses, preferably 15-20, with varied TCP rotations. The prompt recommends starting about 0.4-0.7 m from the camera; also move the board across the image, including off-center areas.

Run `09`, manually jog the arm to each pose, press `C` to capture, and press `Q` to solve. Use `R` if the highlighted board-origin corner needs its ordering reversed to match the physical marked corner. The script reports a fixed-board consistency RMS and only marks the result confirmed after the explicit `CONFIRM` prompt and an acceptable RMS.

The RealSense D435i provides live stream intrinsics and depth; no separate depth calibration is needed by `08`. `06` aligns depth to color and uses `rs2_deproject_pixel_to_point()` with live color intrinsics. Do not add a separate FOV scaling factor. `06` compares its live color-stream intrinsics with the saved file but continues using live sensor intrinsics; `07` uses the saved camera-to-TCP transform.

`TOOL_OFFSET_XY` separately compensates for a suction nozzle that is offset from the TCP.

By default, `07` streams the D435, detects a square, and shows combined RGB + depth feedback. It waits for a stable detection before moving. Its approach speed ramps from 25 mm/s near the image center to 120 mm/s at an image edge; it caps speed near workspace limits and keeps the final grasp descent slower. Set `USE_LIVE_CAMERA=0` (or `USE_LIVE_CAMERA = False` in the script) to use the hardcoded demo point instead.

## Hand Following

`08_hand_following.py` combines MediaPipe hand tracking with RealSense depth:

- Uses the MediaPipe Tasks `HandLandmarker` API
- Detects the palm center in the color image
- Reads the median live depth around the palm
- Uses live D435i color intrinsics; no depth-calibration file is needed
- Measures how marker pixels respond to small base-X/base-Y TCP movements, and how depth changes with base-X/Y/Z movements
- Uses the measured pixel-to-motion Jacobian for continuous lateral visual servoing
- Uses the measured camera-ray direction and live depth to maintain 200 mm of base-Z separation from the palm

Behavior:

- After ready pose, aligns the TCP straight down at (180, 0, 0) degrees for calibration and tracking. Waits for five stable detections, then follows at a **200 mm camera-center-to-palm vertical offset**
- On first run, requires the operator to type `CALIBRATE`; the arm makes slow, workspace-checked **±8 mm X/Y/Z probes** while the hand remains still
- Saves the measured Jacobian, camera ray, and camera profile in `hand_following_config.json`; later runs reuse them unless the camera profile or TCP orientation changed
- Uses the configured camera optical-center position in TCP coordinates `[80, 0, 100]` mm
- Preserves the current tool orientation; the target TCP pose is calculated from the desired camera-center position
- Active tracking requests 2 mm/s per millimeter of remaining TCP correction, up to 120 mm/s. Within 50 mm of a workspace limit, the cap is 40 mm/s.
- Targets outside `config.WORKSPACE_LIMITS` are rejected rather than clamped
- Uses xArm Cartesian servo mode and streams a bounded target every camera frame, including while the arm is moving, instead of stop/start position commands
- Hand position is median-filtered and each streamed step is rate-limited; the measured TCP pose is refreshed every frame
- Motion is refused in mock/simulation mode; the operator must type `FOLLOW` to arm it
- The vacuum must already be off; the demo does not actuate the gripper
- If the palm or valid depth is lost, the arm holds its current pose and waits up to **30 seconds** for reacquisition; it resumes after the hand stabilizes or exits if the timeout expires

Run it with a D435i and robot connected:

```powershell
python 08_hand_following.py
```

The Tasks backend requires the official `hand_landmarker.task` model. Download it from the MediaPipe HandLandmarker documentation and point the script at it:

```powershell
$env:HAND_MODEL_PATH = "C:\path\to\hand_landmarker.task"
python 08_hand_following.py
```

`08` does not require `09` or `camera_calibration.json`; it uses live D435i intrinsics/depth, plus the saved in-file-demo Jacobian described above. It still requires the Tasks model file. The preview shows marker pixel error and TCP correction. Invalid or missing depth never generates a new motion target.

## Servo-Guided Cube Pick and Place with the Vacuum Gripper

`10_vision_guided_pick_and_place_servo.py` is a separate alternative to `07`; it does not modify or invoke the original tutorial. It requires the saved `hand_following_config.json` created by running `08`'s `CALIBRATE` step with the same camera profile and TCP orientation. The square detector and continuous Jacobian visual servo center the target at the configured 200 mm camera height; tracking uses the same distance-based speed gradient and boundary cap as `08`. After a stable centered target, the TCP aligns horizontally with the camera using the mount offset rotated into base coordinates, then moves **-200 mm in base Z**, and turns suction on to pick up the cube. The vacuum gripper holds the cube during transfer and turns suction off at the same bin coordinates used by `07`.

After joint-ready startup, tutorial 10 aligns the TCP to roll 180?, pitch 0?, yaw 0? before loading the visual-servo calibration. It commands that orientation throughout tracking, pickup, placement, and the Cartesian return to its starting XYZ. The cyan cross marks the servo center, the blue trail shows recent cube observations, and the yellow line joins the cube to the center. The servo limits acceleration during tracking. On a missed detection or invalid depth the arm holds and searches for the cube for up to 30 seconds.

Run it with the physical xArm and D435i connected:

```powershell
python 10_vision_guided_pick_and_place_servo.py
```

## Tennis-ball centering

Use a level, clear playing surface visible from the ready pose. On a black or dark surface the tracker fits circles to bright silhouettes using an adaptive brightness threshold. It also checks circular edges when the silhouette yields no depth-confirmed target. A small white cross means one circle is visible but its depth is unconfirmed. The tracker samples depth across the inner disk and checks it against a ring of table pixels to reject background returns. If table depth is unreliable, the ball surface must show curvature. The green depth label reports camera-axis distance to the ball center in millimeters. A green outline marks a single candidate with valid depth and a size consistent with a 67 mm tennis ball. Use one ball and a round pusher with suction off. Set the controller TCP at the center of the pusher's contact face and verify `CAMERA_MOUNT_XYZ_MM` in `config.py`. The down-facing camera uses a mount rotation of (0, 0, 0) degrees relative to the gripper TCP. The D435i supplies the intrinsics directly, so tutorial 11 skips the checkerboard workflow. The tracker assumes a 12 mm pusher radius. If the horizontal radius at ball-center height differs, set `TENNIS_PUSHER_RADIUS_MM` in `config.py`. Launch the script without a radius argument. The ball center and the entire stroke must be reachable above the configured Z floor.

Run from the project directory.

```powershell
python 11_tennis_ball_tracking.py
```

The two vertical lines mark the horizontal center band in the ready-pose view. Brief detection gaps up to 0.30 seconds are tolerated. The preview shows why detection or motion is on hold. After two seconds of observations, the tracker fits a rolling velocity and predicts the ball position at contact. It approaches from the outside, advances 5 mm past estimated first contact at 25 mm/s, lifts, and returns to the observation pose. Free-space motion requests 200 mm/s. Each stroke starts with fresh observations. The fit assumes nearly constant velocity until contact. Bounces, changing speed, tool geometry, and rolling friction affect the actual displacement. Press Q or Esc in the preview, or Ctrl+C in the terminal, to stop.

## Safety

- Keep the physical **Emergency Stop** button within reach whenever hardware is connected.
- Set `USE_MOCK = True` or disconnect the robot while testing new trajectories.
- Verify all Cartesian targets with `is_within_limits()` before sending them.
- Never descend below `z_min = 60 mm`.
- Keep `wait=True` on discrete motion commands so the script does not queue commands faster than the robot can execute them.
- Verify the applicable camera mapping before running vision-guided or hand-following demos (`07` uses `09`; `08` uses its saved `hand_following_config.json`).

## Troubleshooting

| Problem | Check |
| :--- | :--- |
| Robot not found | `ping 192.168.1.185`, confirm the PC is on `192.168.1.0/24`, check `XARM_IP` |
| `08` refuses motion in mock mode | Set `USE_MOCK = False` and verify the xArm connection; `08` intentionally never moves the mock arm |
| `08` detects a hand but does not command motion | Check the overlay status, saved `hand_following_config.json`, target workspace limits, and live depth validity |
| RealSense not detected | Use a USB 3.0 port and test the camera in Intel RealSense Viewer |
| MediaPipe import error | Run `pip install -r requirements.txt` |
| `module 'mediapipe' has no attribute 'solutions'` | Not used by `08`; it uses `mediapipe.tasks`. Download `hand_landmarker.task` and set `HAND_MODEL_PATH` |
| `07` never detects a square | Improve lighting, place the object 0.3–2.0 m away, and check that its area/aspect ratio falls inside the detector limits |
| `08` depth reads zero | Avoid reflective/dark surfaces; its valid-depth filter is 0.10–2.0 m, but close-range D435i depth may still be unreliable |

## Notes

- Units are degrees and millimeters (`IS_RADIAN = False`).
- `get_position()` and `set_position()` use `[x, y, z, roll, pitch, yaw]`.
- A tool pointing straight down is `(180, 0, 0)`.
- The mock simulator implements only a subset of the real SDK. Guard optional calls with `hasattr` when adding new SDK methods.
