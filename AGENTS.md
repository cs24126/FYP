# AGENTS.md — xArm 6 + RealSense FYP

Standalone Python demo scripts. No package, tests, linter, CI, or git. Each `NN_*.py` is a runnable tutorial; shared logic lives in `config.py`, `robot_utils.py`, `mock_xarm.py`, and `camera_calibration.py`. Run from the repo root so the flat imports resolve.

## Commands

```powershell
pip install -r requirements.txt
python 01_test_connection.py
python 07_vision_guided_pick_and_place.py
python 06_realsense_depth_measurement.py   # needs D435 on USB 3.0; q/ESC exits
python 09_eye_in_hand_calibration.py        # requires real xArm + fixed checkerboard
```

- No automated tests. Verify a change by running the affected demo; it falls back to the mock when hardware is unreachable, so most scripts run offline.
- Hardware IP defaults to `192.168.1.185`; override with env var `XARM_IP`. PC must share `192.168.1.0/24`. Set `USE_MOCK = True` in `config.py` to force simulation.

## Hardware / mock behavior (non-obvious)

- `connect_robot()` attempts the real SDK with a 2s timeout, then **silently** uses `MockXArmAPI`; it also silently mocks if `xarm-python-sdk` is missing. Don't read a mock run as proof hardware works.
- Reuse `connect_robot()` / `safe_shutdown()` rather than hand-rolling init. Order matters: `clean_error` -> `clean_warn` -> `motion_enable(True)` -> `set_mode(0)` -> `set_state(0)`.
- The mock implements only a subset of the SDK. Guard optional calls with `hasattr` (see `clean_gripper_error` in `04_gripper_control.py`) and update `mock_xarm.py` when adding SDK methods used by demos.
- Always pass `wait=True` to motion commands.

## Conventions

- Units are degrees + millimeters (`IS_RADIAN = False`). `get_position()`/`set_position()` order is `[x, y, z, roll, pitch, yaw]`; tool pointing straight down is `(180, 0, 0)`.
- Cartesian targets must pass `is_within_limits()` from `config.WORKSPACE_LIMITS` (X min 150, Z floor 60 mm). Never descend below `z_min`.
- Camera output is meters; convert to mm before robot commands.
- `09_eye_in_hand_calibration.py` uses a stationary 9x6-inner-corner checkerboard with measured 25 mm squares by default. Capture 10+ varied TCP poses; it writes `camera_calibration.json` and only marks it confirmed after validation and explicit operator confirmation.
- `07_vision_guided_pick_and_place.py` and `08_hand_following.py` are **eye-in-hand**: both load `R_TCP_CAM` / `T_TCP_CAM` from a confirmed `camera_calibration.json`. Do not replace this with a fixed camera-to-base transform or reintroduce placeholder transforms for real operation.
- `06` remains robot-independent and uses the live RealSense intrinsics; it only compares them with the saved camera profile for resolution/intrinsics consistency.
- Keep `06` independent of the robot. `07` uses live square detection by default; `USE_LIVE_CAMERA=0` selects the hardcoded demo point.
- `08` uses the MediaPipe Tasks `HandLandmarker` API only; it needs `hand_landmarker.task` via `HAND_MODEL_PATH`. Do not add a `mediapipe.solutions` dependency.
- Continuous tracking loops are the only place `wait=False` is appropriate; throttle commands as `08` does.
- New tutorials: name `10_*.py` (09 is the calibration workflow), follow the `main()` + `if __name__ == "__main__"` + `try/finally safe_shutdown(arm)` pattern.

## Known inconsistency

- `03_cartesian_control.py` targets `(35, 0, 25)`, which violates `x_min=150` / `z_min=60`; it aborts at Step 2. Fix the coordinates, not the safety limits.
