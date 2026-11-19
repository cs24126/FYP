# AGENTS.md — xArm 6 + RealSense FYP

Standalone Python demo scripts. No package, tests, linter, CI, or git. Each `NN_*.py` is a runnable tutorial; shared logic lives in `config.py`, `robot_utils.py`, and `mock_xarm.py`. Run from the repo root so the flat imports resolve.

## Commands

```powershell
pip install -r requirements.txt
python 01_test_connection.py
python 07_vision_guided_pick_and_place.py
python 06_realsense_depth_measurement.py   # needs D435 on USB 3.0; q/ESC exits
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
- Camera output is meters; convert to mm before robot commands. `R_CAM_TO_BASE` / `T_CAM_TO_BASE` in `07_vision_guided_pick_and_place.py` are placeholder calibration constants, not measured values. `TOOL_OFFSET_XY` is a fixed-camera nozzle offset, not an eye-in-hand transform.
- Keep `06` independent of the robot. `07` uses live square detection by default; `USE_LIVE_CAMERA=0` selects the hardcoded demo point.
- `08` supports both the legacy MediaPipe `solutions` API and the newer Tasks `HandLandmarker`; the Tasks backend needs `hand_landmarker.task` via `HAND_MODEL_PATH`.
- Continuous tracking loops are the only place `wait=False` is appropriate; throttle commands as `08` does.
- New tutorials: name `09_*.py`, follow the `main()` + `if __name__ == "__main__"` + `try/finally safe_shutdown(arm)` pattern.

## Known inconsistency

- `03_cartesian_control.py` targets `(35, 0, 25)`, which violates `x_min=150` / `z_min=60`; it aborts at Step 2. Fix the coordinates, not the safety limits.
