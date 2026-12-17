"""
Example 08: Eye-in-hand RealSense hand following with the UFACTORY xArm 6.

The D435i tracks the center of the palm. A visual-servo Jacobian and camera-ray
direction are measured in this script on first run and saved to
hand_following_config.json. They are reused on later runs and do not require 09
or depth calibration. Live RealSense depth controls the camera-to-hand spacing.

Requires the MediaPipe Tasks model file. Set HAND_MODEL_PATH to its location or
place hand_landmarker.task in the repository root.
"""

import json
import os
import time
from collections import deque
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "OpenCV and NumPy are required. Install project dependencies with "
        "'python -m pip install -r requirements.txt'."
    ) from exc

from config import CAMERA_MOUNT_XYZ_MM, WORKSPACE_LIMITS
from mock_xarm import MockXArmAPI
from robot_utils import connect_robot, safe_shutdown

try:
    import pyrealsense2 as rs
except (ImportError, OSError):
    rs = None


# Tracking parameters (mm unless noted).
HAND_HEIGHT_ABOVE_MM = 200.0
MIN_FOLLOW_TCP_SPEED = 24.0
FOLLOW_TCP_SPEED = 120.0
SLOW_TCP_SPEED = 40.0
SLOWDOWN_MARGIN_MM = 50.0
# D435i can return usable close-range samples below the 200 mm follow height.
# The robust patch rejects zero/out-of-range pixels; if it still has no depth,
# the controller holds rather than inventing a hand position.
MIN_DEPTH_M = 0.10
MAX_DEPTH_M = 2.0
DEPTH_PATCH_RADIUS = 4
PIXEL_DEADZONE_PX = 4.0
TARGET_DEADZONE_MM = 4.0
LATERAL_GAIN = 0.45
VERTICAL_GAIN = 0.45
MAX_SERVO_UPDATE_DT_S = 0.05
MIN_SERVO_UPDATE_DT_S = 0.01
STABLE_FRAMES = 5
INITIAL_STABILITY_PIXELS = 12.0
INITIAL_STABILITY_DEPTH_M = 0.06
HAND_RETURN_TIMEOUT_S = 30.0

# Camera optical-center position in the configured robot TCP frame.
# Based on the supplied mount offset: x=50 mm, z=100 mm from the TCP.
T_TCP_CAM_MM = np.array(CAMERA_MOUNT_XYZ_MM, dtype=float)

HAND_FOLLOWING_CONFIG = Path(__file__).with_name("hand_following_config.json")
CALIBRATION_STEP_MM = 8.0
CALIBRATION_SPEED_MM_S = 10.0
CALIBRATION_ACCEL_MM_S2 = 100.0
CALIBRATION_OBSERVATION_COUNT = 7
CALIBRATION_MAX_FRAMES = 120
CALIBRATION_PIXEL_SPREAD_MAX = 4.0
CALIBRATION_DEPTH_SPREAD_MAX_M = 0.03
CALIBRATION_MAX_MARKER_DRIFT_PX = 20.0
CALIBRATION_MIN_SINGULAR_VALUE = 0.03
CALIBRATION_MAX_CONDITION_NUMBER = 40.0

COLOR_WIDTH = 640
COLOR_HEIGHT = 480
CAMERA_FPS = 30
HAND_MODEL_PATH = os.getenv("HAND_MODEL_PATH", "hand_landmarker.task")

# MediaPipe's standard 21-point hand skeleton.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
PALM_LANDMARKS = (0, 5, 9, 13, 17)


class TasksHandTracker:
    """MediaPipe HandLandmarker using the Tasks VIDEO API."""

    def __init__(self, model_path=HAND_MODEL_PATH):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"MediaPipe Tasks model not found: {model_path}. "
                "Download hand_landmarker.task or set HAND_MODEL_PATH."
            )

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.last_timestamp_ms = -1
        self.last_side = 0
        self.last_pad_x = 0
        self.last_pad_y = 0

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_image, timestamp_ms):
        height, width = rgb_image.shape[:2]
        side = max(height, width)
        self.last_side = side
        self.last_pad_x = (side - width) // 2
        self.last_pad_y = (side - height) // 2

        square_image = np.zeros((side, side, 3), dtype=rgb_image.dtype)
        square_image[
            self.last_pad_y:self.last_pad_y + height,
            self.last_pad_x:self.last_pad_x + width,
        ] = rgb_image
        mp_image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=square_image,
        )

        timestamp_ms = max(int(timestamp_ms), self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return None, None

        landmarks = result.hand_landmarks[0]
        palm = np.asarray([
            (
                int(landmarks[index].x * side) - self.last_pad_x,
                int(landmarks[index].y * side) - self.last_pad_y,
            )
            for index in PALM_LANDMARKS
        ], dtype=float)
        center_values = np.rint(np.mean(palm, axis=0)).astype(int)
        center = (int(center_values[0]), int(center_values[1]))
        if not (0 <= center[0] < width and 0 <= center[1] < height):
            return None, None
        return center, landmarks

    def draw(self, image, landmarks, center):
        if landmarks is None:
            return

        height, width = image.shape[:2]
        points = [
            (
                int(lm.x * self.last_side) - self.last_pad_x,
                int(lm.y * self.last_side) - self.last_pad_y,
            )
            for lm in landmarks
        ]
        for start, end in HAND_CONNECTIONS:
            x1, y1 = points[start]
            x2, y2 = points[end]
            if (0 <= x1 < width and 0 <= y1 < height and
                    0 <= x2 < width and 0 <= y2 < height):
                cv2.line(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        for point in points:
            if 0 <= point[0] < width and 0 <= point[1] < height:
                cv2.circle(image, point, 3, (0, 0, 255), -1)

        # A distinct marker identifies the computed palm center.
        cv2.drawMarker(
            image, center, (0, 0, 255), cv2.MARKER_CROSS, 22, 3
        )
        cv2.circle(image, center, 8, (255, 255, 255), 1)

    def close(self):
        self.landmarker.close()


def rpy_to_matrix(roll_deg, pitch_deg, yaw_deg):
    """Convert xArm XYZ Euler angles (degrees) to a rotation matrix."""
    roll, pitch, yaw = np.radians([roll_deg, pitch_deg, yaw_deg])
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(roll), -np.sin(roll)],
        [0.0, np.sin(roll), np.cos(roll)],
    ])
    ry = np.array([
        [np.cos(pitch), 0.0, np.sin(pitch)],
        [0.0, 1.0, 0.0],
        [-np.sin(pitch), 0.0, np.cos(pitch)],
    ])
    rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return rz @ ry @ rx


def camera_center_in_base(tcp_pose, translation_tcp_cam_mm):
    """Return camera optical-center XYZ in robot-base mm."""
    rotation_base_tcp = rpy_to_matrix(*tcp_pose[3:6])
    camera_center_base = (
        rotation_base_tcp @ translation_tcp_cam_mm
        + np.asarray(tcp_pose[:3], dtype=float)
    )
    return camera_center_base, rotation_base_tcp


def validate_lateral_jacobian(jacobian):
    """Reject an unusable or nearly singular pixel-to-base-motion mapping."""
    matrix = np.asarray(jacobian, dtype=float)
    if matrix.shape != (2, 2) or not np.all(np.isfinite(matrix)):
        raise ValueError("Lateral Jacobian must be a finite 2x2 matrix")
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values[-1] < CALIBRATION_MIN_SINGULAR_VALUE:
        raise ValueError("Lateral calibration has insufficient response on an axis")
    condition = singular_values[0] / singular_values[-1]
    if condition > CALIBRATION_MAX_CONDITION_NUMBER:
        raise ValueError(
            f"Lateral calibration is ill-conditioned (condition {condition:.1f})"
        )
    return matrix


def estimate_pixel_jacobian(pixel_deltas, robot_xy_deltas):
    """Estimate d(pixel x,y)/d(robot base X,Y), in pixels per millimeter."""
    pixel_deltas = np.asarray(pixel_deltas, dtype=float)
    robot_xy_deltas = np.asarray(robot_xy_deltas, dtype=float)
    if pixel_deltas.shape != (2, 2) or robot_xy_deltas.shape != (2, 2):
        raise ValueError("Calibration deltas must both be 2x2")
    if not np.all(np.isfinite(pixel_deltas)) or not np.all(np.isfinite(robot_xy_deltas)):
        raise ValueError("Calibration deltas contain non-finite values")
    if abs(float(np.linalg.det(robot_xy_deltas))) < 1e-4:
        raise ValueError("Robot did not produce two independent XY calibration moves")
    jacobian = pixel_deltas @ np.linalg.inv(robot_xy_deltas)
    return validate_lateral_jacobian(jacobian)


def estimate_camera_ray_base(robot_xyz_deltas, depth_difference_mm):
    """Estimate the camera-to-hand viewing direction in robot-base coordinates."""
    robot_xyz_deltas = np.asarray(robot_xyz_deltas, dtype=float)
    depth_difference_mm = np.asarray(depth_difference_mm, dtype=float).reshape(-1)
    if robot_xyz_deltas.shape != (3, 3) or depth_difference_mm.shape != (3,):
        raise ValueError("Camera-ray calibration requires three independent XYZ probes")
    if (not np.all(np.isfinite(robot_xyz_deltas)) or
            not np.all(np.isfinite(depth_difference_mm))):
        raise ValueError("Camera-ray calibration contains non-finite values")
    if abs(float(np.linalg.det(robot_xyz_deltas))) < 1e-4:
        raise ValueError("Robot probes did not span three independent axes")

    depth_gradient = depth_difference_mm @ np.linalg.inv(robot_xyz_deltas)
    camera_ray_base = -depth_gradient
    ray_norm = float(np.linalg.norm(camera_ray_base))
    if not 0.5 <= ray_norm <= 1.5:
        raise ValueError(
            f"Measured camera ray is not reliable (norm {ray_norm:.2f}); "
            "check the hand stayed still and retry."
        )
    camera_ray_base /= ray_norm
    if camera_ray_base[2] > -0.5:
        raise ValueError(
            "Camera optical axis does not point sufficiently down toward the "
            "hand for this vertical-following setup."
        )
    return camera_ray_base


def lateral_servo_correction(jacobian_ref, reference_depth_m,
                             current_depth_m, pixel_error):
    """Return damped base-XY correction for a camera pixel error."""
    if current_depth_m <= 0 or reference_depth_m <= 0:
        raise ValueError("Depth must be positive to scale the visual-servo Jacobian")
    jacobian = np.asarray(jacobian_ref, dtype=float) * (
        float(reference_depth_m) / float(current_depth_m)
    )
    jacobian = validate_lateral_jacobian(jacobian)
    error = np.asarray(pixel_error, dtype=float).reshape(2)
    damping = max(0.02, 0.05 * float(np.linalg.svd(jacobian, compute_uv=False)[0]))
    correction = -LATERAL_GAIN * np.linalg.solve(
        jacobian.T @ jacobian + damping ** 2 * np.eye(2),
        jacobian.T @ error,
    )
    return correction


def camera_intrinsics_record(intrinsics):
    """Small profile signature used to reject stale saved Jacobians."""
    return {
        "fx": float(intrinsics.fx),
        "fy": float(intrinsics.fy),
        "ppx": float(intrinsics.ppx),
        "ppy": float(intrinsics.ppy),
        "model": str(intrinsics.model),
    }


def save_lateral_calibration(path, jacobian, camera_ray_base,
                             reference_depth_m, intrinsics, width, height,
                             tcp_pose):
    record = {
        "schema_version": 1,
        "created_unix": time.time(),
        "camera_resolution": [int(width), int(height)],
        "camera_intrinsics": camera_intrinsics_record(intrinsics),
        "tcp_rpy_deg": [float(value) for value in tcp_pose[3:6]],
        "reference_depth_m": float(reference_depth_m),
        "pixel_jacobian_px_per_mm": validate_lateral_jacobian(jacobian).tolist(),
        "camera_ray_base": (
            np.asarray(camera_ray_base, dtype=float).reshape(3).tolist()
        ),
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def load_lateral_calibration(path, intrinsics, width, height, tcp_pose):
    """Load a saved Jacobian only when camera profile and TCP orientation match."""
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read saved hand-following config: {exc}") from exc
    if record.get("schema_version") != 1:
        raise ValueError("Unsupported hand-following config schema")
    if record.get("camera_resolution") != [int(width), int(height)]:
        raise ValueError("Camera resolution differs from the saved Jacobian")

    saved_intrinsics = record.get("camera_intrinsics", {})
    live_intrinsics = camera_intrinsics_record(intrinsics)
    if saved_intrinsics.get("model") != live_intrinsics["model"]:
        raise ValueError("Camera distortion model differs from saved config")
    for field in ("fx", "fy", "ppx", "ppy"):
        if field not in saved_intrinsics:
            raise ValueError(f"Saved camera config is missing {field}")
        if abs(float(saved_intrinsics[field]) - live_intrinsics[field]) > 2.0:
            raise ValueError(f"Live camera {field} differs from saved config")

    saved_rpy = np.asarray(record.get("tcp_rpy_deg"), dtype=float)
    if saved_rpy.shape != (3,) or not np.all(np.isfinite(saved_rpy)):
        raise ValueError("Saved config has invalid TCP orientation")
    live_rpy = np.asarray(tcp_pose[3:6], dtype=float)
    angle_delta = (live_rpy - saved_rpy + 180.0) % 360.0 - 180.0
    if np.max(np.abs(angle_delta)) > 2.0:
        raise ValueError("TCP orientation differs from the saved lateral calibration")

    camera_ray_base = np.asarray(record.get("camera_ray_base"), dtype=float)
    if camera_ray_base.shape != (3,) or not np.all(np.isfinite(camera_ray_base)):
        raise ValueError("Saved config has invalid camera ray")
    ray_norm = float(np.linalg.norm(camera_ray_base))
    if not 0.8 <= ray_norm <= 1.2:
        raise ValueError("Saved camera ray is not a unit direction")
    camera_ray_base /= ray_norm

    reference_depth = float(record.get("reference_depth_m", 0.0))
    if not MIN_DEPTH_M <= reference_depth <= MAX_DEPTH_M:
        raise ValueError("Saved calibration reference depth is invalid")
    jacobian = validate_lateral_jacobian(
        record.get("pixel_jacobian_px_per_mm")
    )
    return jacobian, reference_depth, camera_ray_base


def within_workspace(point):
    """Check XYZ against configured limits; never clamp unsafe targets."""
    x, y, z = (float(value) for value in point[:3])
    return (
        WORKSPACE_LIMITS["x_min"] <= x <= WORKSPACE_LIMITS["x_max"] and
        WORKSPACE_LIMITS["y_min"] <= y <= WORKSPACE_LIMITS["y_max"] and
        WORKSPACE_LIMITS["z_min"] <= z <= WORKSPACE_LIMITS["z_max"]
    )


def limit_target_step(current_xyz, goal_xyz, max_step_mm):
    """Bound a streamed Cartesian target by the allowed distance per update."""
    current = np.asarray(current_xyz, dtype=float)
    delta = np.asarray(goal_xyz, dtype=float) - current
    distance = float(np.linalg.norm(delta))
    if distance > max_step_mm:
        delta *= max_step_mm / distance
    return current + delta


def image_error_to_edge_ratio(pixel_error, width, height, image_center):
    """Normalize marker distance so any image edge maps to 1.0."""
    error = np.asarray(pixel_error, dtype=float).reshape(2)
    distance = float(np.linalg.norm(error))
    if distance <= 1e-9:
        return 0.0
    direction = error / distance
    cx, cy = float(image_center[0]), float(image_center[1])
    edge_scales = []
    if direction[0] > 1e-9:
        edge_scales.append((width - 1 - cx) / direction[0])
    elif direction[0] < -1e-9:
        edge_scales.append((0.0 - cx) / direction[0])
    if direction[1] > 1e-9:
        edge_scales.append((height - 1 - cy) / direction[1])
    elif direction[1] < -1e-9:
        edge_scales.append((0.0 - cy) / direction[1])
    if not edge_scales:
        return 0.0
    edge_distance = min(value for value in edge_scales if value >= 0.0)
    return float(np.clip(distance / max(edge_distance, 1e-9), 0.0, 1.0))


def speed_for_target(target_xyz, pixel_error, width, height, image_center):
    """Ramp speed from image center to edge, capped near workspace boundaries."""
    edge_ratio = image_error_to_edge_ratio(
        pixel_error, width, height, image_center
    )
    speed = MIN_FOLLOW_TCP_SPEED + edge_ratio * (
        FOLLOW_TCP_SPEED - MIN_FOLLOW_TCP_SPEED
    )
    x, y, z = target_xyz
    margins = (
        x - WORKSPACE_LIMITS["x_min"], WORKSPACE_LIMITS["x_max"] - x,
        y - WORKSPACE_LIMITS["y_min"], WORKSPACE_LIMITS["y_max"] - y,
        z - WORKSPACE_LIMITS["z_min"], WORKSPACE_LIMITS["z_max"] - z,
    )
    if min(margins) < SLOWDOWN_MARGIN_MM:
        speed = min(speed, SLOW_TCP_SPEED)
    return float(speed)


def robust_depth_at(depth_frame, cx, cy, width, height):
    """Return median valid depth around a pixel, in meters; zero means invalid."""
    depths = []
    for dy in range(-DEPTH_PATCH_RADIUS, DEPTH_PATCH_RADIUS + 1):
        for dx in range(-DEPTH_PATCH_RADIUS, DEPTH_PATCH_RADIUS + 1):
            x, y = cx + dx, cy + dy
            if 0 <= x < width and 0 <= y < height:
                depth = float(depth_frame.get_distance(x, y))
                if MIN_DEPTH_M <= depth <= MAX_DEPTH_M:
                    depths.append(depth)
    return float(np.median(depths)) if depths else 0.0


def read_valid_tcp_pose(arm):
    code, pose = arm.get_position()
    if code != 0:
        raise RuntimeError(f"xArm get_position failed with code {code}")
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise RuntimeError("xArm returned an invalid TCP pose")
    return pose


def collect_stable_hand_observation(pipeline, align, tracker, window_name, label):
    """Collect a stable median palm pixel and depth while showing the preview."""
    observations = deque(maxlen=CALIBRATION_OBSERVATION_COUNT)
    for _ in range(CALIBRATION_MAX_FRAMES):
        frames = pipeline.wait_for_frames()
        aligned = align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            continue

        image = np.asanyarray(color_frame.get_data())
        height, width = image.shape[:2]
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pixel, landmarks = tracker.detect(rgb_image, time.time() * 1000.0)
        depth_m = 0.0
        if pixel is not None:
            depth_m = robust_depth_at(
                depth_frame, pixel[0], pixel[1], width, height
            )
            tracker.draw(image, landmarks, pixel)
            if depth_m > 0:
                observations.append([pixel[0], pixel[1], depth_m])
            else:
                observations.clear()
        else:
            observations.clear()

        status = (
            f"{label}: stable samples {len(observations)}/"
            f"{CALIBRATION_OBSERVATION_COUNT}"
        )
        cv2.putText(
            image, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 255), 2
        )
        cv2.putText(
            image, "Keep the hand still. Q/ESC cancels calibration.",
            (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
        )
        cv2.imshow(window_name, image)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            raise RuntimeError("Operator cancelled lateral calibration.")

        if len(observations) == CALIBRATION_OBSERVATION_COUNT:
            values = np.asarray(observations, dtype=float)
            center = np.median(values, axis=0)
            pixel_spread = np.max(np.linalg.norm(
                values[:, :2] - center[:2], axis=1
            ))
            depth_spread = np.max(np.abs(values[:, 2] - center[2]))
            if (pixel_spread <= CALIBRATION_PIXEL_SPREAD_MAX and
                    depth_spread <= CALIBRATION_DEPTH_SPREAD_MAX_M):
                return center[:2], float(center[2])

    raise RuntimeError(
        f"Could not get a stable hand/depth reading during {label}. "
        "Hold the hand still, keep it visible, and retry."
    )


def move_calibration_pose(arm, target_pose):
    """Make one bounded, blocking calibration move in position mode."""
    target_pose = np.asarray(target_pose, dtype=float)
    if target_pose.shape != (6,) or not within_workspace(target_pose):
        raise RuntimeError(
            f"Calibration pose {target_pose.tolist()} is outside WORKSPACE_LIMITS"
        )
    result = arm.set_position(
        x=float(target_pose[0]),
        y=float(target_pose[1]),
        z=float(target_pose[2]),
        roll=float(target_pose[3]),
        pitch=float(target_pose[4]),
        yaw=float(target_pose[5]),
        speed=CALIBRATION_SPEED_MM_S,
        mvacc=CALIBRATION_ACCEL_MM_S2,
        wait=True,
    )
    if result != 0:
        raise RuntimeError(f"xArm rejected calibration move (code {result})")
    return read_valid_tcp_pose(arm)


def calibrate_visual_servo(arm, pipeline, align, tracker, intrinsics,
                           width, height, window_name):
    """Measure pixel XY response and optical-ray direction with small TCP probes."""
    mode_code = arm.set_mode(0)
    if mode_code != 0:
        raise RuntimeError(f"Could not enter position mode for calibration ({mode_code})")
    state_code = arm.set_state(0)
    if state_code != 0:
        raise RuntimeError(f"Could not ready xArm for calibration ({state_code})")

    state_code, state = arm.get_state()
    if state_code != 0 or state in (1, 3, 4):
        raise RuntimeError(
            f"xArm must be stationary and ready before calibration (state {state})"
        )
    start_pose = read_valid_tcp_pose(arm)
    if not within_workspace(start_pose):
        raise RuntimeError(
            "Current TCP pose is outside WORKSPACE_LIMITS; jog to a safe pose "
            "with at least 8 mm of X/Y/Z clearance before calibrating."
        )
    for axis in range(3):
        for direction in (-1.0, 1.0):
            probe_pose = start_pose.copy()
            probe_pose[axis] += direction * CALIBRATION_STEP_MM
            if not within_workspace(probe_pose):
                raise RuntimeError(
                    "Calibration requires 8 mm clearance in both directions "
                    f"along base {'XYZ'[axis]}."
                )

    print("\n[CALIBRATION] Keep one hand still and visible throughout.")
    print("[CALIBRATION] The arm will make slow +/- 8 mm X/Y/Z probes, then return.")
    baseline_pixel, baseline_depth = collect_stable_hand_observation(
        pipeline, align, tracker, window_name, "Baseline"
    )
    pixel_columns = []
    robot_xy_columns = []
    robot_xyz_columns = []
    depth_difference_columns_mm = []
    depth_samples = [baseline_depth]

    try:
        for axis, axis_name in (
            (0, "base X"), (1, "base Y"), (2, "base Z")
        ):
            measured = {}
            for direction, direction_name in ((1.0, "positive"), (-1.0, "negative")):
                target = start_pose.copy()
                target[axis] += direction * CALIBRATION_STEP_MM
                print(
                    f"[CALIBRATION] Probing {direction_name} {axis_name} "
                    f"({direction * CALIBRATION_STEP_MM:+.0f} mm)."
                )
                probe_pose = move_calibration_pose(arm, target)
                probe_pixel, probe_depth = collect_stable_hand_observation(
                    pipeline, align, tracker, window_name,
                    f"{direction_name.title()} {axis_name}"
                )
                measured[direction] = (probe_pose, probe_pixel, probe_depth)

                move_calibration_pose(arm, start_pose)
                returned_pixel, returned_depth = collect_stable_hand_observation(
                    pipeline, align, tracker, window_name, "Return verification"
                )
                marker_drift = float(np.linalg.norm(
                    returned_pixel - baseline_pixel
                ))
                depth_drift = abs(returned_depth - baseline_depth)
                if (marker_drift > CALIBRATION_MAX_MARKER_DRIFT_PX or
                        depth_drift > CALIBRATION_DEPTH_SPREAD_MAX_M):
                    raise RuntimeError(
                        "The hand moved during calibration; pixel/depth did not "
                        "return to baseline. Calibration was not saved."
                    )
                depth_samples.extend((probe_depth, returned_depth))

            positive_pose, positive_pixel, _ = measured[1.0]
            positive_depth = measured[1.0][2]
            negative_pose, negative_pixel, negative_depth = measured[-1.0]
            robot_xyz_delta = positive_pose[:3] - negative_pose[:3]
            robot_xyz_columns.append(robot_xyz_delta)
            depth_difference_columns_mm.append(
                (positive_depth - negative_depth) * 1000.0
            )
            if axis < 2:
                pixel_columns.append(positive_pixel - negative_pixel)
                robot_xy_columns.append(robot_xyz_delta[:2])

        jacobian = estimate_pixel_jacobian(
            np.column_stack(pixel_columns),
            np.column_stack(robot_xy_columns),
        )
        robot_xyz_deltas = np.column_stack(robot_xyz_columns)
        camera_ray_base = estimate_camera_ray_base(
            robot_xyz_deltas, depth_difference_columns_mm
        )
        reference_depth = float(np.median(depth_samples))
        save_lateral_calibration(
            HAND_FOLLOWING_CONFIG,
            jacobian,
            camera_ray_base,
            reference_depth,
            intrinsics,
            width,
            height,
            start_pose,
        )
        print("[CALIBRATION] Pixel Jacobian (px/mm):")
        print(np.array2string(jacobian, precision=4, suppress_small=True))
        print(
            "[CALIBRATION] Camera ray in base frame: "
            f"{np.round(camera_ray_base, 4).tolist()}"
        )
        print(
            f"[CALIBRATION] Reference depth: {reference_depth:.3f} m; "
            f"saved to {HAND_FOLLOWING_CONFIG.name}"
        )
        return jacobian, reference_depth, camera_ray_base
    except Exception:
        # If an observation or command fails mid-probe, make a best-effort
        # blocking return to the exact starting pose before unwinding.
        try:
            current_pose = read_valid_tcp_pose(arm)
            if np.linalg.norm(current_pose[:3] - start_pose[:3]) > 1.0:
                move_calibration_pose(arm, start_pose)
        except Exception as return_exc:
            print(f"[SAFETY WARNING] Could not return to calibration start: {return_exc}")
        raise


def arm_for_tracking():
    """Connect only to physical hardware; robot_utils otherwise falls back to mock."""
    arm = connect_robot()
    simulation_flag = getattr(arm, "is_simulation_robot", False)
    if callable(simulation_flag):
        try:
            simulation_flag = simulation_flag()
        except Exception:
            simulation_flag = False
    if isinstance(arm, MockXArmAPI) or bool(simulation_flag):
        safe_shutdown(arm)
        raise RuntimeError(
            "A mock/simulation arm was returned. Hand-following motion is disabled "
            "in mock mode. Set USE_MOCK=False in config.py and verify the real xArm "
            "is reachable before running this demo."
        )
    return arm


def main():
    tracker = None
    pipeline = None
    arm = None
    pipeline_started = False

    print("=" * 68)
    print(" xArm 6 + RealSense D435i: palm following")
    print("=" * 68)

    if rs is None:
        print("[ERROR] pyrealsense2 is unavailable. Install requirements.txt.")
        return

    translation_tcp_cam = T_TCP_CAM_MM.copy()
    print(
        "[MOUNT] Using camera-to-TCP offset "
        f"T_TCP_CAM={translation_tcp_cam.tolist()} mm."
    )

    try:
        tracker = TasksHandTracker()
    except Exception as exc:
        print(f"[ERROR] Could not start MediaPipe hand tracking: {exc}")
        print("Install requirements.txt and provide hand_landmarker.task.")
        return

    window_name = "xArm Hand Following - RealSense"
    try:
        print("[INFO] Starting RealSense color/depth streams...")
        pipeline = rs.pipeline()
        stream_config = rs.config()
        stream_config.enable_stream(
            rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, CAMERA_FPS
        )
        stream_config.enable_stream(
            rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, CAMERA_FPS
        )
        profile = pipeline.start(stream_config)
        pipeline_started = True
        align = rs.align(rs.stream.color)

        color_profile = profile.get_stream(
            rs.stream.color
        ).as_video_stream_profile()
        intrinsics = color_profile.get_intrinsics()
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        arm = arm_for_tracking()
        version_result = arm.get_version()
        if isinstance(version_result, tuple) and version_result[0] != 0:
            raise RuntimeError(
                f"xArm get_version failed with code {version_result[0]}"
            )
        if not bool(getattr(arm, "connected", False)):
            raise RuntimeError("xArm SDK does not report an active hardware connection")
        if not hasattr(arm, "get_vacuum_gripper"):
            raise RuntimeError(
                "Cannot verify vacuum state with this xArm SDK; refusing to move."
            )
        vacuum_code, vacuum_state = arm.get_vacuum_gripper()
        if vacuum_code != 0:
            raise RuntimeError(
                f"Could not read vacuum state (code {vacuum_code}); refusing to move."
            )
        if bool(vacuum_state):
            raise RuntimeError(
                "Vacuum gripper is active. Turn it off manually before starting; "
                "this demo will not release or change a payload."
            )

        starting_pose = read_valid_tcp_pose(arm)
        if not within_workspace(starting_pose):
            raise RuntimeError(
                "Current TCP pose is outside WORKSPACE_LIMITS; move the arm "
                "to a safe in-workspace pose before starting."
            )

        lateral_calibration = None
        try:
            lateral_calibration = load_lateral_calibration(
                HAND_FOLLOWING_CONFIG,
                intrinsics,
                COLOR_WIDTH,
                COLOR_HEIGHT,
                starting_pose,
            )
        except Exception as exc:
            print(
                f"[INFO] No usable saved visual-servo calibration "
                f"({exc})."
            )

        if lateral_calibration is not None:
            print(
                f"[CALIBRATION] Loaded pixel Jacobian from "
                f"{HAND_FOLLOWING_CONFIG.name}; no probe motion needed."
            )
            try:
                choice = input(
                    "Press Enter to use it, type R to recalibrate, or X to abort: "
                ).strip().upper()
            except EOFError:
                choice = "X"
            if choice == "X":
                print("[INFO] Operator aborted.")
                return
            if choice == "R":
                lateral_calibration = None

        if lateral_calibration is None:
            print("\n[CALIBRATION SAFETY CHECK]")
            print("- Keep the hand/marker still, visible, and at the intended working distance.")
            print("- The xArm will make slow, blocking +/- 8 mm base-X/Y/Z probes.")
            print("- Each probe is workspace-checked and the arm returns to its start pose.")
            print("- Keep the motion area clear; press q/ESC in the preview to cancel.")
            try:
                choice = input(
                    f"Type CALIBRATE to measure and save "
                    f"{HAND_FOLLOWING_CONFIG.name}, or anything else to abort: "
                ).strip().upper()
            except EOFError:
                choice = ""
            if choice != "CALIBRATE":
                print("[INFO] Lateral calibration not run; exiting without following.")
                return
            lateral_calibration = calibrate_visual_servo(
                arm,
                pipeline,
                align,
                tracker,
                intrinsics,
                COLOR_WIDTH,
                COLOR_HEIGHT,
                window_name,
            )

        jacobian_ref, reference_depth_m, camera_ray_base = lateral_calibration
        print("\n[SAFETY CHECK]")
        print("- The 200 mm offset is vertical robot-base Z, from hand to camera center.")
        print("- Lateral servo uses the saved, measured pixel-to-TCP Jacobian.")
        print(
            "- Vertical correction uses the measured camera-ray direction "
            f"{np.round(camera_ray_base, 3).tolist()}."
        )
        print("- Update the mount constants in this file if the physical setup differs.")
        print("- RealSense depth and color intrinsics come from the live camera stream.")
        print("- Targets outside WORKSPACE_LIMITS are rejected, never clamped.")
        print("- Hand loss for 0.5 s stops the follow loop; restart to resume.")
        print("- The vacuum is verified off and will not be actuated by this demo.")
        print("- Close-range D435i depth can be unreliable; invalid depth means no motion.")
        print(f"- Calibration reference depth: {reference_depth_m:.3f} m.")
        print("- Keep the workspace clear.")
        print("Type FOLLOW to arm continuous hand-following, or anything else to abort.")
        try:
            confirmation = input("> ").strip()
        except EOFError:
            confirmation = ""
        if confirmation != "FOLLOW":
            print("[INFO] Operator did not arm following; exiting without motion.")
            return

        if not hasattr(arm, "set_servo_cartesian"):
            raise RuntimeError(
                "This xArm SDK does not expose set_servo_cartesian; "
                "continuous following is unavailable."
            )
        mode_code = arm.set_mode(1)
        if mode_code != 0:
            raise RuntimeError(f"Could not enable xArm servo mode (code {mode_code})")
        state_code = arm.set_state(0)
        if state_code != 0:
            raise RuntimeError(
                f"Could not enable xArm motion after servo mode (code {state_code})"
            )

        print(
            f"[INFO] Streaming servo targets toward a camera-center height of "
            f"{HAND_HEIGHT_ABOVE_MM:.0f} mm above the palm. Press q/ESC to stop."
        )
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

        hand_samples = deque(maxlen=STABLE_FRAMES)
        follow_started = False
        loss_started_at = None
        last_servo_command_at = time.monotonic()

        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            height, width = color_image.shape[:2]
            rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            pixel, landmarks = tracker.detect(rgb_image, time.time() * 1000.0)

            image_center = (
                int(round(intrinsics.ppx)), int(round(intrinsics.ppy))
            )
            cv2.drawMarker(
                color_image, image_center, (255, 255, 0),
                cv2.MARKER_CROSS, 18, 2
            )

            status = "Show palm to camera"
            depth_m = 0.0
            hand_measurement_valid = False
            servo_speed = MIN_FOLLOW_TCP_SPEED
            marker_offset_debug = "Marker offset px: not detected"
            tcp_error_debug = "TCP correction mm: --"

            state_code, arm_state = arm.get_state()
            if state_code != 0:
                raise RuntimeError(f"xArm get_state failed with code {state_code}")
            if arm_state in (3, 4):
                raise RuntimeError(
                    f"xArm is paused/stopping (state {arm_state}); "
                    "clear the controller condition and restart."
                )
            tcp_pose = read_valid_tcp_pose(arm)
            if not within_workspace(tcp_pose):
                raise RuntimeError(
                    "Measured TCP pose left WORKSPACE_LIMITS; stopping following."
                )
            servo_target = tcp_pose.copy()

            if pixel is not None:
                tracker.draw(color_image, landmarks, pixel)
                marker_error_px = np.asarray([
                    float(pixel[0]) - float(intrinsics.ppx),
                    float(pixel[1]) - float(intrinsics.ppy),
                ])
                marker_offset_debug = (
                    f"Marker error px: dx={marker_error_px[0]:.0f}, "
                    f"dy={marker_error_px[1]:.0f}"
                )
                depth_m = robust_depth_at(
                    depth_frame, pixel[0], pixel[1], width, height
                )
                if depth_m > 0:
                    hand_measurement_valid = True
                    loss_started_at = None
                    observation = np.array(
                        [pixel[0], pixel[1], depth_m], dtype=float
                    )

                    if hand_samples and not follow_started:
                        previous = np.median(np.asarray(hand_samples), axis=0)
                        pixel_jump = np.linalg.norm(
                            observation[:2] - previous[:2]
                        )
                        depth_jump = abs(observation[2] - previous[2])
                        if (pixel_jump > INITIAL_STABILITY_PIXELS or
                                depth_jump > INITIAL_STABILITY_DEPTH_M):
                            hand_samples.clear()
                    hand_samples.append(observation)

                    if len(hand_samples) < STABLE_FRAMES:
                        status = (
                            f"Stabilizing hand: {len(hand_samples)}/"
                            f"{STABLE_FRAMES}"
                        )
                    else:
                        follow_started = True
                        filtered = np.median(
                            np.asarray(hand_samples), axis=0
                        )
                        filtered_error = np.array([
                            filtered[0] - intrinsics.ppx,
                            filtered[1] - intrinsics.ppy,
                        ], dtype=float)
                        filtered_error[
                            np.abs(filtered_error) < PIXEL_DEADZONE_PX
                        ] = 0.0

                        lateral_delta = lateral_servo_correction(
                            jacobian_ref,
                            reference_depth_m,
                            float(filtered[2]),
                            filtered_error,
                        )
                        vertical_error = (
                            HAND_HEIGHT_ABOVE_MM
                            + camera_ray_base[2] * float(filtered[2]) * 1000.0
                        )
                        if abs(vertical_error) < TARGET_DEADZONE_MM:
                            vertical_error = 0.0
                        else:
                            vertical_error *= VERTICAL_GAIN

                        desired_delta = np.array([
                            lateral_delta[0],
                            lateral_delta[1],
                            vertical_error,
                        ])
                        tcp_goal = tcp_pose.copy()
                        tcp_goal[:3] += desired_delta
                        camera_center_base, rotation_base_tcp = camera_center_in_base(
                            tcp_pose, translation_tcp_cam
                        )
                        camera_goal = camera_center_base + desired_delta
                        tcp_error_debug = (
                            "TCP correction mm: "
                            f"{np.round(desired_delta).astype(int).tolist()}"
                        )
                        status = (
                            f"Visual servo | depth {filtered[2]:.3f} m | "
                            f"camera height target {HAND_HEIGHT_ABOVE_MM:.0f} mm"
                        )

                        if not within_workspace(camera_goal):
                            status = "Camera target outside workspace; holding"
                        elif not within_workspace(tcp_goal):
                            status = "TCP target outside workspace; holding"
                        elif np.linalg.norm(desired_delta) <= TARGET_DEADZONE_MM:
                            status = "At target"
                        else:
                            servo_speed = speed_for_target(
                                tcp_goal[:3],
                                filtered_error,
                                width,
                                height,
                                (intrinsics.ppx, intrinsics.ppy),
                            )
                            elapsed = time.monotonic() - last_servo_command_at
                            update_dt = min(
                                max(elapsed, MIN_SERVO_UPDATE_DT_S),
                                MAX_SERVO_UPDATE_DT_S,
                            )
                            max_step = servo_speed * update_dt
                            command_xyz = limit_target_step(
                                tcp_pose[:3], tcp_goal[:3], max_step
                            )
                            if within_workspace(command_xyz):
                                servo_target = np.concatenate(
                                    (command_xyz, tcp_pose[3:6])
                                )
                                status += f" | streaming {servo_speed:.0f} mm/s"
                            else:
                                status = "Limited TCP step outside workspace; holding"
                else:
                    status = "Palm depth invalid; holding current pose"
            elif follow_started:
                status = "Palm lost; holding current pose"

            if follow_started and not hand_measurement_valid:
                if loss_started_at is None:
                    loss_started_at = time.monotonic()
                    hand_samples.clear()
                    print(
                        "[INFO] Hand lost or depth invalid; holding the current "
                        f"pose for up to {HAND_RETURN_TIMEOUT_S:.0f} seconds."
                    )
                elapsed_loss = time.monotonic() - loss_started_at
                remaining = max(0.0, HAND_RETURN_TIMEOUT_S - elapsed_loss)
                status = f"Hand missing; holding position. Return within {remaining:.0f}s"
                if elapsed_loss >= HAND_RETURN_TIMEOUT_S:
                    print(
                        f"[STOP] Hand did not return within "
                        f"{HAND_RETURN_TIMEOUT_S:.0f} seconds; exiting."
                    )
                    break
            elif follow_started and loss_started_at is None and len(hand_samples) < STABLE_FRAMES:
                status = f"Hand reacquired; stabilizing: {len(hand_samples)}/{STABLE_FRAMES}"

            result = arm.set_servo_cartesian(
                servo_target.tolist(),
                speed=servo_speed,
                is_radian=False,
                is_tool_coord=False,
            )
            if result != 0:
                raise RuntimeError(
                    f"xArm rejected set_servo_cartesian with code {result}"
                )
            last_servo_command_at = time.monotonic()

            cv2.putText(
                color_image, f"Depth: {depth_m:.3f} m",
                (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
            )
            cv2.putText(
                color_image, status, (15, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1
            )
            cv2.putText(
                color_image, marker_offset_debug, (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
            )
            cv2.putText(
                color_image, tcp_error_debug, (15, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
            )
            cv2.imshow(window_name, color_image)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    except Exception as exc:
        print(f"\n[ERROR] Hand-following stopped: {exc}")
    finally:
        if pipeline_started and pipeline is not None:
            try:
                pipeline.stop()
            except Exception as exc:
                print(f"[WARNING] Could not stop RealSense pipeline cleanly: {exc}")
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        if tracker is not None:
            try:
                tracker.close()
            except Exception as exc:
                print(f"[WARNING] Could not close hand tracker cleanly: {exc}")
        if arm is not None:
            safe_shutdown(arm)
        print("[INFO] Hand-following resources closed.")


if __name__ == "__main__":
    main()
