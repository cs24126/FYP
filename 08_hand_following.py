"""
Example 08: Eye-in-hand RealSense hand following with the UFACTORY xArm 6.

The D435i tracks the center of the palm. The camera optical center is commanded
to remain 200 mm above that point in robot-base Z. This demo does not load or
depend on output from 09_eye_in_hand_calibration.py. The camera-to-TCP transform
uses the known mount offset below. Marker-relative camera coordinates are mapped
with the empirical quadrant sign mask [+1, -1, -1, +1] (top-left, top-right,
bottom-left, bottom-right). RealSense intrinsics are read directly from the stream.

Requires the MediaPipe Tasks model file. Set HAND_MODEL_PATH to its location or
place hand_landmarker.task in the repository root.
"""

import os
import time
from collections import deque

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "OpenCV and NumPy are required. Install project dependencies with "
        "'python -m pip install -r requirements.txt'."
    ) from exc

from config import WORKSPACE_LIMITS
from mock_xarm import MockXArmAPI
from robot_utils import connect_robot, safe_shutdown

try:
    import pyrealsense2 as rs
except (ImportError, OSError):
    rs = None


# Tracking parameters (mm unless noted).
HAND_HEIGHT_ABOVE_MM = 200.0
FOLLOW_TCP_SPEED = 40.0
SLOW_TCP_SPEED = 20.0
SLOWDOWN_MARGIN_MM = 50.0
# D435i can return usable close-range samples below the 200 mm follow height.
# The robust patch rejects zero/out-of-range pixels; if it still has no depth,
# the controller holds rather than inventing a hand position.
MIN_DEPTH_M = 0.10
MAX_DEPTH_M = 2.0
DEPTH_PATCH_RADIUS = 4
TARGET_DEADZONE_MM = 4.0
MAX_SERVO_UPDATE_DT_S = 0.05
MIN_SERVO_UPDATE_DT_S = 0.01
STABLE_FRAMES = 5
STABILITY_RADIUS_MM = 40.0
HAND_JUMP_REJECT_MM = 100.0
HAND_LOSS_TIMEOUT_S = 0.5

# Empirical lateral correction for the observed quadrant-dependent image
# response. Order: top-left, top-right, bottom-left, bottom-right.
QUADRANT_SIGN_MASK = {
    "top_left": 1.0,
    "top_right": -1.0,
    "bottom_left": -1.0,
    "bottom_right": 1.0,
}
QUADRANT_SWITCH_MARGIN_PX = 12.0

# Camera optical-center position in the configured robot TCP frame.
# Based on the supplied mount offset: x=50 mm, z=100 mm from the TCP.
T_TCP_CAM_MM = np.array([50.0, 0.0, 100.0], dtype=float)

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


def quadrant_sign_for_pixel(pixel, image_center, previous_sign=None):
    """Return quadrant mask sign, with a small hysteresis band near image axes."""
    dx = float(pixel[0]) - float(image_center[0])
    dy = float(pixel[1]) - float(image_center[1])
    if (previous_sign is not None and
            (abs(dx) < QUADRANT_SWITCH_MARGIN_PX or
             abs(dy) < QUADRANT_SWITCH_MARGIN_PX)):
        return previous_sign
    if dy < 0:
        return QUADRANT_SIGN_MASK["top_left" if dx < 0 else "top_right"]
    return QUADRANT_SIGN_MASK["bottom_left" if dx < 0 else "bottom_right"]


def camera_point_to_base(camera_point_m, tcp_pose, translation_tcp_cam_mm,
                         quadrant_sign):
    """Map the hand point into base mm with a quadrant-specific X/Y correction.

    p_camera_center_base = t_base_tcp + R_base_tcp @ t_tcp_cam
    p_hand_base = p_camera_center_base
        + quadrant_sign * [-x_camera, -y_camera, 0]
        + [0, 0, -z_camera]
    """
    camera_point_mm = np.asarray(camera_point_m, dtype=float) * 1000.0
    rotation_base_tcp = rpy_to_matrix(*tcp_pose[3:6])
    camera_center_base = (
        rotation_base_tcp @ translation_tcp_cam_mm
        + np.asarray(tcp_pose[:3], dtype=float)
    )
    camera_offset_base = np.array([
        quadrant_sign * -camera_point_mm[0],
        quadrant_sign * -camera_point_mm[1],
        -camera_point_mm[2],
    ])
    point_base = camera_center_base + camera_offset_base
    return point_base, rotation_base_tcp


def camera_goal_to_tcp_goal(camera_goal_base, tcp_pose, rotation_base_tcp,
                            translation_tcp_cam_mm):
    """Find the TCP XYZ that places the camera optical center at a base target."""
    camera_offset_base = rotation_base_tcp @ translation_tcp_cam_mm
    tcp_xyz = np.asarray(camera_goal_base, dtype=float) - camera_offset_base
    return np.concatenate((tcp_xyz, np.asarray(tcp_pose[3:6], dtype=float)))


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


def speed_for_target(target_xyz):
    """Slow down near configured workspace boundaries."""
    x, y, z = target_xyz
    margins = (
        x - WORKSPACE_LIMITS["x_min"], WORKSPACE_LIMITS["x_max"] - x,
        y - WORKSPACE_LIMITS["y_min"], WORKSPACE_LIMITS["y_max"] - y,
        z - WORKSPACE_LIMITS["z_min"], WORKSPACE_LIMITS["z_max"] - z,
    )
    return SLOW_TCP_SPEED if min(margins) < SLOWDOWN_MARGIN_MM else FOLLOW_TCP_SPEED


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


def deproject_pixel(intrinsics, pixel, depth_m):
    """Convert a color pixel and aligned depth to a camera-frame point in meters."""
    point = rs.rs2_deproject_pixel_to_point(
        intrinsics, [int(pixel[0]), int(pixel[1])], float(depth_m)
    )
    result = np.asarray(point, dtype=float)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError("RealSense returned an invalid deprojected point")
    return result


def read_valid_tcp_pose(arm):
    code, pose = arm.get_position()
    if code != 0:
        raise RuntimeError(f"xArm get_position failed with code {code}")
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise RuntimeError("xArm returned an invalid TCP pose")
    return pose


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
    print("[MOUNT] Applying the lateral quadrant sign mask [+1, -1, -1, +1].")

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

        print("\n[SAFETY CHECK]")
        print("- The 200 mm offset is vertical robot-base Z, from hand to camera center.")
        print("- Lateral marker correction uses [+1, -1, -1, +1] by image quadrant.")
        print("- Update the mount constants in this file if the physical setup differs.")
        print("- RealSense depth and color intrinsics come from the live camera stream.")
        print("- Targets outside WORKSPACE_LIMITS are rejected, never clamped.")
        print("- Hand loss for 0.5 s stops the follow loop; restart to resume.")
        print("- The vacuum is verified off and will not be actuated by this demo.")
        print("- Close-range D435i depth can be unreliable; invalid depth means no motion.")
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
        starting_pose = read_valid_tcp_pose(arm)
        if not within_workspace(starting_pose):
            raise RuntimeError(
                "Current TCP pose is outside WORKSPACE_LIMITS; move the arm "
                "to a safe in-workspace pose before starting."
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
        last_quadrant_sign = None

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
            servo_target = None
            servo_speed = FOLLOW_TCP_SPEED
            marker_offset_debug = "Marker offset px: not detected"
            tcp_error_debug = "TCP goal error mm: --"

            state_code, arm_state = arm.get_state()
            if state_code != 0:
                raise RuntimeError(f"xArm get_state failed with code {state_code}")
            if arm_state in (3, 4):
                raise RuntimeError(
                    f"xArm is paused/stopping (state {arm_state}); "
                    "clear the controller condition and restart."
                )
            # Servo mode is deliberately updated while the arm is moving.
            # Each image is transformed with the latest measured TCP pose.
            tcp_pose = read_valid_tcp_pose(arm)
            if not within_workspace(tcp_pose):
                raise RuntimeError(
                    "Measured TCP pose left WORKSPACE_LIMITS; stopping following."
                )
            servo_target = tcp_pose.copy()

            if pixel is not None:
                tracker.draw(color_image, landmarks, pixel)
                quadrant_sign = quadrant_sign_for_pixel(
                    pixel, image_center, last_quadrant_sign
                )
                quadrant_changed = (
                    last_quadrant_sign is not None
                    and quadrant_sign != last_quadrant_sign
                )
                if quadrant_changed:
                    hand_samples.clear()
                last_quadrant_sign = quadrant_sign
                marker_offset_debug = (
                    f"Marker offset px: dx={pixel[0] - image_center[0]}, "
                    f"dy={pixel[1] - image_center[1]}, q={quadrant_sign:+.0f}"
                )
                depth_m = robust_depth_at(
                    depth_frame, pixel[0], pixel[1], width, height
                )
                if depth_m > 0:
                    loss_started_at = None
                    camera_point_m = deproject_pixel(
                        intrinsics, pixel, depth_m
                    )
                    hand_base, rotation_base_tcp = camera_point_to_base(
                        camera_point_m,
                        tcp_pose,
                        translation_tcp_cam,
                        quadrant_sign,
                    )

                    if hand_samples:
                        previous_center = np.median(
                            np.asarray(hand_samples), axis=0
                        )
                        jump_limit = (
                            STABILITY_RADIUS_MM
                            if not follow_started
                            else HAND_JUMP_REJECT_MM
                        )
                        if np.linalg.norm(hand_base - previous_center) > jump_limit:
                            hand_samples.clear()
                            status = "Hand position jump; reacquiring stable palm"
                    hand_samples.append(hand_base)

                    if len(hand_samples) < STABLE_FRAMES:
                        prefix = "Quadrant changed; " if quadrant_changed else ""
                        status = (
                            f"{prefix}stabilizing hand: "
                            f"{len(hand_samples)}/{STABLE_FRAMES}"
                        )
                    else:
                        follow_started = True
                        filtered_hand = np.median(
                            np.asarray(hand_samples), axis=0
                        )
                        target_camera_base = filtered_hand + np.array(
                            [0.0, 0.0, HAND_HEIGHT_ABOVE_MM]
                        )
                        tcp_goal = camera_goal_to_tcp_goal(
                            target_camera_base,
                            tcp_pose,
                            rotation_base_tcp,
                            translation_tcp_cam,
                        )
                        tcp_error = tcp_goal[:3] - tcp_pose[:3]
                        tcp_error_debug = (
                            "TCP goal error mm: "
                            f"{np.round(tcp_error).astype(int).tolist()}"
                        )
                        status = (
                            "Palm base "
                            f"{np.round(filtered_hand).astype(int).tolist()} mm; "
                            f"camera goal {np.round(target_camera_base).astype(int).tolist()} mm"
                        )

                        if not within_workspace(target_camera_base):
                            status = "Camera target outside workspace; holding"
                        elif not within_workspace(tcp_goal):
                            status = "TCP target outside workspace; holding"
                        else:
                            goal_distance = float(np.linalg.norm(
                                tcp_goal[:3] - tcp_pose[:3]
                            ))
                            if goal_distance <= TARGET_DEADZONE_MM:
                                status = "At target"
                            else:
                                servo_speed = speed_for_target(tcp_goal[:3])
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
                                    status += (
                                        f" | streaming {servo_speed:.0f} mm/s"
                                    )
                                else:
                                    status = "Limited TCP step outside workspace; holding"
                else:
                    status = "Palm depth invalid; holding current pose"
                    if follow_started and loss_started_at is None:
                        loss_started_at = time.monotonic()
            elif follow_started:
                status = "Palm lost; holding current pose"
                if loss_started_at is None:
                    loss_started_at = time.monotonic()

            if follow_started and loss_started_at is not None:
                if time.monotonic() - loss_started_at >= HAND_LOSS_TIMEOUT_S:
                    status = "Palm lost; stopping arm and requiring manual restart"
                    print(f"[STOP] {status}")
                    try:
                        stop_code = arm.set_state(3)
                        if stop_code != 0:
                            print(f"[WARNING] xArm pause returned {stop_code}")
                    except Exception as exc:
                        print(f"[WARNING] Could not pause xArm after hand loss: {exc}")
                    break

            # Stream a fresh setpoint every camera frame. If no safe target was
            # computed, servo_target remains the measured pose to hold position.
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
