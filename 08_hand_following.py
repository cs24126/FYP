"""
Example 08: Real-Time Hand Following (RealSense D435 + xArm 6)
---------------------------------------------------------------
Tracks a hand in 3D using MediaPipe + RealSense depth, transforms the hand
position into robot base coordinates, and moves the TCP so it stays a fixed
height above the hand.  Speed is reduced near the workspace boundaries.

MediaPipe backend:
- Tasks HandLandmarker API (mediapipe.tasks).  This backend needs a
  hand_landmarker.task model file.  Set HAND_MODEL_PATH or place the file
  in the repo root.

Assumptions:
- Eye-in-hand camera mounted on the robot/gripper (same setup as 07).
- TCP points straight down: roll=180, pitch=0, yaw=0.
- "50 cm above initial position" is interpreted as an initial hover pose
  500 mm above the first detected hand.  Change HAND_Z_OFFSET_INITIAL if you
  meant the robot's own start pose instead.
- Real operation requires a confirmed camera-to-TCP transform from
  camera_calibration.json; module defaults are mock-only.
"""

import os
import time
import math
import cv2
import numpy as np

from robot_utils import connect_robot, safe_shutdown
from config import WORKSPACE_LIMITS
from camera_calibration import compare_color_intrinsics, load_eye_in_hand_calibration

# Try importing RealSense SDK; fail gracefully with a clear message.
try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

# -----------------------------------------------------------------------------
# Eye-in-hand calibration defaults (mock-only; real operation loads JSON)
# -----------------------------------------------------------------------------
# Camera pose relative to the robot TCP. The calibration file replaces these.
R_TCP_CAM = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
])
T_TCP_CAM = np.array([50.0, 0.0, -100.0])  # optical center in TCP coordinates, mm

# -----------------------------------------------------------------------------
# Following parameters (all in mm unless noted)
# -----------------------------------------------------------------------------
HAND_Z_OFFSET_INITIAL = 500.0   # first hover height above detected hand
HAND_Z_OFFSET_TRACK   = 200.0   # constant follow height above hand
CENTERING_GAIN        = 0.5     # proportion of camera-frame lateral error corrected per update
CENTER_DEADZONE_PIXELS = 8      # ignore small image-center jitter
FOLLOW_TCP_SPEED      = 40.0    # conservative tracking speed, mm/s
LIMIT_SLOW_MARGIN     = 50.0    # slow down within this distance of any limit
SLOWDOWN_FACTOR       = 0.5
MIN_DEPTH_M           = 0.25    # reject unreliable D435i near-field depth
TARGET_DEADZONE_MM    = 10.0    # ignore smaller changes
MIN_COMMAND_INTERVAL  = 0.25    # seconds between motion commands
MAX_COMMAND_STEP_MM   = 30.0    # limit each asynchronous move
STABLE_INITIAL_FRAMES = 5       # require stable hand depth before first move
INITIAL_STABILITY_MM  = 40.0    # reject initial detections that jump this far

# MediaPipe Tasks model path.
HAND_MODEL_PATH = os.getenv("HAND_MODEL_PATH", "hand_landmarker.task")

# Standard 21-point MediaPipe hand connections, used by the Tasks backend.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class TasksHandTracker:
    """MediaPipe HandLandmarker using the newer mediapipe.tasks API."""

    def __init__(self, model_path=HAND_MODEL_PATH):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.model_path = model_path

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"MediaPipe Tasks model not found: {self.model_path}. "
                "Download hand_landmarker.task and/or set HAND_MODEL_PATH."
            )

        base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp = -1
        self.last_side = 0
        self.last_pad_x = 0
        self.last_pad_y = 0

    def detect(self, rgb_image, timestamp_ms):
        height, width = rgb_image.shape[:2]
        side = max(height, width)
        self.last_pad_x = (side - width) // 2
        self.last_pad_y = (side - height) // 2
        self.last_side = side

        square_image = np.zeros((side, side, 3), dtype=rgb_image.dtype)
        square_image[
            self.last_pad_y:self.last_pad_y + height,
            self.last_pad_x:self.last_pad_x + width,
        ] = rgb_image

        mp_image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=square_image,
        )

        # detect_for_video requires strictly increasing timestamps.
        timestamp_ms = max(int(timestamp_ms), self.last_timestamp + 1)
        self.last_timestamp = timestamp_ms

        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return None, None

        landmarks = result.hand_landmarks[0]
        lm = landmarks[9]  # middle finger MCP
        cx = int(lm.x * side) - self.last_pad_x
        cy = int(lm.y * side) - self.last_pad_y
        if not (0 <= cx < width and 0 <= cy < height):
            return None, None
        return (cx, cy), landmarks

    def draw(self, image, landmarks):
        if landmarks is None:
            return

        height, width = image.shape[:2]
        points = [
            (int(lm.x * self.last_side) - self.last_pad_x,
             int(lm.y * self.last_side) - self.last_pad_y)
            for lm in landmarks
        ]
        for start, end in HAND_CONNECTIONS:
            x1, y1 = points[start]
            x2, y2 = points[end]
            if (0 <= x1 < width and 0 <= y1 < height and
                    0 <= x2 < width and 0 <= y2 < height):
                cv2.line(image, points[start], points[end], (0, 255, 0), 2)
        for point in points:
            if 0 <= point[0] < width and 0 <= point[1] < height:
                cv2.circle(image, point, 3, (0, 0, 255), -1)

    def close(self):
        self.landmarker.close()


def create_hand_tracker():
    """Create the MediaPipe Tasks hand tracker."""
    try:
        return TasksHandTracker()
    except Exception as exc:
        raise RuntimeError(
            f"MediaPipe Tasks hand tracking could not start: {exc}"
        ) from exc


def rpy_to_matrix(roll_deg, pitch_deg, yaw_deg):
    """Convert xArm roll/pitch/yaw in degrees to a rotation matrix."""
    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)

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


def camera_to_robot_coordinates(cam_point_m, tcp_pose):
    """
    Transform a camera-frame point (meters) into the robot base frame (mm)
    using the current TCP pose for an eye-in-hand camera.
    """
    cam_point_mm = np.array(cam_point_m) * 1000.0
    tcp_point_mm = R_TCP_CAM @ cam_point_mm + T_TCP_CAM

    x, y, z, roll, pitch, yaw = tcp_pose
    base_rotation = rpy_to_matrix(roll, pitch, yaw)
    base_translation = np.array([x, y, z])

    robot_point = base_rotation @ tcp_point_mm + base_translation
    return float(robot_point[0]), float(robot_point[1]), float(robot_point[2])


def within_workspace(point):
    """Return whether an XYZ target is inside configured limits, without clamping."""
    x, y, z = point
    return (
        WORKSPACE_LIMITS["x_min"] <= x <= WORKSPACE_LIMITS["x_max"] and
        WORKSPACE_LIMITS["y_min"] <= y <= WORKSPACE_LIMITS["y_max"] and
        WORKSPACE_LIMITS["z_min"] <= z <= WORKSPACE_LIMITS["z_max"]
    )


def limit_target_step(current_xyz, goal_xyz, max_step_mm=MAX_COMMAND_STEP_MM):
    """Limit one command's translation to avoid sudden jumps from bad detections."""
    current = np.asarray(current_xyz, dtype=float)
    goal = np.asarray(goal_xyz, dtype=float)
    delta = goal - current
    distance = float(np.linalg.norm(delta))
    if distance > max_step_mm:
        delta *= max_step_mm / distance
    return tuple(current + delta)


def speed_for_target(x, y, z, base_speed=FOLLOW_TCP_SPEED):
    """Return base_speed halved when the target is close to any workspace limit."""
    margins = [
        x - WORKSPACE_LIMITS["x_min"], WORKSPACE_LIMITS["x_max"] - x,
        y - WORKSPACE_LIMITS["y_min"], WORKSPACE_LIMITS["y_max"] - y,
        z - WORKSPACE_LIMITS["z_min"], WORKSPACE_LIMITS["z_max"] - z,
    ]
    if min(margins) < LIMIT_SLOW_MARGIN:
        return base_speed * SLOWDOWN_FACTOR
    return base_speed


def robust_depth_at(depth_frame, cx, cy, frame_width, frame_height, patch_radius=4):
    """Median depth in a small window around (cx, cy), in meters."""
    depths = []
    for dy in range(-patch_radius, patch_radius + 1):
        for dx in range(-patch_radius, patch_radius + 1):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < frame_width and 0 <= ny < frame_height:
                d = depth_frame.get_distance(int(nx), int(ny))
                if d > MIN_DEPTH_M:
                    depths.append(d)
    return float(np.median(depths)) if depths else 0.0


def deproject_to_camera_frame(intrinsics, u, v, depth_m):
    """2D pixel + depth -> 3D camera coordinates (meters)."""
    if intrinsics is None or depth_m <= 0:
        return 0.0, 0.0, 0.0
    point = rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], depth_m)
    return point[0], point[1], point[2]


def main():
    global R_TCP_CAM, T_TCP_CAM

    print("=" * 65)
    print(" xArm 6: Example 08 - Hand Following")
    print("=" * 65)

    if rs is None:
        print("\n[ERROR] pyrealsense2 is not installed. Run: pip install pyrealsense2")
        return

    try:
        calibration = load_eye_in_hand_calibration(require_confirmed=True)
    except Exception as exc:
        print(f"\n[ABORT] Invalid camera calibration file: {exc}")
        return
    if calibration is None:
        print("\n[ABORT] No confirmed eye-in-hand calibration found in camera_calibration.json.")
        print("Run 09_eye_in_hand_calibration.py and confirm its validation result first.")
        return
    R_TCP_CAM, T_TCP_CAM, calibration_data = calibration

    try:
        tracker = create_hand_tracker()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        print("If you are using the MediaPipe Tasks backend, download")
        print("hand_landmarker.task and set HAND_MODEL_PATH to its path.")
        return

    # -------------------------------------------------------------------------
    # Start RealSense pipeline (aligned depth to color)
    # -------------------------------------------------------------------------
    print("\n[INFO] Starting RealSense D435 pipeline...")
    pipeline = rs.pipeline()
    cfg = rs.config()
    width, height, fps = 640, 480, 30
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    profile = pipeline.start(cfg)
    align = rs.align(rs.stream.color)
    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intrinsics = color_profile.get_intrinsics()
    print(f"[INFO] Intrinsics: fx={intrinsics.fx:.1f}, fy={intrinsics.fy:.1f}, "
          f"ppx={intrinsics.ppx:.1f}, ppy={intrinsics.ppy:.1f}")

    intrinsics_match, intrinsics_message = compare_color_intrinsics(
        calibration_data, intrinsics, width, height
    )
    if not intrinsics_match:
        print(f"[ABORT] {intrinsics_message}. Re-run 09 with this stream profile.")
        pipeline.stop()
        tracker.close()
        return

    arm = connect_robot()
    pipeline_started = True
    try:
        print("\n[INFO] Show your hand to the camera. Initial hover will be "
              f"{HAND_Z_OFFSET_INITIAL:.0f} mm above it.")
        print("[INFO] Targets outside the workspace are rejected, not clamped.")
        print(f"[CALIBRATION] Loaded T_TCP_CAM={T_TCP_CAM.tolist()} mm")
        print("[INFO] Press 'q' or ESC to stop.\n")

        initial_samples = []
        tracking_started = False
        initial_hover_reached = False
        last_command_time = 0.0
        window_name = "Hand Following - RealSense"
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            timestamp_ms = int(time.time() * 1000)

            # Eye-in-hand: transform each camera measurement using the pose
            # corresponding to the current robot position.
            code, tcp_pose = arm.get_position()
            if code != 0:
                print(f"[WARN] Could not read TCP pose (code={code}); skipping frame.")
                continue

            pixel, landmarks = tracker.detect(rgb_image, timestamp_ms)
            goal_target = None
            status = "Show hand to camera"
            image_center = (int(round(intrinsics.ppx)), int(round(intrinsics.ppy)))
            cv2.drawMarker(color_image, image_center, (255, 255, 0),
                           cv2.MARKER_CROSS, 18, 2)

            if pixel is not None:
                cx, cy = pixel
                depth_m = robust_depth_at(depth_frame, cx, cy, width, height)
                tracker.draw(color_image, landmarks)
                cv2.drawMarker(color_image, (cx, cy), (0, 0, 255),
                               cv2.MARKER_CROSS, 16, 2)
                cv2.line(color_image, image_center, (cx, cy), (255, 255, 0), 1)

                if depth_m > 0:
                    cam_point = deproject_to_camera_frame(intrinsics, cx, cy, depth_m)
                    hand_xyz = camera_to_robot_coordinates(cam_point, tcp_pose)
                    hand_x, hand_y, hand_z = hand_xyz
                    pixel_error = (cx - image_center[0], cy - image_center[1])
                    status = (f"Hand base: {hand_x:.0f}, {hand_y:.0f}, {hand_z:.0f} mm; "
                              f"pixel error: {pixel_error[0]}, {pixel_error[1]}")

                    if not tracking_started:
                        sample = np.asarray(hand_xyz, dtype=float)
                        if initial_samples:
                            sample_center = np.median(np.asarray(initial_samples), axis=0)
                            if np.linalg.norm(sample - sample_center) > INITIAL_STABILITY_MM:
                                initial_samples.clear()
                        initial_samples.append(sample)
                        initial_samples = initial_samples[-STABLE_INITIAL_FRAMES:]
                        status = f"Stabilizing hand: {len(initial_samples)}/{STABLE_INITIAL_FRAMES}"
                        if len(initial_samples) >= STABLE_INITIAL_FRAMES:
                            tracking_started = True
                            print("[INFO] Stable hand depth acquired; starting visual following.")

                    if tracking_started:
                        camera_rotation_base = (
                            rpy_to_matrix(tcp_pose[3], tcp_pose[4], tcp_pose[5])
                            @ R_TCP_CAM
                        )
                        camera_error_mm = np.array([
                            cam_point[0] * 1000.0,
                            cam_point[1] * 1000.0,
                            0.0,
                        ])
                        if (abs(pixel_error[0]) <= CENTER_DEADZONE_PIXELS and
                                abs(pixel_error[1]) <= CENTER_DEADZONE_PIXELS):
                            camera_error_mm[:] = 0.0

                        base_correction = (
                            CENTERING_GAIN * camera_rotation_base @ camera_error_mm
                        )

                        height_offset = (HAND_Z_OFFSET_TRACK if initial_hover_reached
                                         else HAND_Z_OFFSET_INITIAL)
                        goal_target = (
                            tcp_pose[0] + float(base_correction[0]),
                            tcp_pose[1] + float(base_correction[1]),
                            hand_z + height_offset,
                        )

                        if not initial_hover_reached and not within_workspace(goal_target):
                            follow_target = (
                                tcp_pose[0] + float(base_correction[0]),
                                tcp_pose[1] + float(base_correction[1]),
                                hand_z + HAND_Z_OFFSET_TRACK,
                            )
                            if within_workspace(follow_target):
                                initial_hover_reached = True
                                goal_target = follow_target
                                status = "500 mm hover outside workspace; using 200 mm follow height"
                            else:
                                goal_target = None
                                status = "Both height targets outside workspace; holding"
                        elif not initial_hover_reached:
                            centered = (abs(pixel_error[0]) <= CENTER_DEADZONE_PIXELS and
                                        abs(pixel_error[1]) <= CENTER_DEADZONE_PIXELS)
                            at_hover_height = abs(tcp_pose[2] - goal_target[2]) <= 20.0
                            if centered and at_hover_height:
                                initial_hover_reached = True
                                goal_target = (
                                    tcp_pose[0] + float(base_correction[0]),
                                    tcp_pose[1] + float(base_correction[1]),
                                    hand_z + HAND_Z_OFFSET_TRACK,
                                )
                                status = "Centered initial hover reached; following at 200 mm"
                            else:
                                status = (f"Centering/raising; pixel error {pixel_error[0]}, "
                                          f"{pixel_error[1]}; base correction "
                                          f"{base_correction[0]:.1f}, {base_correction[1]:.1f} mm")
                        else:
                            status = (f"Following/centering; pixel error {pixel_error[0]}, "
                                      f"{pixel_error[1]}; base correction "
                                      f"{base_correction[0]:.1f}, {base_correction[1]:.1f} mm")

                    if goal_target is not None and within_workspace(goal_target):
                        now = time.time()
                        if now - last_command_time >= MIN_COMMAND_INTERVAL:
                            state_code, state = arm.get_state()
                            if state_code != 0:
                                status = f"Robot state read failed ({state_code}); holding"
                            elif state == 1:
                                status = "Arm moving; waiting before next target"
                            elif state in (3, 4):
                                print(f"[ABORT] Robot is paused/stopping (state={state}).")
                                break
                            else:
                                command_target = limit_target_step(
                                    tcp_pose[:3], goal_target
                                )
                                if (within_workspace(command_target) and
                                        math.dist(tcp_pose[:3], command_target) > TARGET_DEADZONE_MM):
                                    speed = speed_for_target(*command_target)
                                    result = arm.set_position(
                                        x=command_target[0], y=command_target[1], z=command_target[2],
                                        roll=tcp_pose[3], pitch=tcp_pose[4], yaw=tcp_pose[5],
                                        speed=speed, wait=False,
                                    )
                                    if result == 0:
                                        last_command_time = now
                                        status += f" | sent {speed:.0f} mm/s"
                                    else:
                                        print(f"[WARN] set_position returned {result} for {command_target}")
                                        status = f"Motion command rejected ({result}); holding"
                                else:
                                    status = "At target"
                    elif goal_target is not None:
                        status = "Target outside workspace; holding"

                    cv2.putText(color_image, f"Depth: {depth_m:.3f} m", (15, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                else:
                    status = "Hand detected but no valid depth; no motion"

            cv2.putText(color_image, status, (15, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow(window_name, color_image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

        print("\n[INFO] Exiting follow loop.")

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        print("[INFO] Stopping camera...")
        if pipeline_started:
            pipeline.stop()
        cv2.destroyAllWindows()
        tracker.close()
        safe_shutdown(arm)


if __name__ == "__main__":
    main()
