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
- R_TCP_CAM / T_TCP_CAM are placeholders; replace them with measured
  calibration before running on hardware.
"""

import os
import time
import math
import cv2
import numpy as np

from robot_utils import connect_robot, safe_shutdown, is_within_limits
from config import WORKSPACE_LIMITS, JOINT_READY_POSE, DEFAULT_TCP_SPEED

# Try importing RealSense SDK; fail gracefully with a clear message.
try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

# -----------------------------------------------------------------------------
# Eye-in-hand calibration (PLACEHOLDERS - replace with measured values)
# -----------------------------------------------------------------------------
# Camera pose relative to the robot TCP.  T_TCP_CAM includes the camera's
# X/Y/Z offset from the gripper, in millimeters.
R_TCP_CAM = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
])
T_TCP_CAM = np.array([0.0, 0.0, 0.0])

# Optional TCP-to-suction-nozzle XY offset in millimeters.
TOOL_OFFSET_XY = (0.0, 0.0)

# -----------------------------------------------------------------------------
# Following parameters (all in mm unless noted)
# -----------------------------------------------------------------------------
HAND_Z_OFFSET_INITIAL = 500.0   # first hover height above detected hand
HAND_Z_OFFSET_TRACK   = 200.0   # constant follow height above hand
LIMIT_SLOW_MARGIN     = 50.0    # slow down within this distance of any limit
SLOWDOWN_FACTOR       = 0.5
MIN_DEPTH_M           = 0.05    # ignore depth readings below 5 cm
TARGET_DEADZONE_MM    = 5.0     # do not re-command if target moved < 5 mm
MIN_COMMAND_INTERVAL  = 0.10    # seconds between motion commands

# MediaPipe Tasks model path (only used if the legacy Solutions API is absent).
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

    def detect(self, rgb_image, timestamp_ms):
        mp_image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=rgb_image,
        )

        # detect_for_video requires strictly increasing timestamps.
        timestamp_ms = max(int(timestamp_ms), self.last_timestamp + 1)
        self.last_timestamp = timestamp_ms

        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return None, None

        landmarks = result.hand_landmarks[0]
        lm = landmarks[9]  # middle finger MCP
        h, w = rgb_image.shape[:2]
        return (int(lm.x * w), int(lm.y * h)), landmarks

    def draw(self, image, landmarks):
        if landmarks is None:
            return

        h, w = image.shape[:2]
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for start, end in HAND_CONNECTIONS:
            cv2.line(image, points[start], points[end], (0, 255, 0), 2)
        for point in points:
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


def clamp_to_workspace(x, y, z):
    """Clamp a target so it never violates the safety boundaries."""
    x = max(WORKSPACE_LIMITS["x_min"], min(WORKSPACE_LIMITS["x_max"], x))
    y = max(WORKSPACE_LIMITS["y_min"], min(WORKSPACE_LIMITS["y_max"], y))
    z = max(WORKSPACE_LIMITS["z_min"], min(WORKSPACE_LIMITS["z_max"], z))
    return x, y, z


def speed_for_target(x, y, z, base_speed=DEFAULT_TCP_SPEED):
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
    print("=" * 65)
    print(" xArm 6: Example 08 - Hand Following")
    print("=" * 65)

    if rs is None:
        print("\n[ERROR] pyrealsense2 is not installed. Run: pip install pyrealsense2")
        return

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

    # -------------------------------------------------------------------------
    # Connect to robot (real or mock)
    # -------------------------------------------------------------------------
    arm = connect_robot()
    current_target = None
    last_command_time = 0.0

    try:
        # ---------------------------------------------------------------------
        # Wait for the first hand detection, then move to the initial hover pose
        # ---------------------------------------------------------------------
        print("\n[INFO] Show your hand to the camera. Initial hover will be "
              f"{HAND_Z_OFFSET_INITIAL:.0f} mm above the first detected hand.")
        print("[INFO] Press 'q' or ESC to stop.\n")

        initial_hover_set = False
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

            # Eye-in-hand: the camera moves with the TCP, so use the current pose.
            code, tcp_pose = arm.get_position()
            if code != 0:
                print(f"[WARN] Could not read TCP pose (code={code}); skipping frame.")
                continue

            pixel, landmarks = tracker.detect(rgb_image, timestamp_ms)

            if pixel is not None:
                cx, cy = pixel
                depth_m = robust_depth_at(depth_frame, cx, cy, width, height)

                tracker.draw(color_image, landmarks)
                cv2.drawMarker(color_image, (cx, cy), (0, 0, 255),
                               cv2.MARKER_CROSS, 16, 2)

                if depth_m > 0:
                    cam_x, cam_y, cam_z = deproject_to_camera_frame(
                        intrinsics, cx, cy, depth_m
                    )
                    hand_x, hand_y, hand_z = camera_to_robot_coordinates(
                        (cam_x, cam_y, cam_z), tcp_pose
                    )

                    info = (f"Hand robot: ({hand_x:.0f}, {hand_y:.0f}, {hand_z:.0f}) mm"
                            f" | depth={depth_m:.3f} m")
                    cv2.putText(color_image, info, (15, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

                    if not initial_hover_set:
                        # Initial pose: 500 mm above the first detected hand.
                        target_x = hand_x + TOOL_OFFSET_XY[0]
                        target_y = hand_y + TOOL_OFFSET_XY[1]
                        target_z = hand_z + HAND_Z_OFFSET_INITIAL
                        target_x, target_y, target_z = clamp_to_workspace(
                            target_x, target_y, target_z
                        )
                        if not is_within_limits(target_x, target_y, target_z):
                            print("[ABORT] Initial hover target is outside workspace limits!")
                            break

                        print(f"[INIT] Hand at robot base: ({hand_x:.1f}, {hand_y:.1f}, "
                              f"{hand_z:.1f}) mm")
                        print(f"[INIT] Moving to initial hover: ({target_x:.1f}, "
                              f"{target_y:.1f}, {target_z:.1f}) mm")
                        arm.set_position(
                            x=target_x, y=target_y, z=target_z,
                            roll=180.0, pitch=0.0, yaw=0.0,
                            speed=DEFAULT_TCP_SPEED, wait=True,
                        )
                        current_target = (target_x, target_y, target_z)
                        initial_hover_set = True
                        last_command_time = time.time()
                    else:
                        # Follow mode: stay 200 mm above the hand.
                        target_x = hand_x + TOOL_OFFSET_XY[0]
                        target_y = hand_y + TOOL_OFFSET_XY[1]
                        target_z = hand_z + HAND_Z_OFFSET_TRACK
                        target_x, target_y, target_z = clamp_to_workspace(
                            target_x, target_y, target_z
                        )

                        speed = speed_for_target(target_x, target_y, target_z)

                        now = time.time()
                        moved_enough = (
                            current_target is None or
                            math.dist(current_target, (target_x, target_y, target_z))
                            > TARGET_DEADZONE_MM
                        )
                        if moved_enough and (now - last_command_time) >= MIN_COMMAND_INTERVAL:
                            print(f"[FOLLOW] Target: ({target_x:.1f}, {target_y:.1f}, "
                                  f"{target_z:.1f}) mm | speed={speed:.1f} mm/s")
                            arm.set_position(
                                x=target_x, y=target_y, z=target_z,
                                roll=180.0, pitch=0.0, yaw=0.0,
                                speed=speed, wait=False,
                            )
                            current_target = (target_x, target_y, target_z)
                            last_command_time = now

            cv2.imshow(window_name, color_image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

        print("\n[INFO] Exiting follow loop.")

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        print("[INFO] Stopping camera...")
        pipeline.stop()
        cv2.destroyAllWindows()
        tracker.close()
        safe_shutdown(arm)


if __name__ == "__main__":
    main()
