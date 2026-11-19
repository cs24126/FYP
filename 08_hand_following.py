"""
Example 08: Real-Time Hand Following (RealSense D435 + xArm 6)
---------------------------------------------------------------
Tracks a hand in 3D using MediaPipe Hands + RealSense depth, transforms the
hand position into robot base coordinates, and moves the TCP so it stays a
fixed height above the hand.  Speed is reduced when the target approaches the
workspace boundaries.

Assumptions:
- Fixed eye-to-hand camera (same setup as 07).
- TCP points straight down: roll=180, pitch=0, yaw=0.
- "50 cm above initial position" is interpreted as an initial hover pose
  500 mm above the first detected hand.  Change HAND_Z_OFFSET_INITIAL if you
  meant the robot's own start pose instead.
- R_CAM_TO_BASE / T_CAM_TO_BASE are placeholders; replace with your measured
  calibration before running on hardware.
"""

import time
import math
import cv2
import numpy as np

# MediaPipe's public "solutions" attribute is missing in some installations.
# Import the submodules directly so the script works on more versions.
try:
    from mediapipe.python.solutions import hands as mp_hands
    from mediapipe.python.solutions import drawing_utils as mp_drawing
    MEDIAPIPE_ERROR = None
except ImportError as exc:
    try:
        from mediapipe.solutions import hands as mp_hands
        from mediapipe.solutions import drawing_utils as mp_drawing
        MEDIAPIPE_ERROR = None
    except ImportError:
        try:
            import mediapipe as mp
            mp_hands = mp.solutions.hands
            mp_drawing = mp.solutions.drawing_utils
            MEDIAPIPE_ERROR = None
        except (ImportError, AttributeError) as inner_exc:
            mp_hands = None
            mp_drawing = None
            MEDIAPIPE_ERROR = inner_exc

from robot_utils import connect_robot, safe_shutdown, is_within_limits
from config import WORKSPACE_LIMITS, JOINT_READY_POSE, DEFAULT_TCP_SPEED

# Try importing RealSense SDK; fail gracefully with a clear message.
try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

# -----------------------------------------------------------------------------
# Camera-to-robot calibration (PLACEHOLDERS - replace with measured values)
# -----------------------------------------------------------------------------
R_CAM_TO_BASE = np.array([
    [ 1.0,  0.0,  0.0],
    [ 0.0, -1.0,  0.0],
    [ 0.0,  0.0, -1.0],
])
T_CAM_TO_BASE = np.array([300.0, 0.0, 600.0])  # mm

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


def camera_to_robot_coordinates(cam_point_m):
    """Transform a 3D point from the camera frame (meters) to robot base (mm)."""
    cam_point_mm = np.array(cam_point_m) * 1000.0
    robot_point = R_CAM_TO_BASE @ cam_point_mm + T_CAM_TO_BASE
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
    min_margin = min(margins)
    if min_margin < LIMIT_SLOW_MARGIN:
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


def find_hand_pixel(frame_width, frame_height, hand_landmarks):
    """Return the pixel coordinates of the palm center (middle finger MCP)."""
    lm = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    cx = int(lm.x * frame_width)
    cy = int(lm.y * frame_height)
    return cx, cy


def main():
    print("=" * 65)
    print(" xArm 6: Example 08 - Hand Following")
    print("=" * 65)

    if rs is None:
        print("\n[ERROR] pyrealsense2 is not installed. Run: pip install pyrealsense2")
        return

    if mp_hands is None:
        print(f"\n[ERROR] MediaPipe Hands could not be imported: {MEDIAPIPE_ERROR}")
        print("Make sure no local file/folder named 'mediapipe' shadows the package.")
        print("Check the install with:")
        print("  python -c \"import mediapipe as m; print(m.__version__, m.__file__)\"")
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
    # Initialize MediaPipe Hands
    # -------------------------------------------------------------------------
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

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
            results = hands.process(rgb_image)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                cx, cy = find_hand_pixel(width, height, hand_landmarks)
                depth_m = robust_depth_at(depth_frame, cx, cy, width, height)

                if depth_m > 0:
                    cam_x, cam_y, cam_z = deproject_to_camera_frame(
                        intrinsics, cx, cy, depth_m
                    )
                    hand_x, hand_y, hand_z = camera_to_robot_coordinates(
                        (cam_x, cam_y, cam_z)
                    )

                    if not initial_hover_set:
                        # Initial pose: 500 mm above the first detected hand.
                        target_x, target_y, target_z = clamp_to_workspace(
                            hand_x, hand_y, hand_z + HAND_Z_OFFSET_INITIAL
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
                        target_x, target_y, target_z = clamp_to_workspace(
                            hand_x, hand_y, hand_z + HAND_Z_OFFSET_TRACK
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

                    # Visualization
                    mp_drawing.draw_landmarks(
                        color_image, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
                    cv2.drawMarker(color_image, (cx, cy), (0, 0, 255),
                                   cv2.MARKER_CROSS, 16, 2)
                    info = (f"Hand robot: ({hand_x:.0f}, {hand_y:.0f}, {hand_z:.0f}) mm"
                            f" | depth={depth_m:.3f} m")
                    cv2.putText(color_image, info, (15, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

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
        hands.close()
        safe_shutdown(arm)


if __name__ == "__main__":
    main()
