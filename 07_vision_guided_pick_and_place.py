"""
Example 07: Vision-Guided Pick and Place (RealSense D435 + xArm 6)
-----------------------------------------------------------------
Bridges the computer vision pipeline (Intel RealSense D435) with the
xArm 6 manipulator control pipeline.

Live pipeline:
  [RealSense D435] -> square detection -> (u, v) + median depth Z
        |
        v
  [Deprojection] -> camera 3D point (Xc, Yc, Zc)
        |
        v
  [Eye-in-hand transform] -> current TCP pose -> robot base (Xb, Yb, Zb)
        |
        v
  [xArm 6] -> approach, suction grasp, lift, place, return

Set USE_LIVE_CAMERA = False (or env var USE_LIVE_CAMERA=0) to run the
old hardcoded-point demo without a camera.
"""

import os
import time
import importlib
import numpy as np

from robot_utils import connect_robot, safe_shutdown, is_within_limits
from config import JOINT_READY_POSE, WORKSPACE_LIMITS
from mock_xarm import MockXArmAPI
from camera_calibration import compare_color_intrinsics, load_eye_in_hand_calibration

# ==============================================================================
# Eye-in-Hand Calibration (camera mounted on the robot/gripper)
# ==============================================================================
# The camera point is transformed into the TCP frame, then into the base frame
# using the current TCP pose read from arm.get_position():
#   P_tcp  = R_TCP_CAM @ P_cam + T_TCP_CAM
#   P_base = R_base_tcp @ P_tcp + T_base_tcp
#
# These defaults are for mock-only demonstrations. Real operation loads the
# confirmed transform from camera_calibration.json.
R_TCP_CAM = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
])
T_TCP_CAM = np.array([50.0, 0.0, -100.0])

# Optional TCP-to-suction-nozzle XY offset in millimeters.
TOOL_OFFSET_XY = (0.0, 0.0)

# Live camera detection settings
USE_LIVE_CAMERA = os.getenv("USE_LIVE_CAMERA", "1").lower() not in ("0", "false", "no")
DETECTION_TIMEOUT_S = 30.0
STABLE_FRAMES = 5
HARDCODED_CAM_POINT = (0.045, -0.010, 0.485)  # meters, used when USE_LIVE_CAMERA is False
MIN_VISION_SPEED = 25.0
MAX_VISION_SPEED = 120.0
WORKSPACE_EDGE_SPEED_CAP = 30.0
WORKSPACE_SLOW_MARGIN_MM = 50.0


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


def speed_for_marker_offset(pixel_error, width, height, image_center):
    """Ramp acquisition speed from minimum at image center to maximum at an edge."""
    error = np.asarray(pixel_error, dtype=float).reshape(2)
    distance = float(np.linalg.norm(error))
    if distance <= 1e-9:
        ratio = 0.0
    else:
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
        edge_distance = min(value for value in edge_scales if value >= 0.0)
        ratio = float(np.clip(distance / max(edge_distance, 1e-9), 0.0, 1.0))
    return MIN_VISION_SPEED + ratio * (MAX_VISION_SPEED - MIN_VISION_SPEED)


def load_square_detector():
    """
    Reuse RealSenseSquareDetector from tutorial 06.

    The filename starts with a digit, so importlib is used instead of a
    normal import statement.
    """
    try:
        module = importlib.import_module("06_realsense_depth_measurement")
        return module.RealSenseSquareDetector, module.rs
    except Exception as exc:
        print(f"[ERROR] Could not load the tutorial 06 detector: {exc}")
        return None, None


def detect_square_with_camera(detector, calibration_data=None,
                              timeout_s=DETECTION_TIMEOUT_S, stable_frames=STABLE_FRAMES):
    """
    Stream the D435, show live RGB + depth feedback, and return the 3D camera
    point (meters) of the largest square after a stable detection.
    """
    try:
        import cv2
    except ImportError:
        print("\n[ERROR] opencv-python is not installed. Run: pip install -r requirements.txt")
        return None

    try:
        detector.initialize_camera()
    except Exception as exc:
        print(f"\n[ERROR] Could not start RealSense camera: {exc}")
        print("  1. Connect the D435 to a USB 3.0 port (blue port).")
        print("  2. Install dependencies: pip install -r requirements.txt")
        print("  3. Verify the camera in Intel RealSense Viewer.")
        return None

    if calibration_data is not None:
        matches, message = compare_color_intrinsics(
            calibration_data, detector.intrinsics, detector.width, detector.height
        )
        if not matches:
            print(f"[ERROR] {message}. Re-run 09 with this color stream profile.")
            detector.stop()
            return None

    window_name = "xArm 6 Vision - Square Detection (q/ESC to cancel)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    start_time = time.time()
    stable_count = 0

    try:
        while True:
            color_image, depth_image, depth_frame = detector.get_frames()
            if color_image is None or depth_frame is None:
                continue

            display = color_image.copy()
            squares = detector.detect_square_objects(color_image)
            best_square = max(squares, key=lambda sq: sq["area"]) if squares else None
            current_point = None
            current_pixel_error = None

            for sq in squares:
                cx, cy = sq["centroid"]
                depth_m = detector.get_robust_depth(depth_frame, cx, cy, patch_radius=4)
                is_best = sq is best_square
                color = (0, 255, 0) if is_best else (0, 200, 255)

                cv2.drawContours(display, [sq["contour"]], -1, color, 2)
                cv2.drawMarker(display, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)

                if depth_m > 0:
                    cam_x, cam_y, cam_z = detector.deproject_to_3d(cx, cy, depth_m)
                    label = f"Depth: {depth_m * 1000:.0f} mm"
                    cv2.putText(display, label, (cx - 60, max(20, cy - 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    if is_best:
                        current_point = (cam_x, cam_y, cam_z)
                        current_pixel_error = (
                            cx - detector.intrinsics.ppx,
                            cy - detector.intrinsics.ppy,
                        )

            if current_point is not None:
                stable_count += 1
            else:
                stable_count = 0

            if current_pixel_error is not None:
                marker_speed = speed_for_marker_offset(
                    current_pixel_error,
                    detector.width,
                    detector.height,
                    (detector.intrinsics.ppx, detector.intrinsics.ppy),
                )
                status = (
                    f"Squares: {len(squares)} | Stable: {stable_count}/{stable_frames} | "
                    f"Offset: ({current_pixel_error[0]:.0f}, {current_pixel_error[1]:.0f}) px | "
                    f"Approach speed: {marker_speed:.0f} mm/s"
                )
            else:
                status = f"Squares: {len(squares)} | Stable: {stable_count}/{stable_frames}"
            cv2.putText(display, status, (15, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display, "Press q/ESC to cancel", (15, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03),
                cv2.COLORMAP_JET
            )
            cv2.imshow(window_name, np.hstack((display, depth_colormap)))

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                print("[INFO] Detection cancelled by user.")
                return None

            if stable_count >= stable_frames and current_point is not None:
                print(f"[VISION] Stable square detected at camera XYZ: "
                      f"[{current_point[0]:.3f}, {current_point[1]:.3f}, "
                      f"{current_point[2]:.3f}] m; pixel offset="
                      f"{current_pixel_error}")
                return current_point, current_pixel_error

            if time.time() - start_time > timeout_s:
                print(f"\n[ERROR] No stable square detected within {timeout_s:.0f} s.")
                print("  - Place a square object 0.3-2.0 m from the camera.")
                print("  - Use good lighting and a non-reflective surface.")
                return None
    finally:
        detector.stop()
        cv2.destroyAllWindows()


def execute_vision_pick(arm, target_robot_xyz, place_robot_xyz,
                        vision_speed=60.0, z_clearance=60.0):
    """
    Executes a suction pick-and-place routine at the vision-detected coordinates.
    """
    x, y, z = target_robot_xyz
    px, py, pz = place_robot_xyz

    # Downward tool orientation
    rpy = (180.0, 0.0, 0.0)

    print(f"\n[EXECUTION] Vision Target (Robot Base): X={x:.1f} mm, Y={y:.1f} mm, Z={z:.1f} mm")
    approach_speed = float(np.clip(vision_speed, MIN_VISION_SPEED, MAX_VISION_SPEED))
    descend_speed = float(np.clip(approach_speed * 0.4, 15.0, 45.0))
    print(
        f"[EXECUTION] Marker-proportional approach speed: {approach_speed:.0f} mm/s; "
        f"descent speed: {descend_speed:.0f} mm/s"
    )

    # Validate every Cartesian waypoint before moving.
    waypoints = [
        ("Pick approach", x, y, z + z_clearance),
        ("Pick target", x, y, z),
        ("Place approach", px, py, pz + z_clearance),
        ("Place target", px, py, pz),
    ]
    for name, wx, wy, wz in waypoints:
        if not is_within_limits(wx, wy, wz):
            print(f"[ABORT] {name} waypoint is outside workspace limits.")
            return False

    # 1. Move to Standby and ensure suction is off
    arm.set_servo_angle(angle=JOINT_READY_POSE, speed=30, wait=True)
    arm.set_vacuum_gripper(on=False, wait=True)

    # 2. Hover above detected object
    print(f"Hovering above object: Z={z + z_clearance:.1f} mm")
    arm.set_position(x=x, y=y, z=z + z_clearance, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=approach_speed, wait=True)

    # 3. Descend to grasp height
    print(f"Descending to pick height: Z={z:.1f} mm")
    arm.set_position(x=x, y=y, z=z, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=descend_speed, wait=True)

    # 4. Grasp
    print("Activating suction...")
    arm.set_vacuum_gripper(on=True, wait=True)
    time.sleep(0.5)

    # 5. Lift
    print("Retreating vertically...")
    arm.set_position(x=x, y=y, z=z + z_clearance, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=approach_speed, wait=True)

    # 6. Transit to Place Location
    print("Transiting to place location...")
    arm.set_position(x=px, y=py, z=pz + z_clearance, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=120, wait=True)
    arm.set_position(x=px, y=py, z=pz, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=50, wait=True)

    # 7. Release
    print("Deactivating suction...")
    arm.set_vacuum_gripper(on=False, wait=True)
    time.sleep(0.5)

    # 8. Retreat and Return Home
    arm.set_position(x=px, y=py, z=pz + z_clearance, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=100, wait=True)
    arm.set_servo_angle(angle=JOINT_READY_POSE, speed=30, wait=True)

    print("[SUCCESS] Vision-guided pick and place completed.")
    return True


def main():
    global R_TCP_CAM, T_TCP_CAM

    print("=" * 65)
    print(" xArm 6 + Intel RealSense D435: Vision-Guided Pick & Place")
    print("=" * 65)

    # 1. Connect to Robot (Real or Mock)
    arm = connect_robot()

    try:
        try:
            calibration = load_eye_in_hand_calibration(require_confirmed=True)
        except Exception as exc:
            print(f"[ABORT] Invalid camera calibration file: {exc}")
            return

        calibration_data = None
        if calibration is not None:
            R_TCP_CAM, T_TCP_CAM, calibration_data = calibration
            print("[CALIBRATION] Loaded confirmed eye-in-hand transform from camera_calibration.json")
        elif isinstance(arm, MockXArmAPI):
            print("[WARNING] No confirmed calibration file; mock run uses placeholder transform only.")
        else:
            print("[ABORT] No confirmed camera_calibration.json. Run 09_eye_in_hand_calibration.py first.")
            return

        # 2. Get the object position from the live camera or the hardcoded demo point
        marker_pixel_error = None
        if USE_LIVE_CAMERA:
            RealSenseSquareDetector, rs = load_square_detector()
            if RealSenseSquareDetector is None:
                return
            if rs is None:
                print("\n[ERROR] pyrealsense2 is not installed. Run: pip install -r requirements.txt")
                return

            detector = RealSenseSquareDetector(width=640, height=480, fps=30)
            detection = detect_square_with_camera(
                detector, calibration_data=calibration_data
            )
            if detection is None:
                print("[ABORT] No valid square detection. Pick-and-place not executed.")
                return
            detected_cam_point, marker_pixel_error = detection
        else:
            detected_cam_point = HARDCODED_CAM_POINT
            print(f"\n[VISION] Using hardcoded demo point: "
                  f"{[round(c, 3) for c in detected_cam_point]} m")

        print(f"\n[VISION] Object Camera XYZ: "
              f"{[round(c, 3) for c in detected_cam_point]} m")

        # 3. Read the current TCP pose and apply the eye-in-hand transform
        code, tcp_pose = arm.get_position()
        if code != 0:
            print(f"[ERROR] Could not read TCP pose (code={code}). Aborting.")
            return

        print(f"[VISION] Current TCP pose: "
              f"[{tcp_pose[0]:.1f}, {tcp_pose[1]:.1f}, {tcp_pose[2]:.1f}, "
              f"{tcp_pose[3]:.1f}, {tcp_pose[4]:.1f}, {tcp_pose[5]:.1f}]")

        robot_x, robot_y, robot_z = camera_to_robot_coordinates(
            detected_cam_point, tcp_pose
        )

        # Enforce minimum table clearance
        robot_z = max(robot_z, 120.0)

        # Compensate for a suction nozzle that is offset from the TCP.
        robot_x += TOOL_OFFSET_XY[0]
        robot_y += TOOL_OFFSET_XY[1]

        if marker_pixel_error is None:
            vision_speed = (MIN_VISION_SPEED + MAX_VISION_SPEED) / 2.0
        else:
            vision_speed = speed_for_marker_offset(
                marker_pixel_error,
                detector.width,
                detector.height,
                (detector.intrinsics.ppx, detector.intrinsics.ppy),
            )
        workspace_margins = (
            robot_x - WORKSPACE_LIMITS["x_min"],
            WORKSPACE_LIMITS["x_max"] - robot_x,
            robot_y - WORKSPACE_LIMITS["y_min"],
            WORKSPACE_LIMITS["y_max"] - robot_y,
            robot_z - WORKSPACE_LIMITS["z_min"],
            WORKSPACE_LIMITS["z_max"] - robot_z,
        )
        if min(workspace_margins) < WORKSPACE_SLOW_MARGIN_MM:
            vision_speed = min(vision_speed, WORKSPACE_EDGE_SPEED_CAP)
        print(
            f"[VISION] Marker-dependent approach speed: {vision_speed:.0f} mm/s "
            "(image edge is fastest; workspace edges are capped)."
        )

        # Place target location (e.g., bin on the left side of table)
        place_bin_coords = (300.0, -200.0, 150.0)

        # 4. Execute Pick and Place
        execute_vision_pick(
            arm=arm,
            target_robot_xyz=(robot_x, robot_y, robot_z),
            place_robot_xyz=place_bin_coords,
            vision_speed=vision_speed,
            z_clearance=60.0
        )

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        safe_shutdown(arm)


if __name__ == "__main__":
    main()
