"""Interactive checkerboard calibration for an eye-in-hand RealSense camera."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from camera_calibration import CALIBRATION_FILE
from mock_xarm import MockXArmAPI
from robot_utils import connect_robot, safe_shutdown

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None


WIDTH = 640
HEIGHT = 480
FPS = 30
MIN_SAMPLES = 10
MAX_CONFIRM_RMS_MM = 20.0
SUBPIXEL_CRITERIA = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001,
)


def rpy_to_matrix(roll_deg, pitch_deg, yaw_deg):
    """Convert the repo's xArm RPY convention to a rotation matrix."""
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


def get_checkerboard_points(columns, rows, square_size_mm):
    points = np.zeros((rows * columns, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size_mm
    return points


def camera_matrix_from_intrinsics(intrinsics):
    return np.array([
        [intrinsics.fx, 0.0, intrinsics.ppx],
        [0.0, intrinsics.fy, intrinsics.ppy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def distortion_from_intrinsics(intrinsics):
    """Pass the RealSense Brown-Conrady coefficients to OpenCV solvePnP."""
    model_name = str(intrinsics.model).lower()
    supported = ("brown_conrady" in model_name or "none" in model_name)
    if not supported:
        raise RuntimeError(
            f"RealSense distortion model {intrinsics.model} is not directly "
            "compatible with this OpenCV solvePnP workflow."
        )
    coeffs = np.asarray(intrinsics.coeffs, dtype=np.float64).reshape(-1)
    if "none" in model_name:
        return np.zeros((5, 1), dtype=np.float64)
    if len(coeffs) < 5:
        raise RuntimeError("RealSense intrinsics did not provide five distortion coefficients.")
    return coeffs[:5].reshape(5, 1)


def detect_board(gray, pattern_size, object_points, camera_matrix, distortion):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found:
        return None

    corners = cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        SUBPIXEL_CRITERIA,
    )
    solved, rvec, tvec = cv2.solvePnP(
        object_points,
        corners,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not solved:
        return None

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, distortion)
    error = projected.reshape(-1, 2) - corners.reshape(-1, 2)
    rms_px = float(np.sqrt(np.mean(np.sum(error * error, axis=1))))
    rotation, _ = cv2.Rodrigues(rvec)
    return corners, rotation, tvec.reshape(3), rms_px


def estimate_hand_eye(robot_rotations, robot_translations, target_rotations, target_translations):
    rotation_cam_tcp, translation_cam_tcp = cv2.calibrateHandEye(
        robot_rotations,
        robot_translations,
        target_rotations,
        target_translations,
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    return rotation_cam_tcp, translation_cam_tcp.reshape(3)


def board_center_rms(rotation_cam_tcp, translation_cam_tcp, samples,
                     board_center_target):
    """Check that the stationary board center maps to one base-frame point."""
    base_points = []
    for sample in samples:
        point_cam = sample["R_target_cam"] @ board_center_target + sample["t_target_cam"]
        point_tcp = rotation_cam_tcp @ point_cam + translation_cam_tcp
        point_base = sample["R_base_tcp"] @ point_tcp + sample["t_base_tcp"]
        base_points.append(point_base)

    base_points = np.asarray(base_points)
    mean_point = np.mean(base_points, axis=0)
    errors = np.linalg.norm(base_points - mean_point, axis=1)
    rms_mm = float(np.sqrt(np.mean(errors ** 2)))
    return rms_mm, mean_point, base_points


def save_result(result):
    temporary_path = CALIBRATION_FILE.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary_path.replace(CALIBRATION_FILE)


def main():
    if rs is None:
        print("[ERROR] pyrealsense2 is required. Install requirements.txt first.")
        return

    print("=" * 72)
    print(" xArm 6 + RealSense D435i: Eye-in-Hand Calibration")
    print("=" * 72)
    print("Recommended target: 9 x 6 INNER corners, 25 mm square size.")
    print("That is a 10 x 7 square board, approximately 250 x 175 mm overall.")
    columns = int(input("Inner corner columns [9]: ") or "9")
    rows = int(input("Inner corner rows [6]: ") or "6")
    square_size_mm = float(input("Measured square side in mm [25]: ") or "25")
    if columns < 4 or rows < 4 or square_size_mm <= 0:
        print("[ERROR] Use at least 4 inner corners per side and a positive square size.")
        return

    print("\nBoard placement:")
    print("- Fix the flat, matte checkerboard to the table/base; do not hold it by hand.")
    print("- Keep the board stationary for the entire capture session.")
    print("- Place it in the camera workspace, initially about 0.4-0.7 m from the lens.")
    print("- The arm-mounted camera must see the full board at each sample pose.")
    print("- Collect at least 10 poses, ideally 15-20, with varied TCP rotations.")
    print("- Put a small unique mark by the board's first inner corner to track orientation.")
    print("- Connecting moves the arm to ready pose. Position the arm manually for subsequent samples.")
    input("Secure the board and robot, then press Enter to connect...")

    arm = connect_robot()
    if isinstance(arm, MockXArmAPI):
        print("[ABORT] Calibration requires the physical robot, not MockXArmAPI.")
        safe_shutdown(arm)
        return

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    pipeline_started = False

    robot_rotations = []
    robot_translations = []
    target_rotations = []
    target_translations = []
    samples = []

    try:
        profile = pipeline.start(config)
        pipeline_started = True
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intrinsics = color_profile.get_intrinsics()
        camera_matrix = camera_matrix_from_intrinsics(intrinsics)
        distortion = distortion_from_intrinsics(intrinsics)
        object_points = get_checkerboard_points(columns, rows, square_size_mm)
        board_center = np.array([
            (columns - 1) * square_size_mm / 2.0,
            (rows - 1) * square_size_mm / 2.0,
            0.0,
        ])

        print(f"\n[CAMERA] Color intrinsics {WIDTH}x{HEIGHT}: "
              f"fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}, "
              f"ppx={intrinsics.ppx:.2f}, ppy={intrinsics.ppy:.2f}")
        print("\nJog the arm to a new pose for each sample. Press C to capture; Q to solve.")
        print("Use varied wrist orientations and move the board through the image, including off-center.")

        window_name = "Eye-in-Hand Calibration - C capture / Q solve"
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        last_detection = None
        reverse_corner_order = False

        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            image = np.asanyarray(color_frame.get_data())
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            last_detection = detect_board(
                gray, (columns, rows), object_points, camera_matrix, distortion
            )

            display = image.copy()
            if last_detection is not None:
                corners, _, _, reprojection_rms = last_detection
                displayed_corners = corners[::-1] if reverse_corner_order else corners
                cv2.drawChessboardCorners(display, (columns, rows), displayed_corners, True)
                origin = tuple(np.round(displayed_corners[0, 0]).astype(int))
                cv2.circle(display, origin, 8, (255, 0, 255), 2)
                cv2.putText(display, "board origin", (origin[0] + 8, origin[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
                status = f"Board found | reprojection RMS {reprojection_rms:.2f}px | samples {len(samples)}"
                color = (0, 255, 0)
            else:
                status = f"Board not found | samples {len(samples)}"
                color = (0, 0, 255)
            if reverse_corner_order:
                status += " | corner order reversed"
            cv2.putText(display, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.putText(display, "C: capture   R: reverse origin order   Q: solve/save", (12, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("r"), ord("R")):
                reverse_corner_order = not reverse_corner_order
                print(f"[INFO] Reverse checkerboard corner order: {reverse_corner_order}")

            if key in (ord("c"), ord("C")):
                if last_detection is None:
                    print("[SKIP] Checkerboard not detected in this frame.")
                    continue

                state_code, state = arm.get_state()
                pose_code, tcp_pose = arm.get_position()
                if state_code != 0 or pose_code != 0:
                    print(f"[SKIP] Could not read robot state/pose ({state_code}, {pose_code}).")
                    continue
                if state == 1:
                    print("[SKIP] Robot is moving; wait for it to stop before capture.")
                    continue

                corners, _, _, _ = last_detection
                if reverse_corner_order:
                    corners = corners[::-1].copy()
                solved, rvec, tvec = cv2.solvePnP(
                    object_points,
                    corners,
                    camera_matrix,
                    distortion,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if not solved:
                    print("[SKIP] solvePnP failed for this capture.")
                    continue
                projected, _ = cv2.projectPoints(
                    object_points, rvec, tvec, camera_matrix, distortion
                )
                reprojection_error = projected.reshape(-1, 2) - corners.reshape(-1, 2)
                reprojection_rms = float(np.sqrt(np.mean(np.sum(reprojection_error ** 2, axis=1))))
                if reprojection_rms > 2.0:
                    print(f"[SKIP] Reprojection error {reprojection_rms:.2f}px is too high; reposition or improve lighting.")
                    continue

                rotation_target_cam, _ = cv2.Rodrigues(rvec)
                translation_target_cam = tvec.reshape(3)
                rotation_base_tcp = rpy_to_matrix(*tcp_pose[3:6])
                translation_base_tcp = np.asarray(tcp_pose[:3], dtype=float)
                robot_rotations.append(rotation_base_tcp)
                robot_translations.append(translation_base_tcp.reshape(3, 1))
                target_rotations.append(rotation_target_cam)
                target_translations.append(translation_target_cam.reshape(3, 1))
                samples.append({
                    "R_base_tcp": rotation_base_tcp,
                    "t_base_tcp": translation_base_tcp,
                    "R_target_cam": rotation_target_cam,
                    "t_target_cam": translation_target_cam,
                    "reprojection_rms_px": reprojection_rms,
                })
                print(f"[CAPTURED] Sample {len(samples)} | TCP pose: {np.round(tcp_pose, 1).tolist()} | "
                      f"PnP RMS: {reprojection_rms:.2f}px")

            elif key in (ord("q"), ord("Q"), 27):
                break

        if len(samples) < MIN_SAMPLES:
            print(f"[ABORT] Need at least {MIN_SAMPLES} captures; got {len(samples)}.")
            return

        print(f"\n[INFO] Solving eye-in-hand transform from {len(samples)} captures...")
        rotation_cam_tcp, translation_cam_tcp = estimate_hand_eye(
            robot_rotations,
            robot_translations,
            target_rotations,
            target_translations,
        )
        rms_mm, board_center_base, board_points_base = board_center_rms(
            rotation_cam_tcp,
            translation_cam_tcp,
            samples,
            board_center,
        )
        axis_std_mm = np.std(board_points_base, axis=0)

        print("\n[RESULT] R_TCP_CAM (camera coordinates to TCP coordinates):")
        print(np.array2string(rotation_cam_tcp, precision=6, suppress_small=True))
        print(f"[RESULT] T_TCP_CAM (mm): {np.round(translation_cam_tcp, 3).tolist()}")
        print(f"[VALIDATION] Fixed board center base-frame RMS: {rms_mm:.2f} mm")
        print(f"[VALIDATION] Per-axis standard deviation (mm): {np.round(axis_std_mm, 2).tolist()}")

        motion_confirmed = False
        if rms_mm <= MAX_CONFIRM_RMS_MM:
            answer = input(
                "If the board stayed fixed and the mount did not move, type CONFIRM to enable 07/08: "
            )
            motion_confirmed = answer.strip().upper() == "CONFIRM"
        else:
            print(f"[WARNING] RMS exceeds {MAX_CONFIRM_RMS_MM:.0f} mm; result will be saved unconfirmed.")

        result = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "camera": {
                "name": "Intel RealSense D435i",
                "color_resolution": [WIDTH, HEIGHT],
                "fps": FPS,
                "color_intrinsics": {
                    "fx": float(intrinsics.fx),
                    "fy": float(intrinsics.fy),
                    "ppx": float(intrinsics.ppx),
                    "ppy": float(intrinsics.ppy),
                    "model": str(intrinsics.model),
                    "coeffs": [float(value) for value in intrinsics.coeffs],
                },
            },
            "checkerboard": {
                "inner_corners": [columns, rows],
                "square_size_mm": square_size_mm,
            },
            "eye_in_hand": {
                "R_TCP_CAM": rotation_cam_tcp.tolist(),
                "T_TCP_CAM_mm": translation_cam_tcp.tolist(),
                "sample_count": len(samples),
                "board_center_rms_mm": rms_mm,
                "board_center_std_mm": axis_std_mm.tolist(),
                "motion_confirmed": motion_confirmed,
            },
        }
        save_result(result)
        print(f"\n[SAVED] Calibration written to {CALIBRATION_FILE}")
        if not motion_confirmed:
            print("[INFO] 07/08 will not use this result for real-arm motion until it is confirmed.")

    except KeyboardInterrupt:
        print("\n[INFO] Calibration cancelled.")
    except Exception as exc:
        print(f"\n[ERROR] Calibration failed: {exc}")
    finally:
        if pipeline_started:
            pipeline.stop()
        cv2.destroyAllWindows()
        safe_shutdown(arm)


if __name__ == "__main__":
    main()
