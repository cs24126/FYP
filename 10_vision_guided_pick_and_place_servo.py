"""
Example 10: Visual-servo cube pick-and-place with the xArm 6 vacuum gripper and RealSense D435i.

This is a new alternative to 07; 07 is intentionally left unchanged. It uses
the pixel-to-motion Jacobian and camera viewing ray saved by 08 in
hand_following_config.json. No 09 checkerboard calibration or depth calibration
is used.

After the square marker is centered and the camera is at its 200 mm base-Z
approach height, the TCP moves under the camera, then -200 mm in base Z to
pick up the cube with suction. The vacuum gripper holds the cube during
transfer and releases it at the bin.
"""

from collections import deque
import importlib
import time

import cv2
import numpy as np

from camera_calibration import rpy_to_matrix
from config import CAMERA_MOUNT_XYZ_MM, FAST_TCP_SPEED, DOWN_RPY, WORKSPACE_LIMITS
from mock_xarm import MockXArmAPI
from robot_utils import connect_robot, safe_shutdown


CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
DETECTION_TIMEOUT_S = 30.0
TARGET_LOSS_TIMEOUT_S = 0.75
STABLE_TARGET_FRAMES = 5
TARGET_CENTER_TOLERANCE_PX = 8.0
TARGET_HEIGHT_TOLERANCE_MM = 12.0
TARGET_DEPTH_MIN_M = 0.10
TARGET_DEPTH_MAX_M = 2.0

# Vertical acquisition stroke in robot-base mm.
ACQUIRE_X_OFFSET_MM = -20.0
ACQUIRE_Y_OFFSET_MM = 35.0
ACQUIRE_Z_OFFSET_MM = -105.0

PLACE_BIN_XYZ = (300.0, -200.0, 70.0)
PLACE_CLEARANCE_MM = 60.0

SLOW_TCP_SPEED = 40.0
TRACK_ACCEL_MM_S2 = 650.0
MAX_SERVO_UPDATE_DT_S = 0.05
MIN_SERVO_UPDATE_DT_S = 0.01


def load_shared_visual_servo_helpers():
    """Reuse 08's validated Jacobian loader/controller without running 08."""
    try:
        return importlib.import_module("08_hand_following")
    except Exception as exc:
        raise RuntimeError(
            "Could not load visual-servo helpers from 08_hand_following.py"
        ) from exc


def load_square_detector():
    """Reuse the existing RealSense square detector from tutorial 06."""
    try:
        module = importlib.import_module("06_realsense_depth_measurement")
    except Exception as exc:
        raise RuntimeError(f"Could not load the RealSense square detector: {exc}") from exc
    if module.rs is None:
        raise RuntimeError("pyrealsense2 is unavailable; install requirements.txt.")
    return module.RealSenseSquareDetector


def within_workspace(point):
    """Check a Cartesian XYZ pose against configured limits."""
    x, y, z = (float(value) for value in point[:3])
    return (
        WORKSPACE_LIMITS["x_min"] <= x <= WORKSPACE_LIMITS["x_max"] and
        WORKSPACE_LIMITS["y_min"] <= y <= WORKSPACE_LIMITS["y_max"] and
        WORKSPACE_LIMITS["z_min"] <= z <= WORKSPACE_LIMITS["z_max"]
    )


def read_valid_tcp_pose(arm):
    code, pose = arm.get_position()
    if code != 0:
        raise RuntimeError(f"xArm get_position failed with code {code}")
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise RuntimeError("xArm returned an invalid TCP pose")
    return pose


def move_tcp(arm, target_pose, speed, acceleration=300.0):
    """Make a blocking, checked Cartesian move in base coordinates."""
    target_pose = np.asarray(target_pose, dtype=float)
    if target_pose.shape != (6,) or not within_workspace(target_pose):
        raise RuntimeError(
            f"Rejected unsafe TCP waypoint: {np.round(target_pose, 1).tolist()}"
        )
    result = arm.set_position(
        x=float(target_pose[0]),
        y=float(target_pose[1]),
        z=float(target_pose[2]),
        roll=DOWN_RPY[0], pitch=DOWN_RPY[1], yaw=DOWN_RPY[2],
        speed=float(speed),
        mvacc=float(acceleration),
        wait=True,
    )
    if result != 0:
        raise RuntimeError(f"xArm rejected Cartesian waypoint (code {result})")


def white_cubes(detector, image):
    """Combine edge-based squares with filled white faces under uneven lighting."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 95), (179, 72, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = detector.detect_square_objects(image, min_area=350)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 350 < area < 100000:
            continue
        (cx, cy), sides, _ = cv2.minAreaRect(contour)
        short, long = sorted(sides)
        if short < 0.55 * long or area < 0.70 * short * long:
            continue
        polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if 4 <= len(polygon) <= 7:
            candidates.append(dict(centroid=(round(cx), round(cy)), contour=polygon, area=area))
    accepted = []
    for candidate in sorted(candidates, key=lambda obj: -obj["area"]):
        x, y = candidate["centroid"]
        if not mask[y, x]:
            continue
        if all(np.linalg.norm(np.subtract((x, y), obj["centroid"])) > 8 for obj in accepted):
            accepted.append(candidate)
    return accepted


def choose_square(squares, previous, reacquiring):
    if previous is None:
        return squares[0] if squares else None
    scores = []
    for square in squares:
        ratio = square["area"] / previous["area"]
        distance = np.linalg.norm(np.subtract(square["centroid"], previous["centroid"]))
        gate = 110 if reacquiring else max(30, 0.8 * np.sqrt(previous["area"]))
        if 0.45 <= ratio <= 2.2 and distance <= gate:
            scores.append((distance + 20 * abs(np.log(ratio)), square))
    if scores:
        return min(scores, key=lambda item: item[0])[1]
    return None


def activate_vacuum(arm, enabled):
    result = arm.set_vacuum_gripper(on=bool(enabled), wait=True)
    if result != 0:
        raise RuntimeError(
            f"xArm vacuum command failed (on={bool(enabled)}, code {result})"
        )


def verify_vacuum_off(arm):
    if not hasattr(arm, "get_vacuum_gripper"):
        raise RuntimeError("Cannot verify vacuum state with this SDK; refusing to move.")
    code, state = arm.get_vacuum_gripper()
    if code != 0:
        raise RuntimeError(f"Could not read vacuum state (code {code})")
    if bool(state):
        raise RuntimeError(
            "Vacuum is active. Turn it off manually before starting; "
            "this script will not release an existing payload."
        )


def validate_pick_place_waypoints(tracking_pose):
    """Align the TCP below the camera optical center and preflight all waypoints."""
    tracking_pose = np.asarray(tracking_pose, dtype=float).copy()
    tracking_pose[3:] = DOWN_RPY
    approach = tracking_pose.copy()
    offset_base = rpy_to_matrix(*approach[3:]) @ CAMERA_MOUNT_XYZ_MM
    approach[:2] += offset_base[:2]
    acquire = approach.copy()
    acquire[0] += ACQUIRE_X_OFFSET_MM
    acquire[1] += ACQUIRE_Y_OFFSET_MM
    acquire[2] += ACQUIRE_Z_OFFSET_MM
    retreat = approach.copy()

    place_approach = np.asarray(tracking_pose, dtype=float).copy()
    place_approach[:3] = [
        PLACE_BIN_XYZ[0],
        PLACE_BIN_XYZ[1],
        PLACE_BIN_XYZ[2] + PLACE_CLEARANCE_MM,
    ]
    place_target = np.asarray(tracking_pose, dtype=float).copy()
    place_target[:3] = PLACE_BIN_XYZ

    waypoints = (
        ("Acquire lateral approach", approach),
        ("Acquire target", acquire),
        ("Acquire retreat", retreat),
        ("Place approach", place_approach),
        ("Place target", place_target),
    )
    for label, point in waypoints:
        if not within_workspace(point):
            raise RuntimeError(
                f"{label} waypoint is outside WORKSPACE_LIMITS: "
                f"{np.round(point[:3], 1).tolist()}"
            )
    return approach, acquire, retreat, place_approach, place_target


def execute_pick_and_place(arm, tracking_pose, start_pose):
    """Apply the requested acquisition offset, grasp, place, and return."""
    approach, acquire, retreat, place_approach, place_target = (
        validate_pick_place_waypoints(tracking_pose)
    )

    print(
        f"[PICK] Aligning TCP to camera XY {approach[:2].round(1).tolist()} mm, "
        f"then base Z {ACQUIRE_Z_OFFSET_MM:.0f} mm."
    )
    move_tcp(arm, approach, speed=FAST_TCP_SPEED, acceleration=400.0)
    move_tcp(arm, acquire, speed=30.0, acceleration=300.0)

    print("[PICK] Activating vacuum.")
    activate_vacuum(arm, True)
    time.sleep(0.5)

    print("[PICK] Lifting to acquisition approach.")
    move_tcp(arm, retreat, speed=FAST_TCP_SPEED, acceleration=400.0)
    move_tcp(arm, place_approach, speed=FAST_TCP_SPEED, acceleration=600.0)
    move_tcp(arm, place_target, speed=30.0, acceleration=300.0)

    print("[PLACE] Releasing vacuum.")
    activate_vacuum(arm, False)
    time.sleep(0.5)
    move_tcp(arm, place_approach, speed=FAST_TCP_SPEED, acceleration=400.0)

    move_tcp(arm, start_pose, speed=FAST_TCP_SPEED)
    print("[SUCCESS] Servo-guided pick-and-place completed.")


def main():
    helpers = None
    detector = None
    arm = None

    print("=" * 72)
    print(" xArm 6 + RealSense D435i: Servo-Guided Pick and Place with Vacuum Gripper (Example 10)")
    print("=" * 72)
    print("[INFO] This is a separate alternative; 07_vision_guided_pick_and_place.py is unchanged.")

    try:
        helpers = load_shared_visual_servo_helpers()
        Detector = load_square_detector()
    except Exception as exc:
        print(f"[ERROR] Startup dependency failed: {exc}")
        return

    try:
        arm = connect_robot()
        simulation_flag = getattr(arm, "is_simulation_robot", False)
        if callable(simulation_flag):
            try:
                simulation_flag = simulation_flag()
            except Exception:
                simulation_flag = False
        if isinstance(arm, MockXArmAPI) or bool(simulation_flag):
            raise RuntimeError(
                "This demo requires a real xArm. Set USE_MOCK=False and verify "
                "the physical robot connection."
            )
        if not bool(getattr(arm, "connected", False)):
            raise RuntimeError("xArm SDK does not report an active hardware connection")
        verify_vacuum_off(arm)

        detector = Detector(
            width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS
        )
        detector.initialize_camera()
        intrinsics = detector.intrinsics

        tcp_pose = read_valid_tcp_pose(arm)
        if not within_workspace(tcp_pose):
            raise RuntimeError("Current TCP pose is outside WORKSPACE_LIMITS")
        if np.max(np.abs((tcp_pose[3:] - DOWN_RPY + 180) % 360 - 180)) > 0.2:
            print("[INFO] Aligning TCP straight down at its current XYZ.")
            move_tcp(arm, tcp_pose, speed=10)
            tcp_pose = read_valid_tcp_pose(arm)
            if np.max(np.abs((tcp_pose[3:] - DOWN_RPY + 180) % 360 - 180)) > 0.2:
                raise RuntimeError("TCP did not reach the downward orientation.")
        start_pose = tcp_pose.copy()
        try:
            jacobian_ref, reference_depth_m, camera_ray_base = (
                helpers.load_lateral_calibration(
                    helpers.HAND_FOLLOWING_CONFIG,
                    intrinsics,
                    CAMERA_WIDTH,
                    CAMERA_HEIGHT,
                    tcp_pose,
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "No valid saved visual-servo config. Run 08_hand_following.py "
                "once with a real arm and complete its CALIBRATE step first. "
                f"Details: {exc}"
            ) from exc

        print(
            f"[CALIBRATION] Reusing {helpers.HAND_FOLLOWING_CONFIG.name}; "
            f"reference depth {reference_depth_m:.3f} m."
        )
        print("[SAFETY] The target must be centered at the 200 mm camera height.")
        print(
            f"[SAFETY] Aligning TCP using camera mount {CAMERA_MOUNT_XYZ_MM} mm, "
            f"then base Z {ACQUIRE_Z_OFFSET_MM:.0f} mm."
        )
        print("[SAFETY] Confirm the object is safe to grasp and the path is clear.")
        try:
            if input("Type FOLLOW to arm visual-servo pick-and-place: ").strip() != "FOLLOW":
                print("[INFO] Operator did not arm; exiting without motion.")
                return
        except EOFError:
            print("[INFO] No console confirmation; exiting without motion.")
            return

        if not hasattr(arm, "set_servo_cartesian"):
            raise RuntimeError("The installed xArm SDK lacks set_servo_cartesian")
        mode_code = arm.set_mode(1)
        if mode_code != 0:
            raise RuntimeError(f"Could not enable servo mode (code {mode_code})")
        state_code = arm.set_state(0)
        if state_code != 0:
            raise RuntimeError(f"Could not ready the xArm (code {state_code})")

        window_name = "Example 10 - Square Visual Servo (q/ESC to stop)"
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        samples = []
        previous = None
        trail = deque(maxlen=80)
        velocity = np.zeros(3)
        center = (round(intrinsics.ppx), round(intrinsics.ppy))
        reached_frames = 0
        detection_started_at = time.monotonic()
        lost_at = None
        last_servo_command_at = time.monotonic()
        reached_pose = None

        while True:
            color_image, depth_image, depth_frame = detector.get_frames()
            if color_image is None or depth_frame is None:
                continue
            height, width = color_image.shape[:2]
            squares = white_cubes(detector, color_image)
            square = choose_square(squares, previous, lost_at is not None)
            display = color_image.copy()
            pixel = square["centroid"] if square is not None else None
            depth_m = 0.0
            if pixel is not None:
                depth_m = helpers.robust_depth_at(
                    depth_frame, pixel[0], pixel[1], width, height
                )
                cv2.drawContours(display, [square["contour"]], -1, (0, 255, 0), 2)
                cv2.drawMarker(
                    display, pixel, (0, 0, 255), cv2.MARKER_CROSS, 18, 2
                )
                cv2.putText(
                    display, f"Target depth: {depth_m:.3f} m",
                    (max(8, pixel[0] - 70), max(24, pixel[1] - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )

            state_code, arm_state = arm.get_state()
            if state_code != 0:
                raise RuntimeError(f"xArm get_state failed with code {state_code}")
            if arm_state in (3, 4):
                raise RuntimeError(f"xArm is paused/stopping (state {arm_state})")
            tcp_pose = read_valid_tcp_pose(arm)
            if not within_workspace(tcp_pose):
                raise RuntimeError("Measured TCP pose left WORKSPACE_LIMITS")
            servo_target = tcp_pose.copy()
            servo_target[3:] = DOWN_RPY
            servo_speed = SLOW_TCP_SPEED
            status = f"Squares: {len(squares)} | waiting for target"

            if pixel is not None and TARGET_DEPTH_MIN_M <= depth_m <= TARGET_DEPTH_MAX_M:
                previous = square
                trail.append(pixel)
                if len(trail) > 1:
                    cv2.polylines(display, [np.asarray(trail, np.int32)], False, (255, 150, 20), 2)
                cv2.line(display, pixel, center, (0, 220, 255), 1, cv2.LINE_AA)
                lost_at = None
                observation = np.array([pixel[0], pixel[1], depth_m], dtype=float)
                samples.append(observation)
                samples = samples[-3:]

                if len(samples) < 3:
                    status = f"Stabilizing target: {len(samples)}/3"
                else:
                    filtered = np.median(np.asarray(samples), axis=0)
                    pixel_error = np.array([
                        filtered[0] - intrinsics.ppx,
                        filtered[1] - intrinsics.ppy,
                    ])
                    pixel_error[
                        np.abs(pixel_error) < helpers.PIXEL_DEADZONE_PX
                    ] = 0.0

                    lateral_delta = helpers.lateral_servo_correction(
                        jacobian_ref,
                        reference_depth_m,
                        float(filtered[2]),
                        pixel_error,
                    )
                    vertical_error = (
                        helpers.HAND_HEIGHT_ABOVE_MM
                        + camera_ray_base[2] * float(filtered[2]) * 1000.0
                    )
                    if abs(vertical_error) < helpers.TARGET_DEADZONE_MM:
                        vertical_error = 0.0
                    else:
                        vertical_error *= helpers.VERTICAL_GAIN

                    desired_delta = np.array([
                        lateral_delta[0], lateral_delta[1], vertical_error
                    ])
                    tcp_goal = tcp_pose.copy()
                    tcp_goal[:3] += desired_delta
                    camera_center_base, _ = helpers.camera_center_in_base(
                        tcp_pose, helpers.T_TCP_CAM_MM
                    )
                    camera_goal = camera_center_base + desired_delta
                    centered = (
                        np.linalg.norm(pixel_error) <= TARGET_CENTER_TOLERANCE_PX
                    )
                    height_reached = (
                        abs(
                            helpers.HAND_HEIGHT_ABOVE_MM
                            + camera_ray_base[2] * float(filtered[2]) * 1000.0
                        ) <= TARGET_HEIGHT_TOLERANCE_MM
                    )

                    raw_centered = np.hypot(pixel[0]-intrinsics.ppx, pixel[1]-intrinsics.ppy) <= TARGET_CENTER_TOLERANCE_PX
                    raw_height_ok = abs(helpers.HAND_HEIGHT_ABOVE_MM + camera_ray_base[2]*depth_m*1000) <= TARGET_HEIGHT_TOLERANCE_MM
                    if centered and height_reached and raw_centered and raw_height_ok:
                        reached_frames += 1
                        status = (
                            f"Target centered: {reached_frames}/"
                            f"{STABLE_TARGET_FRAMES}"
                        )
                    else:
                        reached_frames = 0
                        status = (
                            f"Servo error px=({pixel_error[0]:.0f},"
                            f"{pixel_error[1]:.0f}) | "
                            f"height error={vertical_error / helpers.VERTICAL_GAIN:.0f} mm"
                        )

                    if reached_frames >= STABLE_TARGET_FRAMES:
                        reached_pose = tcp_pose.copy()
                        print("[INFO] Target marker reached and stable.")
                        hold_code = arm.set_servo_cartesian(
                            servo_target.tolist(),
                            speed=SLOW_TCP_SPEED,
                            is_radian=False,
                            is_tool_coord=False,
                        )
                        if hold_code != 0:
                            raise RuntimeError(
                                f"xArm rejected final hold target (code {hold_code})"
                            )
                        break

                    if not within_workspace(camera_goal):
                        status = "Camera target outside workspace; holding"
                    elif not within_workspace(tcp_goal):
                        status = "TCP target outside workspace; holding"
                    elif not (centered and height_reached):
                        servo_speed = helpers.speed_for_target(tcp_goal[:3], desired_delta)
                        elapsed = time.monotonic() - last_servo_command_at
                        update_dt = min(
                            max(elapsed, MIN_SERVO_UPDATE_DT_S),
                            MAX_SERVO_UPDATE_DT_S,
                        )
                        desired_velocity = helpers.limit_target_step(
                            np.zeros(3), desired_delta / update_dt, servo_speed
                        )
                        # Drop residual velocity on axes that have crossed the target.
                        velocity[velocity * desired_velocity <= 0] = 0.0
                        velocity = helpers.limit_target_step(
                            velocity, desired_velocity, TRACK_ACCEL_MM_S2 * update_dt
                        )
                        velocity = helpers.limit_target_step(np.zeros(3), velocity, servo_speed)
                        step = np.clip(velocity * update_dt, np.minimum(0, desired_delta),
                                       np.maximum(0, desired_delta))
                        command_xyz = tcp_pose[:3] + step
                        if within_workspace(command_xyz):
                            servo_target = np.concatenate(
                                (command_xyz, DOWN_RPY)
                            )
                        else:
                            status = "Limited target outside workspace; holding"
            else:
                trail.clear()
                reached_frames = 0
                if previous is not None:
                    if lost_at is None:
                        lost_at = time.monotonic()
                    status = "Cube missing or invalid depth | holding and reacquiring"
                    if time.monotonic() - lost_at >= TARGET_LOSS_TIMEOUT_S:
                        samples.clear()
                    if time.monotonic() - lost_at >= DETECTION_TIMEOUT_S:
                        raise RuntimeError("Cube could not be reacquired within 30 seconds.")
                elif time.monotonic() - detection_started_at >= DETECTION_TIMEOUT_S:
                    raise RuntimeError(
                        f"No valid square detected within {DETECTION_TIMEOUT_S:.0f} s"
                    )

            if np.array_equal(servo_target[:3], tcp_pose[:3]):
                velocity.fill(0)
            cv2.drawMarker(display, center, (255, 255, 0), cv2.MARKER_CROSS, 22, 2)
            result = arm.set_servo_cartesian(
                servo_target.tolist(),
                speed=servo_speed,
                is_radian=False,
                is_tool_coord=False,
            )
            if result != 0:
                raise RuntimeError(
                    f"xArm rejected servo target (code {result})"
                )
            last_servo_command_at = time.monotonic()

            cv2.putText(
                display, status, (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
            )
            cv2.putText(
                display, "q/ESC: stop | centered target triggers acquisition",
                (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1
            )
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03),
                cv2.COLORMAP_JET,
            )
            cv2.imshow(window_name, np.hstack((display, depth_colormap)))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                arm.set_state(3)
                print("[INFO] Operator stopped visual servo.")
                return

        cv2.destroyWindow(window_name)
        if reached_pose is None:
            raise RuntimeError("Visual-servo loop ended without a reached target")

        # Switch from streaming servo control to blocking pick/place motions.
        mode_code = arm.set_mode(0)
        if mode_code != 0:
            raise RuntimeError(f"Could not leave servo mode (code {mode_code})")
        state_code = arm.set_state(0)
        if state_code != 0:
            raise RuntimeError(f"Could not re-enable position mode (code {state_code})")
        verify_vacuum_off(arm)
        execute_pick_and_place(arm, read_valid_tcp_pose(arm), start_pose)

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    except Exception as exc:
        print(f"\n[ERROR] Servo-guided pick-and-place stopped: {exc}")
    finally:
        if detector is not None and detector.pipeline is not None:
            try:
                detector.stop()
            except Exception as exc:
                print(f"[WARNING] Could not stop RealSense cleanly: {exc}")
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        if arm is not None:
            safe_shutdown(arm)


if __name__ == "__main__":
    main()
