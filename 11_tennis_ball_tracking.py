"""Continuously center a tennis ball on a level playing surface."""
import argparse
from collections import deque
from importlib import import_module
import time

import cv2
import numpy as np

from camera_calibration import rpy_to_matrix
from config import CAMERA_MOUNT_RPY_DEG, CAMERA_MOUNT_XYZ_MM, FAST_TCP_ACC, FAST_TCP_SPEED, TENNIS_PUSHER_RADIUS_MM
from mock_xarm import MockXArmAPI
from robot_utils import connect_robot, is_within_limits, safe_shutdown


BALL_RADIUS = 33.5  # mm
OBSERVE_SECONDS = 2.0
MAX_SAMPLE_GAP = 0.30  # seconds between accepted measurements
MAX_FORECAST = 3.0  # seconds since the last measurement
DEADBAND_PX = 18
STROKE = 5.0  # mm beyond first contact
GAP = 10.0  # mm clearance before starting the gentle stroke
CONTACT_SPEED = 25.0
CONTACT_ACC = 150.0
WINDOW = "Tennis ball | Q / Esc to stop"


def ball_center_from_depth(depth, camera, u, v, radius, base_up):
    """Compare ball returns with the surrounding level surface, in millimeters."""
    height, width = depth.shape
    span = int(np.ceil(1.55 * radius))
    left, right = max(0, u-span), min(width, u+span+1)
    top, bottom = max(0, v-span), min(height, v+span+1)
    dy, dx = np.ogrid[top-v:bottom-v, left-u:right-u]
    rho2 = (dx**2 + dy**2) / float(radius**2)
    z = depth[top:bottom, left:right].astype(float) * (1000 * camera.depth_scale)
    inside = (rho2 <= 0.72**2) & (z > 0)
    ring = (rho2 >= 1.15**2) & (rho2 <= 1.55**2) & (z > 0)
    ray = np.asarray(camera.deproject_to_3d(u, v, 1.0), dtype=float)
    if not np.all(np.isfinite(ray)) or np.linalg.norm(ray) < 0.5:
        return None, "Invalid camera ray"
    unit = ray / np.linalg.norm(ray)
    # Convert each sample's axial depth to height relative to the camera.
    axial_height = (ray @ base_up + dx * base_up[0] / camera.intrinsics.fx
                   + dy * base_up[1] / camera.intrinsics.fy)
    table_z = None
    if np.count_nonzero(ring) >= max(16, 0.15 * np.pi * radius**2):
        levels = (z * axial_height)[ring]
        table = np.median(levels)
        if np.percentile(np.abs(levels-table), 75) <= 8 and ray @ base_up < -0.5:
            table_z = (table + BALL_RADIUS) / (ray @ base_up)
            # Exclude table returns leaking through the color silhouette.
            inside &= (z * axial_height - table) > BALL_RADIUS * 0.8

    if table_z is None:
        # Without a reliable table reference, require curvature across the face.
        core = z[(rho2 < 0.25**2) & (z > 0)]
        rim = z[(rho2 > 0.65**2) & (rho2 < 0.83**2) & (z > 0)]
        if min(core.size, rim.size) < 8 or not 4 <= np.median(rim)-np.median(core) <= 20:
            return None, "Need reliable table depth or curved ball surface"

    # At the edge of the inner disk the sphere is deeper than at its front.
    # Convert each surface return to an estimate of the axial center depth.
    center_z = z[inside] + BALL_RADIUS * unit[2] * np.sqrt(1-rho2[inside])
    if table_z is not None:
        center_z = center_z[np.abs(center_z-table_z) <= 14]
    if center_z.size < max(8, 0.025 * np.pi * radius**2):
        reason = "Too few ball depth pixels"
        if table_z is not None:
            reason += f" | table predicts center {table_z:.0f} mm"
        return None, reason
    median = np.median(center_z)
    if np.percentile(np.abs(center_z-median), 75) > 7:
        return None, "Ball depth inconsistent"
    physical_radius = radius * median / camera.intrinsics.fx
    if not 0.65 * BALL_RADIUS <= physical_radius <= 1.35 * BALL_RADIUS:
        return None, f"Depth/size mismatch: radius {physical_radius:.0f} mm"
    return ray * median, ""


def silhouette_circles(blurred):
    """Fit circles to bright, filled silhouettes on a darker surface."""
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circles = []
    for contour in contours:
        (x, y), radius = cv2.minEnclosingCircle(contour)
        area = cv2.contourArea(contour)
        if radius < 6 or area < 0.76 * np.pi * radius**2:
            continue
        perimeter = cv2.arcLength(contour, True)
        if 4 * np.pi * area < 0.68 * perimeter**2:
            continue
        circles.append((round(x), round(y), round(radius)))
    return circles


def detect_ball(image, depth, camera, base_up):
    """Confirm a circular silhouette using aligned metric depth."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    candidates = []
    visible = []
    reason = "Looking for a circular silhouette"
    for source in ("silhouette", "edges"):
        if source == "silhouette":
            circles = silhouette_circles(blurred)
        else:
            edges = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
                param1=60, param2=24, minRadius=6, maxRadius=min(gray.shape) // 2,
            )
            circles = [] if edges is None else np.rint(edges[0]).astype(int)
        for u, v, radius in circles:
            if min(u, v, gray.shape[1]-1-u, gray.shape[0]-1-v) < radius-1:
                continue
            center, why = ball_center_from_depth(depth, camera, u, v, radius, base_up)
            if center is not None:
                candidates.append((center, (u, v), radius))
            elif not any(np.hypot(u-x, v-y) < 0.5 * radius for x, y in visible):
                visible.append((u, v))
                if len(visible) == 1:
                    reason = why
        if candidates:
            break
    if len(candidates) == 1:
        return candidates[0], ""
    if len(candidates) > 1:
        return None, "Multiple depth-confirmed circles"
    if len(visible) == 1:
        cv2.drawMarker(image, visible[0], (255, 255, 255), cv2.MARKER_CROSS, 10, 1)
    return None, reason


def estimate_motion(samples):
    times = np.array([t for t, _ in samples])
    if len(times) < 12 or times[-1] - times[0] < OBSERVE_SECONDS:
        return None
    t = times - times[-1]
    points = np.array([p for _, p in samples])
    design = np.column_stack((t, np.ones_like(t)))
    velocity, current = np.linalg.lstsq(design, points, rcond=None)[0]
    residual = np.linalg.norm(points - design @ np.stack((velocity, current)), axis=1)
    inliers = residual <= 7
    if (inliers.mean() < 0.85 or not inliers[-1] or
            t[inliers][-1] - t[inliers][0] < OBSERVE_SECONDS - MAX_SAMPLE_GAP):
        return None
    velocity, current = np.linalg.lstsq(design[inliers], points[inliers], rcond=None)[0]
    if abs(velocity[2]) > 4:
        return None
    velocity[2] = 0  # roll on a level surface
    return current, velocity


def travel_time(distance, speed, acc):
    if distance < speed**2 / acc:
        return 2 * np.sqrt(distance / acc)
    return distance / speed + speed / acc


def forecast_limit(model):
    # Allow extra transit time only when extrapolation adds at most 2 mm of travel.
    speed = np.linalg.norm(model[1])
    return MAX_FORECAST + min(2.0, 2.0 / max(speed, 1.0))


def plan_nudge(home, origin, rotation, intr, model, tool_radius, age):
    current, velocity = model
    # Projection of the camera-right axis onto the table.
    right = rotation[:, 0].copy()
    right[2] = 0
    if np.linalg.norm(right) < 0.8:
        return None, "Camera right axis too steep"
    right /= np.linalg.norm(right)
    delay = age
    for _ in range(10):
        ball = current + velocity * delay
        cam = rotation.T @ (ball - origin)
        if cam[2] <= 0:
            return None, "Prediction behind camera"
        error = intr.fx * cam[0] / cam[2] + intr.ppx - (intr.width-1)/2
        if abs(error) <= DEADBAND_PX:
            return None, "Ball inside center band"
        inward = -np.sign(error) * right
        contact = ball - inward * (BALL_RADIUS + tool_radius)
        start = contact - GAP * inward
        end = contact + STROKE * inward
        above = start.copy()
        clearance = BALL_RADIUS + 25.0
        if home[2] - start[2] < BALL_RADIUS + 15:
            return None, "Insufficient vertical clearance"
        # Combine lateral travel and the high part of descent above the ball.
        above[2] = min(home[2], start[2] + clearance)
        predicted_delay = age + 0.12 + sum(
            travel_time(np.linalg.norm(b-a), FAST_TCP_SPEED, FAST_TCP_ACC)
            for a, b in ((home, above), (above, start))
        ) + travel_time(GAP, CONTACT_SPEED, CONTACT_ACC)
        if predicted_delay > forecast_limit(model):
            return None, "Approach exceeds forecast horizon"
        if abs(predicted_delay - delay) < 0.015:
            # Check the rolling ball's swept path during the low part of descent.
            descent_end = delay - travel_time(GAP, CONTACT_SPEED, CONTACT_ACC)
            low_time = travel_time(BALL_RADIUS, FAST_TCP_SPEED, FAST_TCP_ACC)
            relative = current + velocity * descent_end - start
            speed_sq = velocity @ velocity
            closest = np.clip(relative @ velocity / speed_sq, 0, low_time) if speed_sq > 0 else 0
            if np.linalg.norm(relative - velocity * closest) < BALL_RADIUS + tool_radius + 3:
                return None, "Ball in descent path"
            lifted = end.copy()
            lifted[2] = home[2]
            points = (above, start, end, lifted, home)
            for point in points:
                if not is_within_limits(*point):
                    return None, f"Outside workspace: XYZ {np.rint(point).astype(int)} mm"
            return (points, delay), "Nudge ready"
        delay = predicted_delay
    return None, "No converged intercept"


def show(image, status):
    display = image.copy()
    cv2.putText(display, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2)
    cv2.imshow(WINDOW, display)
    if cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q")):
        raise KeyboardInterrupt
    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        raise KeyboardInterrupt


def move(arm, point, angles, image, status, gentle=False):
    show(image, status)
    code = arm.set_position(*point, *angles, wait=False,
                            speed=CONTACT_SPEED if gentle else FAST_TCP_SPEED,
                            mvacc=CONTACT_ACC if gentle else FAST_TCP_ACC)
    if code != 0:
        raise RuntimeError(f"{status} rejected (code {code})")
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        show(image, status)
        code, pose = arm.get_position()
        state_code, state = arm.get_state()
        if code or state_code or state >= 3 or arm.has_err_warn:
            raise RuntimeError(f"Robot stopped during {status} (state {state})")
        if state != 1 and np.linalg.norm(point - pose[:3]) <= 0.8:
            return
        time.sleep(0.015)
    raise RuntimeError(f"Timed out during {status}")


def track(arm, camera, mount_rpy, pose, tool_radius):
    home, angles = pose[:3], pose[3:]
    tcp_rotation = rpy_to_matrix(*angles)
    rotation = tcp_rotation @ rpy_to_matrix(*mount_rpy)
    origin = home + tcp_rotation @ CAMERA_MOUNT_XYZ_MM
    samples = deque()
    cv2.namedWindow(WINDOW)
    while True:
        frames = camera.pipeline.poll_for_frames()
        if not frames:
            if cv2.waitKey(10) & 255 in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        stamp = time.monotonic()
        aligned = camera.align.process(frames)
        color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
        if not color or not depth:
            continue
        image = np.asanyarray(color.get_data()).copy()
        found, reason = detect_ball(image, np.asanyarray(depth.get_data()), camera, rotation[2])
        cx = (camera.width - 1) // 2
        for x in (cx - DEADBAND_PX, cx + DEADBAND_PX):
            cv2.line(image, (x, 0), (x, camera.height-1), (255, 180, 0), 1)
        if found is None:
            show(image, reason)
            continue
        center, pixel, radius = found
        cv2.circle(image, pixel, radius, (0, 255, 0), 2)
        cv2.putText(image, f"Ball center Z: {center[2]:.0f} mm (camera)",
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if samples and stamp - samples[-1][0] > MAX_SAMPLE_GAP:
            samples.clear()
        samples.append((stamp, origin + rotation @ center))
        while len(samples) > 1 and stamp - samples[1][0] >= OBSERVE_SECONDS:
            samples.popleft()
        model = estimate_motion(samples)
        plan = None
        elapsed = stamp - samples[0][0]
        status = (f"Observing {elapsed:.1f}/{OBSERVE_SECONDS:.0f}s" if elapsed < OBSERVE_SECONDS
                  else "Waiting for consistent ball position and velocity")
        if model is not None:
            plan, status = plan_nudge(home, origin, rotation, camera.intrinsics, model,
                              tool_radius, time.monotonic()-stamp)
        show(image, status)
        if plan is None:
            continue
        (above, start, end, lifted, home), horizon = plan
        move(arm, above, angles, image, "Fast transit")
        descent = travel_time(above[2]-start[2], FAST_TCP_SPEED, FAST_TCP_ACC)
        arrival = time.monotonic() - stamp + descent + travel_time(GAP, CONTACT_SPEED, CONTACT_ACC)
        if arrival > forecast_limit(model) or abs(arrival-horizon)*np.linalg.norm(model[1]) > 4:
            move(arm, home, angles, image, "Forecast expired - returning to observe")
            samples.clear()
            camera.pipeline.poll_for_frames()
            continue
        move(arm, start, angles, image, "Approaching beside ball")
        actual = time.monotonic() - stamp + travel_time(GAP, CONTACT_SPEED, CONTACT_ACC)
        if actual <= forecast_limit(model) and abs(actual-horizon)*np.linalg.norm(model[1]) <= 4:
            move(arm, end, angles, image, "Gentle nudge", gentle=True)
            move(arm, lifted, angles, image, "Lifting")
        else:
            move(arm, above, angles, image, "Forecast expired - lifting")
        move(arm, home, angles, image, "Returning to observe")
        samples.clear()
        camera.pipeline.poll_for_frames()  # discard buffered moving-camera image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool-radius-mm", type=float, nargs="?", const=TENNIS_PUSHER_RADIUS_MM,
                        default=TENNIS_PUSHER_RADIUS_MM, help=argparse.SUPPRESS)
    parser.add_argument("--mount-rpy-deg", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"),
                        default=CAMERA_MOUNT_RPY_DEG, help="camera optical frame orientation in TCP coordinates")
    args = parser.parse_args()
    if args.mount_rpy_deg is None or np.shape(args.mount_rpy_deg) != (3,) or not np.all(np.isfinite(args.mount_rpy_deg)):
        parser.error("Set CAMERA_MOUNT_RPY_DEG in config.py or supply --mount-rpy-deg ROLL PITCH YAW.")
    if not np.isfinite(args.tool_radius_mm) or args.tool_radius_mm <= 0:
        parser.error("tool radius must be positive and finite")
    camera = import_module("06_realsense_depth_measurement").RealSenseSquareDetector()
    arm = None
    try:
        camera.compare_saved_profile = False
        camera.initialize_camera()
        arm = connect_robot()
        if isinstance(arm, MockXArmAPI):
            raise RuntimeError("Live ball tracking requires a physical xArm. Check USE_MOCK and XARM_IP.")
        code, vacuum = arm.get_vacuum_gripper()
        if code or vacuum != 0:
            raise RuntimeError("Turn off suction before tracking.")
        code, pose = arm.get_position()
        if code or not is_within_limits(*pose[:3]):
            raise RuntimeError("Could not establish a ready TCP pose within the workspace.")
        track(arm, camera, args.mount_rpy_deg, np.asarray(pose), args.tool_radius_mm)
    except KeyboardInterrupt:
        print("Stopping tennis-ball tracking.")
    finally:
        safe_shutdown(arm)
        camera.stop()


if __name__ == "__main__":
    main()
