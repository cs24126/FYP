"""
Example 07: Vision-Guided Pick and Place (RealSense D435 + xArm 6)
-----------------------------------------------------------------
Bridges the computer vision pipeline (Intel RealSense D435) with the
xArm 6 manipulator control pipeline.

Architecture:
  [RealSense D435] -> (u, v, Depth Z) -> Deproject to Camera 3D (Xc, Yc, Zc)
        |
        v
  [Coordinate Transformation] -> Camera Frame to Robot Base Frame (Xb, Yb, Zb)
        |
        v
  [xArm 6 Execution] -> Pick up object at (Xb, Yb, Zb) and place at target bin.
"""

import time
import numpy as np
from robot_utils import connect_robot, safe_shutdown, is_within_limits
from config import JOINT_READY_POSE, GRIPPER_OPEN, GRIPPER_CLOSE, GRIPPER_SPEED
from mock_xarm import MockXArmAPI

# ==============================================================================
# Camera-to-Robot Transformation (Eye-to-Hand / Fixed Camera Setup)
# ==============================================================================
# In a typical lab workspace, the RealSense D435 is mounted on a tripod or 
# overhead gantry looking down at the workspace.
# 
# To convert Camera 3D coordinates [Xc, Yc, Zc] into Robot Base coordinates [Xb, Yb, Zb]:
#   P_robot = R_cam_to_robot * P_cam + T_cam_to_robot
#
# Replace this with your measured calibration matrix or standard offsets:
R_CAM_TO_BASE = np.array([
    [ 1.0,  0.0,  0.0],  # Camera X aligns with Robot X
    [ 0.0, -1.0,  0.0],  # Camera Y points downward -> Robot -Y
    [ 0.0,  0.0, -1.0]   # Camera Z points forward -> Robot -Z
])

# Translation vector: Offset from Robot Base origin to Camera optical center (in mm)
# Example: Camera is 300mm forward, 0mm lateral, and 600mm above the robot base:
T_CAM_TO_BASE = np.array([300.0, 0.0, 600.0])


def camera_to_robot_coordinates(cam_point_m):
    """
    Transforms 3D point from Camera Frame (meters) to Robot Base Frame (millimeters).
    """
    # Convert meters to millimeters
    cam_point_mm = np.array(cam_point_m) * 1000.0
    
    # Rigid body transformation
    robot_point = R_CAM_TO_BASE @ cam_point_mm + T_CAM_TO_BASE
    return float(robot_point[0]), float(robot_point[1]), float(robot_point[2])


def execute_vision_pick(arm, target_robot_xyz, place_robot_xyz, z_clearance=60.0):
    """
    Executes a pick and place routine at the vision-detected coordinates.
    """
    x, y, z = target_robot_xyz
    px, py, pz = place_robot_xyz

    # Downward tool orientation
    rpy = (180.0, 0.0, 0.0)

    print(f"\n[EXECUTION] Vision Target (Robot Base): X={x:.1f} mm, Y={y:.1f} mm, Z={z:.1f} mm")

    # Safety check
    if not is_within_limits(x, y, z):
        print("[ABORT] Target coordinates exceed safety boundary limits!")
        return False

    # 1. Move to Standby
    arm.set_servo_angle(angle=JOINT_READY_POSE, speed=30, wait=True)
    arm.set_gripper_position(GRIPPER_OPEN, wait=True)

    # 2. Hover above detected object
    print(f"Hovering above object: Z={z + z_clearance:.1f} mm")
    arm.set_position(x=x, y=y, z=z + z_clearance, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=100, wait=True)

    # 3. Descend to grasp height
    print(f"Descending to pick height: Z={z:.1f} mm")
    arm.set_position(x=x, y=y, z=z, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=40, wait=True)

    # 4. Grasp
    print("Closing gripper...")
    arm.set_gripper_position(GRIPPER_CLOSE, wait=True)
    time.sleep(0.5)

    # 5. Lift
    print("Retreating vertically...")
    arm.set_position(x=x, y=y, z=z + z_clearance, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=100, wait=True)

    # 6. Transit to Place Location
    print("Transiting to place location...")
    arm.set_position(x=px, y=py, z=pz + z_clearance, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=120, wait=True)
    arm.set_position(x=px, y=py, z=pz, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=50, wait=True)

    # 7. Release
    print("Releasing object...")
    arm.set_gripper_position(GRIPPER_OPEN, wait=True)
    time.sleep(0.5)

    # 8. Retreat and Return Home
    arm.set_position(x=px, y=py, z=pz + z_clearance, roll=rpy[0], pitch=rpy[1], yaw=rpy[2], speed=100, wait=True)
    arm.set_servo_angle(angle=JOINT_READY_POSE, speed=30, wait=True)

    print("[SUCCESS] Vision-guided pick and place completed.")
    return True


def main():
    print("=" * 65)
    print(" xArm 6 + Intel RealSense D435: Vision-Guided Pick & Place")
    print("=" * 65)

    # 1. Connect to Robot (Real or Mock)
    arm = connect_robot()

    try:
        # Simulated Vision Detection Output (e.g., from 06_realsense_depth_measurement.py)
        # Suppose a square object is detected at camera coordinates:
        # X = +0.045m, Y = -0.010m, Depth Z = 0.485m
        detected_cam_point = (0.045, -0.010, 0.485)  # in meters
        print(f"\n[VISION] Object detected at Camera XYZ: {[round(c, 3) for c in detected_cam_point]} m")

        # 2. Transform Camera coordinates to Robot Base coordinates
        robot_x, robot_y, robot_z = camera_to_robot_coordinates(detected_cam_point)
        
        # Enforce minimum table clearance (e.g. z must not be below 100mm)
        robot_z = max(robot_z, 120.0)

        # Place target location (e.g., bin on the left side of table)
        place_bin_coords = (300.0, -200.0, 150.0)

        # 3. Execute Pick and Place
        execute_vision_pick(
            arm=arm,
            target_robot_xyz=(robot_x, robot_y, robot_z),
            place_robot_xyz=place_bin_coords,
            z_clearance=60.0
        )

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        safe_shutdown(arm)


if __name__ == "__main__":
    main()
