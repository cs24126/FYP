"""
UFACTORY xArm 6 Configuration File
FYP Robotics Project
"""

import os

# Network configuration
# Default factory IP for xArm is usually 192.168.1.185 (or set in xArm Studio)
ROBOT_IP = os.getenv("XARM_IP", "192.168.1.185")

# Unit preference: False = degrees & millimeters; True = radians & millimeters
IS_RADIAN = False

# Set to True to force the mock simulator without attempting hardware connection
# When False, the scripts will try connecting to ROBOT_IP first, and fall back to Mock if unreachable.
USE_MOCK = True

# D435i optical center and orientation relative to the gripper TCP.
CAMERA_MOUNT_XYZ_MM = (80.0, 0.0, 100.0)
DOWN_RPY = (180.0, 0.0, 0.0)  # Down-facing TCP in robot-base degrees
CAMERA_MOUNT_RPY_DEG = (0.0, 0.0, 0.0)
TENNIS_PUSHER_RADIUS_MM = 12.0  # Assumed horizontal radius at ball contact height.

# Motion Speeds & Accelerations (Safe lab defaults for FYP experiments)
DEFAULT_JOINT_SPEED = 25.0       # deg/s
DEFAULT_JOINT_ACC = 350.0        # deg/s^2

DEFAULT_TCP_SPEED = 100.0        # mm/s
DEFAULT_TCP_ACC = 1000.0         # mm/s^2

FAST_TCP_SPEED = 200.0           # mm/s for high-clearance transits
FAST_TCP_ACC = 1500.0

# 6-DOF Joint Presets (in degrees)
# Joint 1: Base rotation (-360 to +360)
# Joint 2: Shoulder (-118 to +120)
# Joint 3: Elbow (-225 to +11)
# Joint 4: Wrist 1 pitch/roll (-360 to +360)
# Joint 5: Wrist 2 pitch (-97 to +180)
# Joint 6: Wrist 3 roll (-360 to +360)
JOINT_ZERO_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]        # Straight upright
JOINT_READY_POSE = [0.0, -25.0, -35.0, 0.0, 60.0, 0.0]   # Natural ready stance
JOINT_OBSERVE_POSE = [0.0, -15.0, -45.0, 0.0, 60.0, 0.0] # Camera inspection stance

# Cartesian Workspace Safety Limits (mm)
WORKSPACE_LIMITS = {
    "x_min": 150.0,   # Minimum forward reach
    "x_max": 650.0,   # Maximum safe reach
    "y_min": -450.0,  # Left bound
    "y_max": 450.0,   # Right bound
    "z_min": 60.0,    # Floor/table safety boundary (DO NOT GO BELOW THIS)
    "z_max": 650.0,   # Height ceiling
}

# End effector: UFACTORY vacuum suction gripper
# Controlled with arm.set_vacuum_gripper(on=True/False) and read with
# arm.get_vacuum_gripper().
