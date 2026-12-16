"""
Utility functions for UFACTORY xArm 6
Handles connection initialization, safety boundary verification, and safe shutdown.
"""

import time
from config import (ROBOT_IP, IS_RADIAN, USE_MOCK, WORKSPACE_LIMITS,
                    JOINT_READY_POSE, DEFAULT_JOINT_SPEED, DEFAULT_JOINT_ACC)

# Import real SDK or Mock
try:
    from xarm.wrapper import XArmAPI
except ImportError:
    XArmAPI = None

from mock_xarm import MockXArmAPI


def is_within_limits(x, y, z):
    """
    Check if target coordinates are within safe boundaries defined in config.py
    """
    if not (WORKSPACE_LIMITS["x_min"] <= x <= WORKSPACE_LIMITS["x_max"]):
        print(f"[SAFETY WARNING] X={x} mm exceeds safe bounds [{WORKSPACE_LIMITS['x_min']}, {WORKSPACE_LIMITS['x_max']}]")
        return False
    if not (WORKSPACE_LIMITS["y_min"] <= y <= WORKSPACE_LIMITS["y_max"]):
        print(f"[SAFETY WARNING] Y={y} mm exceeds safe bounds [{WORKSPACE_LIMITS['y_min']}, {WORKSPACE_LIMITS['y_max']}]")
        return False
    if not (WORKSPACE_LIMITS["z_min"] <= z <= WORKSPACE_LIMITS["z_max"]):
        print(f"[SAFETY CRITICAL] Z={z} mm violates height/floor limits [{WORKSPACE_LIMITS['z_min']}, {WORKSPACE_LIMITS['z_max']}]")
        return False
    return True


def connect_robot(ip=ROBOT_IP, is_radian=IS_RADIAN, force_mock=USE_MOCK):
    """
    Initializes communication with xArm 6.
    If physical robot cannot be reached, falls back to MockXArmAPI.
    """
    arm = None

    if not force_mock and XArmAPI is not None:
        print(f"Connecting to physical xArm 6 at IP: {ip}...")
        try:
            # We initialize with do_not_open=True then call connect with a short timeout
            # so the script doesn't hang indefinitely if the robot is offline.
            temp_arm = XArmAPI(ip, is_radian=is_radian, do_not_open=True)
            temp_arm.connect(timeout=2.0)
            if temp_arm.connected:
                arm = temp_arm
                print("[SUCCESS] Connected to physical xArm 6 hardware!")
        except Exception as e:
            print(f"[INFO] Hardware connection to {ip} failed ({e}).")
            print("[INFO] Falling back to high-fidelity Mock Simulator for offline testing.")

    if arm is None:
        print(">> Running in SIMULATOR/MOCK mode <<")
        arm = MockXArmAPI(port=ip, is_radian=is_radian)

    def check(code, operation):
        if code != 0:
            raise RuntimeError(f"xArm {operation} failed (code {code})")

    try:
        check(arm.clean_error(), "clear errors")
        check(arm.clean_warn(), "clear warnings")
        check(arm.motion_enable(enable=True), "enable motion")
        check(arm.set_mode(0), "position mode")
        check(arm.set_state(0), "ready state")
        time.sleep(0.5)
        print("Moving to configured joint ready pose...")
        check(arm.set_servo_angle(angle=JOINT_READY_POSE, is_radian=False,
                                  speed=DEFAULT_JOINT_SPEED, mvacc=DEFAULT_JOINT_ACC,
                                  wait=True), "startup ready pose")
    except BaseException:
        safe_shutdown(arm)
        raise
    return arm


def safe_shutdown(arm):
    """
    Safely halts any motion and releases communication handle.
    """
    if arm is None:
        return
    print("\nInitiating safe shutdown...")
    try:
        # State 4: Stopping
        arm.set_state(4)
        time.sleep(0.2)
        arm.disconnect()
        print("Robot disconnected safely.")
    except Exception as e:
        print(f"Shutdown notice: {e}")
