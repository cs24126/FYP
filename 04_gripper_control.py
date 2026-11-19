"""
Example 04: UFACTORY Vacuum Suction Gripper Control for xArm 6
--------------------------------------------------------------
Demonstrates controlling the UFACTORY vacuum suction end-effector through the
xArm control box digital pneumatic I/O.

Suction API:
- arm.set_vacuum_gripper(on=True,  wait=True)   # pick / hold object
- arm.set_vacuum_gripper(on=False, wait=True)   # release object
- code, state = arm.get_vacuum_gripper()         # 1 = ON, 0 = OFF
"""

import time
from robot_utils import connect_robot, safe_shutdown


def test_suction_gripper(arm):
    print("\n--- Testing UFACTORY Vacuum Suction Gripper ---")

    # Clear any latched gripper alarm when the real SDK exposes this method.
    if hasattr(arm, "clean_gripper_error"):
        arm.clean_gripper_error()

    print("Activating vacuum suction (pick/hold)...")
    code = arm.set_vacuum_gripper(on=True, wait=True)
    print(f"Vacuum ON code: {code}")
    time.sleep(2.0)

    code, state = arm.get_vacuum_gripper()
    print(f"Vacuum state: {'ON' if state else 'OFF'} (code={code})")

    print("Deactivating vacuum suction (release)...")
    code = arm.set_vacuum_gripper(on=False, wait=True)
    print(f"Vacuum OFF code: {code}")
    time.sleep(1.0)

    code, state = arm.get_vacuum_gripper()
    print(f"Vacuum state: {'ON' if state else 'OFF'} (code={code})")


def main():
    print("=" * 60)
    print(" xArm 6: Example 04 - Vacuum Suction Gripper Control")
    print("=" * 60)

    arm = connect_robot()

    try:
        test_suction_gripper(arm)
        print("\n[DONE] Suction gripper sequence finished.")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        safe_shutdown(arm)


if __name__ == "__main__":
    main()
