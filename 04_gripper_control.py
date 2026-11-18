"""
Example 04: End-Effector & Gripper Control for xArm 6
----------------------------------------------------
Demonstrates controlling:
1. UFACTORY 2-Finger Parallel Gripper (Position & Speed control)
2. UFACTORY Vacuum Suction Gripper (Digital Pneumatic I/O)

Gripper Position Reference:
- 0   : Fully Closed (clamped)
- 850 : Fully Open (maximum span)
"""

import time
from robot_utils import connect_robot, safe_shutdown
from config import GRIPPER_OPEN, GRIPPER_CLOSE, GRIPPER_SPEED

def test_parallel_gripper(arm):
    print("\n--- Testing UFACTORY 2-Finger Parallel Gripper ---")
    
    # 1. Clear any prior gripper alarms
    if hasattr(arm, "clean_gripper_error"):
        arm.clean_gripper_error()

    # 2. Enable the gripper
    print("Enabling gripper...")
    code = arm.set_gripper_enable(True)
    if code != 0:
        print(f"[NOTE] Gripper enable returned code={code}. Ensure gripper is physically connected.")
        return False

    # 3. Set to Location Mode (0 = Position Control)
    code = arm.set_gripper_mode(0)
    print(f"Set gripper mode (0=Position): code={code}")

    # 4. Set movement speed
    arm.set_gripper_speed(GRIPPER_SPEED)

    # 5. Full Open (850)
    print(f"Opening gripper to maximum position ({GRIPPER_OPEN})...")
    arm.set_gripper_position(GRIPPER_OPEN, wait=True)
    time.sleep(1.0)
    
    code, current_pos = arm.get_gripper_position()
    print(f"Gripper Current Position: {current_pos}")

    # 6. Partial Close (e.g., 400 for a medium-sized box/cylinder)
    test_pos = 400
    print(f"Moving gripper to intermediate position ({test_pos})...")
    arm.set_gripper_position(test_pos, wait=True)
    time.sleep(1.0)
    
    code, current_pos = arm.get_gripper_position()
    print(f"Gripper Current Position: {current_pos}")

    # 7. Full Close (0)
    print(f"Closing gripper fully ({GRIPPER_CLOSE})...")
    arm.set_gripper_position(GRIPPER_CLOSE, wait=True)
    time.sleep(1.0)
    
    code, current_pos = arm.get_gripper_position()
    print(f"Gripper Current Position: {current_pos}")

    # Reset to Open
    print(f"Re-opening gripper ({GRIPPER_OPEN})...")
    arm.set_gripper_position(GRIPPER_OPEN, wait=True)
    return True


def test_vacuum_gripper(arm):
    print("\n--- Testing UFACTORY Vacuum Suction Gripper (Optional) ---")
    print("If your setup uses a suction tool instead of a 2-finger claw:")
    
    # Turn ON vacuum suction
    print("Activating vacuum suction...")
    code = arm.set_vacuum_gripper(on=True, wait=True)
    print(f"Vacuum ON code: {code}")
    time.sleep(2.0)

    # Turn OFF vacuum suction (releases object)
    print("Deactivating vacuum suction...")
    code = arm.set_vacuum_gripper(on=False, wait=True)
    print(f"Vacuum OFF code: {code}")


def main():
    print("=" * 60)
    print(" xArm 6: Example 04 - Gripper & End-Effector Control")
    print("=" * 60)

    arm = connect_robot()

    try:
        # Run 2-finger gripper test
        test_parallel_gripper(arm)

        # Uncomment if your FYP uses the vacuum/suction head:
        # test_vacuum_gripper(arm)

        print("\n[DONE] Gripper sequence finished.")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        safe_shutdown(arm)

if __name__ == "__main__":
    main()
