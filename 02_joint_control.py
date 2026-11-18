"""
Example 02: Joint Space Motion Control for xArm 6
-------------------------------------------------
Demonstrates moving the robot's individual joints (J1 through J6).
Joint space movement is ideal for:
1. Reaching home, standby, or camera observation postures.
2. Avoiding kinematic singularities.
3. Repositioning without worrying about Cartesian linear paths.
"""

import time
from robot_utils import connect_robot, safe_shutdown
from config import (
    DEFAULT_JOINT_SPEED,
    DEFAULT_JOINT_ACC,
    JOINT_READY_POSE,
    JOINT_OBSERVE_POSE
)

def main():
    print("=" * 60)
    print(" xArm 6: Example 02 - Joint Space Control")
    print("=" * 60)

    arm = connect_robot()

    try:
        # Step 1: Move to standard Ready Pose
        print("\n[Step 1] Moving to Ready Pose...")
        code = arm.set_servo_angle(
            angle=JOINT_READY_POSE,
            speed=DEFAULT_JOINT_SPEED,
            mvacc=DEFAULT_JOINT_ACC,
            wait=True
        )
        if code != 0:
            print(f"[ERROR] Failed to move to ready pose: code={code}")
            return

        # Query and display joint angles
        _, current_angles = arm.get_servo_angle()
        print(f"Current Joint Angles: {[round(a, 1) for a in current_angles]}")
        time.sleep(1.0)

        # Step 2: Rotate Base (Joint 1) by +30 degrees
        print("\n[Step 2] Rotating Base Joint 1 to +30.0°...")
        # We can either specify all 6 joints or use servo_id=1
        code = arm.set_servo_angle(
            servo_id=1,
            angle=30.0,
            speed=DEFAULT_JOINT_SPEED,
            mvacc=DEFAULT_JOINT_ACC,
            wait=True
        )
        print(f"Joint 1 rotation code: {code}")
        time.sleep(1.0)

        # Step 3: Rotate End-Effector Wrist (Joint 6) by -45 degrees
        print("\n[Step 3] Rotating Wrist Joint 6 to -45.0°...")
        code = arm.set_servo_angle(
            servo_id=6,
            angle=-45.0,
            speed=DEFAULT_JOINT_SPEED * 1.5,
            wait=True
        )
        print(f"Joint 6 rotation code: {code}")
        time.sleep(1.0)

        # Step 4: Move to Camera Observation Pose (all 6 joints simultaneously)
        print("\n[Step 4] Moving to Camera Observation Pose...")
        code = arm.set_servo_angle(
            angle=JOINT_OBSERVE_POSE,
            speed=DEFAULT_JOINT_SPEED,
            mvacc=DEFAULT_JOINT_ACC,
            wait=True
        )
        print(f"Observation pose code: {code}")
        time.sleep(1.0)

        # Step 5: Relative joint rotation (e.g. nod Joint 5 up by +15°)
        print("\n[Step 5] Relative movement: Nudging Joint 5 by +15°...")
        code = arm.set_servo_angle(
            servo_id=5,
            angle=15.0,
            relative=True,
            speed=15.0,
            wait=True
        )
        print(f"Relative move code: {code}")
        time.sleep(1.0)

        # Return safely to Ready Pose
        print("\n[Return] Returning to Ready Pose...")
        arm.set_servo_angle(
            angle=JOINT_READY_POSE,
            speed=DEFAULT_JOINT_SPEED,
            wait=True
        )
        print("[DONE] Joint motion routine finished successfully.")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        safe_shutdown(arm)

if __name__ == "__main__":
    main()
